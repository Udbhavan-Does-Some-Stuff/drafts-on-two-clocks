"""Engine vs. oracle vs. no-cache recompute on a random tiny Qwen2 (CPU, fp32)."""
import random

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from submission import make_engine
from twoclocks.engine import Engine, SchedulerConfig
from twoclocks.oracle import oracle_tokens
from twoclocks.replay import replay, trial_metrics
from twoclocks.runner import HFRunner, greedy_token

torch.manual_seed(0)
CFG = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                  num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                  attn_implementation="sdpa")
MODEL = Qwen2ForCausalLM(CFG).double().eval()


class Ctx:
    target = MODEL
    device = "cpu"
    eos_id = 0
    max_active = 8


@torch.inference_mode()
def recompute_greedy(prompt, n):
    ids = list(prompt)
    out = []
    for _ in range(n):
        logits = MODEL(input_ids=torch.tensor([ids])).logits[0, -1]
        out.append(greedy_token(logits))
        ids.append(out[-1])
    return out


def random_fixture(rng, n, pressure=False):
    reqs = []
    for i in range(n):
        reqs.append(dict(request_id=f"r{i}", arrival_ms=rng.choice([0, 0, 3, 7, 15]),
                         prompt_ids=[rng.randrange(CFG.vocab_size) for _ in range(rng.randint(1, 300))],
                         output_tokens=rng.randint(1, 64)))
    reqs.sort(key=lambda r: r["arrival_ms"])
    return reqs


def test_cached_chunked_matches_recompute():
    rng = random.Random(1)
    runner = HFRunner(MODEL, "cpu")
    for length in (1, 127, 128, 129, 300):
        prompt = [rng.randrange(CFG.vocab_size) for _ in range(length)]
        assert oracle_tokens(runner, prompt, 12) == recompute_greedy(prompt, 12), length


def test_engine_matches_oracle_with_queueing():
    rng = random.Random(2)
    fixture = random_fixture(rng, 13)          # more than eight -> queueing
    runner = HFRunner(MODEL, "cpu")
    ref = {r["request_id"]: oracle_tokens(runner, r["prompt_ids"], r["output_tokens"]) for r in fixture}
    for variant in ("optimized", "ablation"):
        out = replay(make_engine(Ctx, variant), fixture)
        assert out["token_ids"] == ref, variant
        assert trial_metrics(out, set(), ref)["exact_fraction"] == 1.0


def test_baseline_schedule_order():
    """Decode-before-prefill, one chunk per step, first token from last chunk."""
    events = []
    runner = HFRunner(MODEL, "cpu")
    engine = Engine(runner, SchedulerConfig())
    a = dict(request_id="a", arrival_ms=0, prompt_ids=[5] * 10, output_tokens=3)
    b = dict(request_id="b", arrival_ms=0, prompt_ids=[6] * 200, output_tokens=2)
    emit = lambda rid, tok: events.append((step, rid))
    step = 1; engine.step([a, b], emit)    # a: prefill done -> first token
    step = 2; engine.step([], emit)        # a decodes; b chunk 1
    step = 3; engine.step([], emit)        # a decodes (done); b chunk 2 -> first token
    step = 4; engine.step([], emit)        # b decodes (done)
    assert events == [(1, "a"), (2, "a"), (3, "a"), (3, "b"), (4, "b")]
    assert engine.idle


def test_pressure_trigger_releases_held_requests():
    rng = random.Random(3)
    steady = [dict(request_id=f"s{i}", arrival_ms=0, steady=True, output_tokens=12,
                   prompt_ids=[rng.randrange(512) for _ in range(128)]) for i in range(4)]
    longs = [dict(request_id=f"p{i}", arrival_ms=off, output_tokens=4,
                  prompt_ids=[rng.randrange(512) for _ in range(300)]) for i, off in enumerate((0, 0, 5))]
    out = replay(make_engine(Ctx, "optimized"), steady + longs, pressure=True)
    trig = out["trigger_ms"]
    fourth = min(out["commit_ms"][s["request_id"]][3] for s in steady)
    assert trig == fourth
    assert out["scheduled_arrival_ms"]["p2"] == trig + 5
    assert all(out["commit_ms"][f"p{i}"][0] >= out["scheduled_arrival_ms"][f"p{i}"] for i in range(3))
    m = trial_metrics(out, {s["request_id"] for s in steady}, None)
    assert m["p95_worst_gap_ms"] > 0
