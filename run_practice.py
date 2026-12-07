"""Reproduce results/practice.json on one Colab T4.

    python run_practice.py --inputs public-inputs.json --out results/practice.json

Runs baseline, optimized and ablation on the public Burst and Pressure traces,
three timed trials each after warmup, and checks every token against the
single-request oracle.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from twoclocks.oracle import oracle_tokens
from twoclocks.replay import timed_trial, trial_metrics, warmup
from twoclocks.runner import HFRunner

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
VARIANTS = ("baseline", "optimized", "ablation")


def load_context(device: str, tiny: bool):
    from transformers import AutoModelForCausalLM, Qwen2Config, Qwen2ForCausalLM

    if tiny:   # random small Qwen2 for CPU plumbing tests only
        torch.manual_seed(0)
        cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128,
                          num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                          max_position_embeddings=1024, attn_implementation="sdpa")
        model = Qwen2ForCausalLM(cfg).to(device).eval()
        eos = 0
    else:
        model = AutoModelForCausalLM.from_pretrained(
            TARGET, revision=TARGET_REVISION, dtype=torch.float16,
            attn_implementation="sdpa").to(device).eval()
        eos = int(model.config.eos_token_id)
    for p in model.parameters():
        p.requires_grad_(False)
    return SimpleNamespace(target=model, device=device, eos_id=eos, max_active=8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--out", type=Path, default=Path("results/practice.json"))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--workloads", nargs="+", default=["burst", "pressure"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tiny", action="store_true", help="random tiny model, for CPU smoke tests")
    args = ap.parse_args()

    from submission import make_engine
    import transformers

    if args.device == "cuda":
        assert torch.cuda.get_device_name(0).split()[-1] == "T4", torch.cuda.get_device_name(0)
    ctx = load_context(args.device, args.tiny)
    inputs = json.loads(args.inputs.read_text())

    out = dict(environment=dict(
        gpu=torch.cuda.get_device_name(0) if args.device == "cuda" else "cpu",
        torch=torch.__version__, transformers=transformers.__version__,
        target_revision="tiny-random" if args.tiny else TARGET_REVISION),
        workloads={}, metrics={})

    oracle_runner = HFRunner(ctx.target, ctx.device)
    for wl in args.workloads:
        fixture = inputs[wl]
        pressure = wl == "pressure"
        steady = {r["request_id"] for r in fixture if r.get("steady")}
        reference = {r["request_id"]: oracle_tokens(oracle_runner, r["prompt_ids"], r["output_tokens"])
                     for r in fixture}
        out["workloads"][wl] = {}
        out["metrics"][wl] = {}
        for variant in args.variants:
            make = lambda: make_engine(ctx, variant)
            warmup(make)
            trials, metrics = [], []
            for k in range(args.trials):
                t = timed_trial(make, fixture, pressure, args.device)
                trials.append(dict(peak_allocated_mib=t["peak_allocated_mib"], token_ids=t["token_ids"],
                                   scheduled_arrival_ms=t["scheduled_arrival_ms"],
                                   commit_ms=t["commit_ms"], counters=t["counters"],
                                   trigger_ms=t["trigger_ms"]))
                metrics.append(trial_metrics(t, steady if pressure else set(), reference))
                print(f"{wl:8s} {variant:9s} trial {k}: " +
                      ", ".join(f"{a}={b:.1f}" if isinstance(b, float) else f"{a}={b}"
                                for a, b in metrics[-1].items()), flush=True)
            out["workloads"][wl][variant] = dict(trials=trials)
            summary = {}
            for key in metrics[0]:
                vals = [m[key] for m in metrics if m[key] is not None]
                if vals:
                    summary["min_" + key if key == "exact_fraction" else "median_" + key] = (
                        min(vals) if key == "exact_fraction" else statistics.median(vals))
            out["metrics"][wl][variant] = summary

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["metrics"], indent=1))
    inexact = [(w, v) for w in out["metrics"] for v, s in out["metrics"][w].items()
               if s.get("min_exact_fraction", 1.0) < 1.0]
    if inexact:
        print("INEXACT OUTPUT:", inexact, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
