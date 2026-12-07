"""adapter-canary.json: output order, lowest-ID argmax ties, EOS is not a stop."""
import json
from pathlib import Path

from twoclocks.engine import Engine
from twoclocks.replay import replay
from twoclocks.runner import ScriptedRunner

CANARY = {
    "eos_id": 0,
    "request": {"request_id": "adapter-canary", "arrival_ms": 0, "prompt_ids": [1, 4], "output_tokens": 4},
    "next_token_logits": [[0, 0, 0, 0, 0, 3, 0, 0], [0, 0, 4, 0, 0, 0, 4, 0],
                          [5, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 6]],
    "expected_token_ids": [5, 2, 0, 7],
}


def load_canary():
    # Prefer the kit file when the kit sits next to this repo.
    for p in (Path(__file__).resolve().parents[2] / "adapter-canary.json",
              Path(__file__).resolve().parents[1] / "adapter-canary.json"):
        if p.is_file():
            return json.loads(p.read_text())
    return CANARY


def test_canary_matches_expected_tokens():
    c = load_canary()
    req = c["request"]
    engine = Engine(ScriptedRunner(len(req["prompt_ids"]), c["next_token_logits"]))
    out = replay(engine, [req])
    assert out["token_ids"][req["request_id"]] == c["expected_token_ids"]
    assert all(type(t) is int for t in out["token_ids"][req["request_id"]])
