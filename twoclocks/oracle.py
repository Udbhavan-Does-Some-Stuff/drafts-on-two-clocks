"""Reference outputs: each request alone, 128-token prefill chunks, greedy argmax."""
from __future__ import annotations

from typing import Any

from .runner import greedy_token


def oracle_tokens(runner: Any, prompt_ids: list[int], output_tokens: int, chunk: int = 128) -> list[int]:
    cache = runner.new_state()
    logits = None
    for start in range(0, len(prompt_ids), chunk):
        logits = runner.forward(cache, prompt_ids[start:start + chunk], start)
    out = [greedy_token(logits)]
    while len(out) < output_tokens:
        logits = runner.forward(cache, [out[-1]], len(prompt_ids) + len(out) - 1)
        out.append(greedy_token(logits))
    runner.release(cache)
    return out
