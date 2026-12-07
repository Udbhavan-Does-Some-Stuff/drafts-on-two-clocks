"""Model runners: the only code that touches the model.

The engine talks to a runner, never to the model directly, so a later mechanism
(batched decode, a draft model) can swap the runner without changing the
scheduler, and tests can swap in a scripted runner.
"""
from __future__ import annotations

from typing import Any

import torch


def greedy_token(logits: torch.Tensor) -> int:
    """Argmax over the last dimension of a 1-D logits row, lowest ID winning ties.

    torch.argmax documents that it returns the first maximal index; the explicit
    comparison below makes the tie rule independent of that.
    """
    row = logits.float()
    best = row.max()
    return int(torch.nonzero(row == best)[0, 0].item())


class HFRunner:
    """One request per forward, per-request DynamicCache, FP16 target as loaded."""

    def __init__(self, model: Any, device: str):
        self.model = model
        self.device = device

    def new_state(self) -> Any:
        from transformers import DynamicCache

        return DynamicCache(config=self.model.config)

    @torch.inference_mode()
    def forward(self, cache: Any, token_ids: list[int], start: int) -> torch.Tensor:
        """Append token_ids at positions [start, start+len) and return last-position logits."""
        ids = torch.tensor([token_ids], dtype=torch.long, device=self.device)
        pos = torch.arange(start, start + len(token_ids), device=self.device).unsqueeze(0)
        out = self.model(input_ids=ids, position_ids=pos, past_key_values=cache,
                         use_cache=True, logits_to_keep=1)
        return out.logits[0, -1]

    def release(self, cache: Any) -> None:
        del cache


class ScriptedRunner:
    """Test runner that replays fixed next-token logits (adapter-canary.json).

    Row k holds the logits after the prompt plus k committed tokens, so the row
    is chosen from the absolute position of the last fed token.
    """

    def __init__(self, prompt_len: int, rows: list[list[float]]):
        self.prompt_len = prompt_len
        self.rows = rows

    def new_state(self) -> dict:
        return {}

    def forward(self, cache: dict, token_ids: list[int], start: int) -> torch.Tensor:
        last_pos = start + len(token_ids) - 1
        return torch.tensor(self.rows[last_pos - (self.prompt_len - 1)])

    def release(self, cache: dict) -> None:
        pass
