"""Judge adapter: make_engine(context, variant) returns a fresh engine.

Right now both variants run the target-only baseline schedule. The optimized
mechanism (e.g. chunked prefill with a decode-first budget) goes into
VARIANTS["optimized"]; "ablation" keeps that change switched off.
"""
from __future__ import annotations

from typing import Literal

from twoclocks.engine import BASELINE, Engine, SchedulerConfig
from twoclocks.runner import HFRunner

VARIANTS: dict[str, SchedulerConfig] = {
    "baseline": BASELINE,
    "optimized": BASELINE,   # TODO(step 4): enable the mechanism here
    "ablation": BASELINE,
}


def make_engine(context, variant: Literal["optimized", "ablation", "baseline"]) -> Engine:
    """Use context.target, context.device, context.eos_id and context.max_active."""
    base = VARIANTS[variant]
    config = SchedulerConfig(prefill_chunk=base.prefill_chunk,
                             prefill_chunks_per_step=base.prefill_chunks_per_step,
                             max_active=int(context.max_active))
    return Engine(HFRunner(context.target, context.device), config)
