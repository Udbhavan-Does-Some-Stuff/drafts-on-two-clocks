"""Step-driven engine behind the judge adapter.

One call to step():
  1. Queue new arrivals in the order given, then admit FIFO up to max_active.
  2. Decode phase: each admitted request that already has a committed token
     gets one decode forward, in admission order, and commits one token.
  3. Prefill phase: up to `prefill_chunks_per_step` chunks of at most
     `prefill_chunk` tokens, each for the oldest request still in prefill. The
     final chunk's logits give the first committed token.
  4. Finished requests free their cache.

With the defaults (128-token chunks, one chunk per step, one request per
forward) this is exactly the reference baseline in the brief. Every scheduling
choice lives in SchedulerConfig so one mechanism can be switched off for an
ablation.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable

from .runner import greedy_token


@dataclass(frozen=True)
class SchedulerConfig:
    prefill_chunk: int = 128            # tokens per prefill forward
    prefill_chunks_per_step: int = 1    # prefill forwards after the decode phase
    max_active: int = 8


BASELINE = SchedulerConfig()


@dataclass
class Active:
    request_id: str
    prompt_ids: list[int]
    output_tokens: int
    cache: Any
    prefilled: int = 0                     # prompt tokens already in the cache
    committed: list[int] = field(default_factory=list)

    @property
    def in_prefill(self) -> bool:
        return self.prefilled < len(self.prompt_ids)

    @property
    def done(self) -> bool:
        return len(self.committed) >= self.output_tokens


@dataclass
class Counters:
    steps: int = 0
    decode_forwards: int = 0
    prefill_forwards: int = 0
    prefill_tokens: int = 0


class Engine:
    def __init__(self, runner: Any, config: SchedulerConfig = BASELINE):
        self.runner = runner
        self.config = config
        self.queue: deque[dict] = deque()
        self.active: list[Active] = []        # admission order
        self.counters = Counters()

    # -- public contract -------------------------------------------------
    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        self.counters.steps += 1
        self.queue.extend(arrivals)
        self._admit()
        self._decode_phase(emit)
        self._prefill_phase(emit)
        self._retire()

    @property
    def idle(self) -> bool:
        return not self.queue and not self.active

    # -- phases -----------------------------------------------------------
    def _admit(self) -> None:
        while self.queue and len(self.active) < self.config.max_active:
            r = self.queue.popleft()
            self.active.append(Active(
                request_id=r["request_id"], prompt_ids=list(r["prompt_ids"]),
                output_tokens=int(r["output_tokens"]), cache=self.runner.new_state()))

    def _decode_phase(self, emit: Callable[[str, int], None]) -> None:
        for a in self.active:
            if a.in_prefill or a.done or not a.committed:
                continue
            # Position of the last committed token = prompt + committed - 1.
            pos = len(a.prompt_ids) + len(a.committed) - 1
            logits = self.runner.forward(a.cache, [a.committed[-1]], pos)
            self.counters.decode_forwards += 1
            self._commit(a, greedy_token(logits), emit)

    def _prefill_phase(self, emit: Callable[[str, int], None]) -> None:
        for _ in range(self.config.prefill_chunks_per_step):
            a = next((x for x in self.active if x.in_prefill), None)
            if a is None:
                return
            start = a.prefilled
            end = min(start + self.config.prefill_chunk, len(a.prompt_ids))
            logits = self.runner.forward(a.cache, a.prompt_ids[start:end], start)
            a.prefilled = end
            self.counters.prefill_forwards += 1
            self.counters.prefill_tokens += end - start
            if not a.in_prefill:
                self._commit(a, greedy_token(logits), emit)

    def _commit(self, a: Active, token: int, emit: Callable[[str, int], None]) -> None:
        # EOS is an ordinary token: requests always run to output_tokens.
        a.committed.append(token)
        emit(a.request_id, token)

    def _retire(self) -> None:
        keep = []
        for a in self.active:
            if a.done:
                self.runner.release(a.cache)
                a.cache = None
            else:
                keep.append(a)
        self.active = keep
