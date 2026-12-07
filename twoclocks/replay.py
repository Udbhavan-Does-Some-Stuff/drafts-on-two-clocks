"""Practice replay driver following the brief's recording rules."""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import torch

WARMUP = [
    dict(request_id="warm0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
    dict(request_id="warm1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3),
]
TRIGGER_COMMIT = 4      # first steady stream to commit its 4th token fires the trigger
DEADLINE_MS = 90_000
MAX_COMMITS_PER_STEP = 8


class ContractError(RuntimeError):
    pass


def replay(engine: Any, fixture: list[dict], pressure: bool = False,
           clock: Callable[[], float] = time.perf_counter) -> dict:
    """Run one timed replay. Returns token_ids, scheduled_arrival_ms, commit_ms."""
    budget = {r["request_id"]: int(r["output_tokens"]) for r in fixture}
    tokens: dict[str, list[int]] = {rid: [] for rid in budget}
    commits: dict[str, list[float]] = {rid: [] for rid in budget}
    scheduled: dict[str, float] = {}

    steady = {r["request_id"] for r in fixture if r.get("steady")} if pressure else set()
    # (fixture index, request) still waiting for release; in pressure mode
    # non-steady requests wait for the trigger before they get a time.
    pending = []
    for i, r in enumerate(fixture):
        if pressure and r["request_id"] not in steady:
            pending.append([i, r, None])
        else:
            pending.append([i, r, float(r["arrival_ms"])])
            scheduled[r["request_id"]] = float(r["arrival_ms"])
    trigger_ms: list[float] = []
    per_step: dict[str, int] = {}

    t0 = clock()

    def now_ms() -> float:
        return (clock() - t0) * 1000.0

    def emit(rid: str, tok: int) -> None:
        t = now_ms()
        if type(tok) is not int:
            raise ContractError(f"{rid}: token {tok!r} is not a Python int")
        if rid not in tokens or rid not in released:
            raise ContractError(f"emit for unknown or unreleased request {rid!r}")
        if len(tokens[rid]) >= budget[rid]:
            raise ContractError(f"{rid}: more than {budget[rid]} tokens")
        per_step[rid] = per_step.get(rid, 0) + 1
        if per_step[rid] > MAX_COMMITS_PER_STEP:
            raise ContractError(f"{rid}: more than {MAX_COMMITS_PER_STEP} commits in one step")
        tokens[rid].append(tok)
        commits[rid].append(t)
        if (pressure and not trigger_ms and rid in steady
                and len(tokens[rid]) == TRIGGER_COMMIT):
            trigger_ms.append(t)
            for p in pending:
                if p[2] is None:
                    p[2] = t + float(p[1]["arrival_ms"])
                    scheduled[p[1]["request_id"]] = p[2]

    released: set[str] = set()
    while True:
        t = now_ms()
        if t > DEADLINE_MS:
            raise TimeoutError("replay exceeded 90 s")
        due = sorted((p for p in pending if p[2] is not None and p[2] <= t),
                     key=lambda p: (p[2], p[0]))
        if not due:
            outstanding = any(len(tokens[rid]) < budget[rid] for rid in released)
            if not outstanding:
                times = [p[2] for p in pending if p[2] is not None]
                if not times:
                    if not pending:
                        break
                    raise ContractError("held requests but no trigger and no work")
                time.sleep(max(0.0, (min(times) - now_ms()) / 1000.0))
                continue
        for p in due:
            pending.remove(p)
            released.add(p[1]["request_id"])
        arrivals = [dict(request_id=p[1]["request_id"], arrival_ms=p[2],
                         prompt_ids=list(p[1]["prompt_ids"]),
                         output_tokens=int(p[1]["output_tokens"])) for p in due]
        per_step.clear()
        engine.step(arrivals, emit)
        if not pending and all(len(tokens[r]) == budget[r] for r in budget):
            break

    return dict(token_ids=tokens, scheduled_arrival_ms=scheduled, commit_ms=commits,
                trigger_ms=trigger_ms[0] if trigger_ms else None)


def nearest_rank_p95(values: list[float]) -> float:
    v = sorted(values)
    return v[math.ceil(0.95 * len(v)) - 1]


def trial_metrics(trial: dict, steady: set[str], reference: dict[str, list[int]] | None) -> dict:
    sched, commits, toks = trial["scheduled_arrival_ms"], trial["commit_ms"], trial["token_ids"]
    ttft = [commits[r][0] - sched[r] for r in toks]
    makespan = max(c[-1] for c in commits.values()) - min(sched.values())
    m = dict(p95_ttft_ms=nearest_rank_p95(ttft), makespan_ms=makespan)
    if steady:
        worst = [max(b - a for a, b in zip(commits[r], commits[r][1:])) for r in steady]
        m["p95_worst_gap_ms"] = nearest_rank_p95(worst)
    if reference is not None:
        m["exact_fraction"] = sum(toks[r] == reference[r] for r in toks) / len(toks)
    m["peak_allocated_mib"] = trial.get("peak_allocated_mib")
    return m


def timed_trial(make: Callable[[], Any], fixture: list[dict], pressure: bool, device: str) -> dict:
    engine = make()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    result = replay(engine, fixture, pressure)
    if device == "cuda":
        torch.cuda.synchronize()
        result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    else:
        result["peak_allocated_mib"] = None
    result["counters"] = vars(engine.counters) if hasattr(engine, "counters") else {}
    return result


def warmup(make: Callable[[], Any]) -> None:
    replay(make(), WARMUP)
