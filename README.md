# Drafts on Two Clocks · engine

Target-only baseline engine behind the judge adapter, plus the practice replay
driver. Qwen2.5-1.5B FP16, greedy, exact against the single-request oracle....

## Layout

| Path | What it is |
| --- | --- |
| `submission.py` | Judge adapter. `make_engine(context, variant)`; variant configs live in `VARIANTS`. |
| `twoclocks/engine.py` | Scheduler: admit FIFO ≤ 8, decode phase, prefill phase, retire. All knobs in `SchedulerConfig`. |
| `twoclocks/runner.py` | Only code that calls the model (`HFRunner`), plus `greedy_token` (lowest ID wins ties) and the scripted canary runner. |
| `twoclocks/oracle.py` | Each request alone, 128-token chunks, greedy. Used to check every token. |
| `twoclocks/replay.py` | Practice driver: warmup, due-arrival release, Pressure trigger, host-ready timestamps, contract checks, metrics. |
| `run_practice.py` | Writes `results/practice.json` (baseline, optimized, ablation × burst, pressure × 3 trials). |
| `tests/` | Canary test and CPU tests on a random tiny Qwen2. |
| `benchmark/`, `public-workloads.json`, `adapter-canary.json` | Unmodified files from the participant kit (tokenizer script, T4 setup, practice traces, canary). |
| `colab_baseline.ipynb` | Colab T4 walkthrough: tokenize, setup, tests, practice run. |

## One step of the engine

1. New arrivals join the queue; admit FIFO while fewer than 8 are active.
2. Every admitted request that already has a token decodes one more, in admission order.
3. One 128-token prefill chunk for the oldest request still in prefill; the final chunk's logits give its first token.
4. Finished requests drop their KV cache.

With `SchedulerConfig()` defaults this is exactly the brief's reference baseline.
Right now `optimized` and `ablation` both point at the baseline config; the
mechanism goes into `VARIANTS["optimized"]`.

## Run

CPU tests (no GPU, no model download):

```bash
python -m pytest -q tests
```

On one Colab T4 (see `colab_baseline.ipynb`):

```bash
python benchmark/setup_t4.py
python benchmark/prepare_inputs.py --out public-inputs.json
python run_practice.py --inputs public-inputs.json --out results/practice.json
```

`--variants baseline` and `--workloads burst` limit a run; `--trials` sets the count.
The script exits non-zero if any variant emits a token that differs from the oracle.
