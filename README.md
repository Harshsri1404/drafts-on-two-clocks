# Drafts on Two Clocks - stall-free inference engine (IICPC Winter AI Hackathon 2026)

## Idea
A running stream's worst token gap depends on the longest step it waits through, and a newcomer's
time to first token on how soon its prompt is processed. The engine (1) serves all decoding streams
in one forward pass, (2) adds a bounded prefill chunk to that same pass, (3) sizes the chunk with a
cost model fitted on the T4, and (4) uses a larger prefill budget when no stream is decoding.

## Results (Colab T4, public practice traces, median of 3 trials)
| Metric | Baseline | Optimized | Ablation |
|---|---|---|---|
| Burst p95 time to first token (ms) | 8652 | 1211 | 1490 |
| Burst makespan (ms) | 12901 | 2286 | 2571 |
| Pressure p95 worst token gap (ms) | 437 | 95 | 114 |
| Pressure p95 time to first token (ms) | 13346 | 1590 | 1812 |
| Pressure makespan (ms) | 14883 | 2795 | 2872 |
| Peak GPU MiB, Burst / Pressure | 3044 / 3244 | 3193 / 3204 | 3193 / 3198 |

All trials matched the first baseline trial token for token. The ablation runs decode and prefill as
separate forward passes and is otherwise identical to the optimized engine.
Raw data: [results/practice.json](results/practice.json).

## Run (Colab T4)
From the repository root, on a T4 runtime, one command reproduces `results/practice.json`:
```
python reproduce.py
```
It installs the pinned kit environment, prepares the public inputs, fits the cost model only if
`engine/cost_model.json` is absent, runs baseline / optimized / ablation and prints a summary.
Logic check on a tiny CPU model: `python -m tests.test_tiny_cpu`.

## Layout
- `submission.py`: `make_engine(context, variant)`, variants `optimized` and `ablation` (`baseline` for our runner)
- `engine/engine.py` step loop, `engine/scheduler.py` cost model and planner, `engine/model.py` combined forward,
  `engine/cache.py` slot KV cache, `engine/baseline.py` reference baseline
- `bench/`: replay driver, metrics, trace generators, profiler, diagnostics
- `results/`: raw run data, per-step traces, T4 diagnostic log
- `benchmark/`, `public-workloads.json`, `adapter-canary.json`: copied from the organizers' participant kit
- `tests/`: CPU logic tests and adapter canary check
- `reproduce.py`: one-command rerun; `COLAB.md`: runbook; `DEVLOG.md`: engineering notes
- `report.pdf`: project report

## Known limit
Output is not bit-identical to the reference logits. In the T4 stress test, the batched configurations
tested matched 157 of 158 requests (`results/diagnose_log.txt`).
