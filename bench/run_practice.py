"""Reproduces results/practice.json:  python -m bench.run_practice --inputs public-inputs.json
Variants: baseline / optimized / ablation, 3 trials per workload, warmup before each variant."""
import argparse, json, sys, torch
from bench import driver, metrics, traces
from bench.context import load_context, env_info
from submission import make_engine

VARIANTS = ["baseline", "optimized", "ablation"]


def trial_record(rec, peak):
    # NOTE: the PS wording ("three fields keyed by request ID") is ambiguous; change ONLY here if the kit's validator disagrees.
    return dict(peak_allocated_mib=peak, token_ids=rec["token_ids"], scheduled_arrival_ms=rec["scheduled_arrival_ms"],
                commit_ms=rec["commit_ms"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs"); ap.add_argument("--out", default="results/practice.json")
    ap.add_argument("--tiny", action="store_true"); ap.add_argument("--trials", type=int, default=3)
    a = ap.parse_args()
    ctx = load_context(a.tiny)
    if a.inputs:
        burst, press = traces.load_inputs(a.inputs)
    else:
        assert a.tiny, "pass --inputs public-inputs.json (from benchmark/prepare_inputs.py)"
        burst, press = traces.synthetic(512, 1, "burst", 48, 6, 30, 10), traces.synthetic(512, 2, "pressure", 48, 14, 30, 10)
    out = dict(environment=env_info(ctx), workloads={})
    for wname, reqs, pressure in (("burst", burst, False), ("pressure", press, True)):
        ref, out["workloads"][wname] = None, {}
        for v in VARIANTS:
            f = lambda: make_engine(ctx, v)
            driver.warmup(f)
            trials = []
            for _ in range(a.trials):
                eng = f()
                if ctx.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                rec, steady = driver.replay(eng, [dict(r) for r in reqs], pressure=pressure)
                peak = torch.cuda.max_memory_allocated() / 2 ** 20 if ctx.device == "cuda" else 0.0
                trials.append(trial_record(rec, peak))
                if ref is None:
                    ref = rec["token_ids"]                       # first baseline trial = local oracle proxy
                s = metrics.summarize(rec, steady if pressure else None, ref)
                print(f"{wname:8s} {v:9s} exact={s['exact_fraction']:.2f} makespan={s['makespan_ms']:.0f}ms "
                      f"p95_ttft={s['p95_ttft_ms']:.0f}ms" + (f" p95_worst_gap={s['p95_worst_gap_ms']:.0f}ms" if pressure else "") +
                      f" peakMiB={peak:.0f}", flush=True)
                if v == "optimized" and hasattr(eng, "trace"):
                    json.dump(eng.trace, open(f"results/trace_{wname}.json", "w"))
            out["workloads"][wname][v] = dict(trials=trials)
    json.dump(out, open(a.out, "w"))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
