"""Fit the step-latency cost model on the actual GPU.  Colab:  python -m bench.profile_cost
Writes engine/cost_model.json. (--tiny only exercises the code path on CPU; its numbers are meaningless.)"""
import argparse, itertools, json, statistics, time, torch
from bench.context import load_context
from engine.cache import SlotCache
from engine.model import FusedModel
from engine.scheduler import CostModel


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tiny", action="store_true"); ap.add_argument("--reps", type=int, default=7)
    a = ap.parse_args()
    ctx = load_context(a.tiny); m = FusedModel(ctx.target)
    l_max = getattr(ctx, "l_max", 832)
    cache = SlotCache(len(m.layers), 8, m.nkv, l_max, m.hd, m.dtype, m.device)
    V = ctx.target.config.vocab_size
    max_p = l_max - 64 if not a.tiny else 40
    ptoks_grid = [p for p in (0, 16, 32, 64, 128, 192, 256, 384, 512, 768) if p <= max_p] if not a.tiny else [0, 8, 16, 32]
    ctx_grid = [64, 256, 512] if not a.tiny else [8, 16]
    samples = []
    for n_dec, p, c in itertools.product((0, 1, 2, 4, 7), ptoks_grid, ctx_grid):
        if n_dec == 0 and p == 0:
            continue
        dec = [(s, 1 % V, c) for s in range(n_dec)]
        chunks = [(7, [2 % V] * p, c if c + p <= l_max else 0, True)] if p else []
        ts = []
        for i in range(a.reps + 2):
            if m.device.type == "cuda": torch.cuda.synchronize()
            t0 = time.perf_counter(); m.forward(cache, dec, chunks); t1 = time.perf_counter()
            if i >= 2: ts.append((t1 - t0) * 1000)           # forward() ends in a host sync
        samples.append((n_dec, p, c, statistics.median(ts)))
    cm = CostModel(); rmse = cm.fit(samples)
    print("fit: t0=%.2f a=%.3f b=%.4f c=%.4f  rmse=%.2f ms over %d points" % (cm.t0, cm.a, cm.b, cm.c, rmse, len(samples)))
    json.dump(dict(samples=samples), open("results/cost_samples.json", "w"))
    if not a.tiny:
        cm.save()
    else:
        print("(tiny run: not saving engine/cost_model.json)")


if __name__ == "__main__":
    main()
