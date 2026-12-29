import math


def nearest_rank_p95(vals):
    s = sorted(vals)
    return s[math.ceil(0.95 * len(s)) - 1]


def ttfts(rec):
    return {rid: rec["commit_ms"][rid][0] - rec["scheduled_arrival_ms"][rid] for rid in rec["commit_ms"]}


def worst_gaps(rec, steady_ids):
    out = {}
    for rid in steady_ids:
        c = rec["commit_ms"][rid]
        out[rid] = max(b - a for a, b in zip(c, c[1:]))
    return out


def summarize(rec, steady_ids=None, ref_tokens=None):
    t = ttfts(rec)
    s = {"makespan_ms": max(c[-1] for c in rec["commit_ms"].values()) - min(rec["scheduled_arrival_ms"].values()),
         "p95_ttft_ms": nearest_rank_p95(list(t.values()))}
    if steady_ids:
        g = worst_gaps(rec, steady_ids)
        s["p95_worst_gap_ms"] = nearest_rank_p95(list(g.values()))
        s["steady_worst_gaps_ms"] = g
    if ref_tokens is not None:
        ok = sum(rec["token_ids"][r] == ref_tokens[r] for r in ref_tokens)
        s["exact_fraction"] = ok / len(ref_tokens)
    return s
