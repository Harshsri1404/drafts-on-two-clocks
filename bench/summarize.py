"""Prints median-of-trials metrics from results/practice.json:  python -m bench.summarize"""
import json, statistics
from bench import metrics

data = json.load(open("results/practice.json"))
manifest = json.load(open("public-workloads.json"))
print(data["environment"])
for name, variants in data["workloads"].items():
    steady = {r["request_id"] for r in manifest[name] if r.get("steady")} or None
    ref = variants["baseline"]["trials"][0]["token_ids"]
    for variant, v in variants.items():
        rows = [metrics.summarize(t, steady, ref) for t in v["trials"]]
        out = {k: round(statistics.median(r[k] for r in rows), 2) for k in rows[0] if isinstance(rows[0][k], (int, float))}
        out["exact_fraction"] = min(r["exact_fraction"] for r in rows)
        out["peak_MiB"] = round(max(t["peak_allocated_mib"] for t in v["trials"]))
        print(name, variant, out)
