"""One-shot T4 diagnostic.  Colab:  python -m bench.diagnose_t4 --inputs /content/public-inputs.json \
                                      --workloads /content/drafts-on-two-clocks/public-workloads.json
Answers the questions that decide the design (scoring: exactness gates everything, speed is capped at 2x):
  S1  Is the oracle's logit-slicing choice (full logits vs logits_to_keep=1) token-relevant?  + logit-margin statistics
  S2  Which attention-call style is BIT-IDENTICAL to the HF reference?  Is batched decode bit-identical to batch-1?
  S3  End-to-end: exact fraction of each engine config vs the oracle on public + natural random traces
  S4  Forward-pass timings (is eager decode CPU-bound?)  vs the memory-bandwidth floor
--tiny runs the same code on a CPU toy model (smoke test only)."""
import argparse, itertools, json, statistics, time
import torch
from transformers import DynamicCache
from bench import driver, traces
from bench.context import load_context, load_tokenizer
from bench.oracle import oracle_tokens
from engine.baseline import BaselineEngine
from engine.cache import SlotCache
from engine.engine import make_engine
from engine.model import FusedModel

OUT = {}


def hr(t):
    print("\n" + "=" * 8 + " " + t + " " + "=" * 8, flush=True)


def margin_stats(margins):
    m = [x for v in margins.values() for x in v]
    n = len(m)
    return {"tokens": n, **{f"frac_margin<={th}": round(sum(x <= th for x in m) / n, 5) for th in (0.0, 0.0079, 0.02, 0.05, 0.1, 0.25)}}


# ---------------------------------------------------------------- S2 helpers
@torch.no_grad()
def hf_logit_trace(ctx, prompt, n_dec, chunk):
    cache, t, dev = DynamicCache(), ctx.target, ctx.device
    fwd = lambda x: t(input_ids=torch.tensor([x], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[0, -1].clone()
    done, lg = 0, None
    while done < len(prompt):
        take = min(chunk, len(prompt) - done); lg = fwd(prompt[done:done + take]); done += take
    logits, fed = [lg], []
    for _ in range(n_dec):
        tok = int(torch.argmax(lg)); fed.append(tok); lg = fwd([tok]); logits.append(lg)
    return logits, fed


@torch.no_grad()
def ours_logit_trace(ctx, prompt, fed, flags, co_prompts, chunk):
    m = FusedModel(ctx.target, **flags)
    cache = SlotCache(len(m.layers), 8, m.nkv, getattr(ctx, "l_max", 832), m.hd, m.dtype, m.device)
    def prefill(slot, p):
        done, lg = 0, None
        while done < len(p):
            take = min(chunk, len(p) - done)
            _, _, lg = m.forward(cache, [], [(slot, p[done:done + take], done, done + take == len(p))], return_logits=True)
            done += take
        return lg[0].clone()
    first = prefill(0, prompt)
    for j, cp in enumerate(co_prompts):
        prefill(1 + j, cp)
    logits = [first]
    for i, tok in enumerate(fed):
        dec = [(0, tok, len(prompt) + i)] + [(1 + j, 1, len(cp) + i) for j, cp in enumerate(co_prompts)]
        _, _, lg = m.forward(cache, dec, [], return_logits=True)
        logits.append(lg[0].clone())
    return logits


def s2_probe(ctx, prompts, chunk, n_dec=6):
    refs = [hf_logit_trace(ctx, p, n_dec, chunk) for p in prompts]
    rows = []
    for pr, cd, nat in itertools.product([False, True], repeat=3):
        flags = dict(per_row_decode=pr, causal_first_chunk=cd, native_gqa=nat)
        for co in (0, 3):
            co_prompts = [prompts[(i + 1) % len(prompts)] for i in range(co)]
            eq_pre = eq_dec = tot_dec = 0; mx = 0.0
            for p, (ref, fed) in zip(prompts, refs):
                got = ours_logit_trace(ctx, p, fed, flags, co_prompts, chunk)
                eq_pre += torch.equal(ref[0], got[0])
                for a, b in zip(ref[1:], got[1:]):
                    eq_dec += torch.equal(a, b); tot_dec += 1
                    mx = max(mx, float((a.float() - b.float()).abs().max()))
                mx = max(mx, float((ref[0].float() - got[0].float()).abs().max()))
            rows.append(dict(per_row_decode=pr, causal_first_chunk=cd, native_gqa=nat, decode_batch=1 + co,
                             prefill_bitexact=f"{eq_pre}/{len(prompts)}", decode_bitexact=f"{eq_dec}/{tot_dec}", max_abs_logit_diff=round(mx, 4)))
    return rows


# ---------------------------------------------------------------- S4 timing
def timing(ctx, chunk):
    m = FusedModel(ctx.target, per_row_decode=True, causal_first_chunk=True, native_gqa=True)
    cache = SlotCache(len(m.layers), 8, m.nkv, getattr(ctx, "l_max", 832), m.hd, m.dtype, m.device)
    V = ctx.target.config.vocab_size
    def med(f, reps=7):
        ts = []
        for i in range(reps + 2):
            t0 = time.perf_counter(); f(); t1 = time.perf_counter()
            if i >= 2: ts.append((t1 - t0) * 1000)
        return round(statistics.median(ts), 2)
    big = 4 * chunk if ctx.device == "cuda" else 4 * chunk
    res = {}
    wbytes = sum(p.numel() * p.element_size() for p in ctx.target.parameters())
    res["weights_GB"] = round(wbytes / 1e9, 2); res["bandwidth_floor_ms@320GBps"] = round(wbytes / 320e9 * 1000, 2)
    # HF batch-1 decode (what the baseline does per stream)
    c = DynamicCache(); t = ctx.target; dev = ctx.device
    with torch.no_grad():
        t(input_ids=torch.ones(1, chunk, dtype=torch.long, device=dev), past_key_values=c, use_cache=True, logits_to_keep=1)
        def hf_dec():
            o = t(input_ids=torch.ones(1, 1, dtype=torch.long, device=dev), past_key_values=c, use_cache=True, logits_to_keep=1)
            int(torch.argmax(o.logits[0, -1]))
        res["hf_batch1_decode_ms"] = med(hf_dec)
        def hf_pre(n):
            def f():
                cc = DynamicCache()
                o = t(input_ids=torch.ones(1, n, dtype=torch.long, device=dev), past_key_values=cc, use_cache=True, logits_to_keep=1)
                int(torch.argmax(o.logits[0, -1]))
            return f
        for n in (chunk, 2 * chunk, big if big <= getattr(ctx, "l_max", 832) else 2 * chunk):
            res[f"hf_prefill_{n}_ms"] = med(hf_pre(n))
    for nd in (1, 2, 4, 7):
        dec = [(s, 1 % V, 100) for s in range(nd)]
        res[f"ours_decode_n{nd}_ms"] = med(lambda: m.forward(cache, dec, []))
    for nd, p in ((4, chunk), (4, 2 * chunk), (4, chunk // 2)):
        dec = [(s, 1 % V, 100) for s in range(nd)]
        res[f"ours_fused_dec{nd}+pre{p}_ms"] = med(lambda: m.forward(cache, dec, [(7, [2 % V] * p, 0, True)]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs"); ap.add_argument("--workloads"); ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--out", default="results/diagnose_t4.json")
    a = ap.parse_args()
    ctx = load_context(a.tiny)
    CH = 16 if a.tiny else 128
    sc = 8 if a.tiny else 1
    tok = None if a.tiny else load_tokenizer()
    manifest = json.load(open(a.workloads)) if a.workloads else None
    if a.inputs:
        burst, press = traces.load_inputs(a.inputs)
    else:
        burst, press = traces.synthetic(512, 1, "burst", 48, 6, 30, 10), traces.synthetic(512, 2, "pressure", 48, 14, 30, 10)
    pub = burst + press
    nat = lambda reqs, seed: traces.naturalize(reqs, lambda s: tok.encode(s, add_special_tokens=False), manifest, seed) if (tok and manifest) else reqs

    hr("S1 oracle sensitivity + margins (public requests)")
    tA, mA = oracle_tokens(ctx, pub, CH, full_logits=False, want_margins=True)
    tB = oracle_tokens(ctx, pub, CH, full_logits=True)
    diff = [r for r in tA if tA[r] != tB[r]]
    OUT["S1"] = dict(mismatch_requests=diff, n=len(pub), margins=margin_stats(mA))
    print("logits_to_keep=1 vs full-logits oracle: mismatching requests:", diff or "none", "of", len(pub))
    print("margin stats (top1-top2 fp16 logits):", OUT["S1"]["margins"])

    hr("S2 bitwise fidelity of our forward vs HF reference")
    L = [37, 128, 129, 300, 512, 700] if not a.tiny else [5, 16, 17, 30]
    if a.quick: L = L[1:4]
    if tok and manifest:
        base_ids = tok.encode(manifest["common"] + "\n".join(manifest["records"]) + "\nNext entry:", add_special_tokens=False)
        prompts = [((base_ids[i:] + base_ids[:i]) * 10)[:l] for i, l in enumerate(L)]   # rotated natural text
    else:
        import random; rng = random.Random(0); V = ctx.target.config.vocab_size
        prompts = [[rng.randrange(V) for _ in range(l)] for l in L]
    rows = s2_probe(ctx, prompts, CH)
    OUT["S2"] = rows
    print(f"{'per_row':>7} {'causal1':>7} {'gqa':>5} {'batch':>5} | {'prefill bitexact':>16} {'decode bitexact':>16} {'max|dlogit|':>11}")
    for r in rows:
        print(f"{str(r['per_row_decode']):>7} {str(r['causal_first_chunk']):>7} {str(r['native_gqa']):>5} {r['decode_batch']:>5} | "
              f"{r['prefill_bitexact']:>16} {r['decode_bitexact']:>16} {r['max_abs_logit_diff']:>11}")

    hr("S3 end-to-end exactness vs oracle (tokens)")
    F = dict(per_row_decode=True, causal_first_chunk=True, native_gqa=True)
    cfgs = {
        "R0-baseline": lambda: BaselineEngine(ctx, chunk=CH),
        "R1-b128": lambda: make_engine(ctx, "R1", fixed_budget=128 // sc),
        "R2-b128": lambda: make_engine(ctx, "R2", fixed_budget=128 // sc),
        "R2-b128-faithful": lambda: make_engine(ctx, "R2", fixed_budget=128 // sc, **F),
        "R2-b256-faithful": lambda: make_engine(ctx, "R2", fixed_budget=256 // sc, **F),
        "R3-adaptive-faithful": lambda: make_engine(ctx, "R3", **F),
    }
    trace_list = [("public-burst", burst, False), ("public-pressure", press, True)]
    n_syn = 2 if a.quick else (3 if a.tiny else 8)
    for sd in range(n_syn):
        for kind in ("burst", "pressure"):
            if a.tiny:
                rq = traces.synthetic(512, 100 + sd, kind, 48, 8, 30, 12)
            else:
                rq = nat(traces.synthetic(tok.vocab_size if tok else 512, 100 + sd, kind, 768, 40, 600, 14), sd)
            trace_list.append((f"nat-{kind}-{sd}", rq, kind == "pressure"))
    score = {k: [0, 0, 0] for k in cfgs}          # exact requests, total requests, inexact traces
    all_margins = {}
    for name, rq, pr in trace_list:
        ref, mg = oracle_tokens(ctx, rq, CH, False, True)
        all_margins.update({f"{name}/{k}": v for k, v in mg.items()})
        line = f"{name:18s} n={len(rq):2d} |"
        for cn, f in cfgs.items():
            try:
                rec, _ = driver.replay(f(), [dict(r) for r in rq], pressure=pr, deadline_s=120)
                ex = sum(rec["token_ids"][r] == ref[r] for r in ref)
            except Exception as e:                       # report, don't hide
                ex = -1; print("   ERROR", cn, repr(e)[:120])
            score[cn][0] += max(ex, 0); score[cn][1] += len(ref); score[cn][2] += (ex != len(ref))
            short = cn.replace("-faithful", "F").replace("-adaptive", "A").replace("baseline", "base").replace("-", "")
            line += f" {short}:{ex}/{len(ref)}"
        print(line, flush=True)
    OUT["S3"] = {k: dict(exact=v[0], total=v[1], inexact_traces=v[2]) for k, v in score.items()}
    OUT["S3_margins_natural"] = margin_stats(all_margins)
    print("\nSUMMARY  config -> exact requests / total  (inexact traces)")
    for k, v in score.items():
        print(f"  {k:24s} {v[0]}/{v[1]}  ({v[2]} inexact traces of {len(trace_list)})")
    print("margin stats over all traces:", OUT["S3_margins_natural"])

    hr("S4 timings (ms)")
    OUT["S4"] = timing(ctx, CH)
    for k, v in OUT["S4"].items():
        print(f"  {k:32s} {v}")

    json.dump(OUT, open(a.out, "w"), indent=1)
    print("\nwrote", a.out)


if __name__ == "__main__":
    main()
