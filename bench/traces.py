"""Trace builders. A request: {request_id, arrival_ms, prompt_ids, output_tokens, [steady]}."""
import random


def _toks(rng, n, vocab):
    return [rng.randrange(vocab) for _ in range(n)]


def public_like(vocab, seed=0):
    """Same shape as the public practice traces (random token content; real content comes from
    prepare_inputs.py -> public-inputs.json, see load_inputs)."""
    rng = random.Random(seed)
    rows = [(0, [128, 512, 512, 256]), (80, [128, 512, 256]), (160, [512, 128, 256]), (240, [512, 128])]
    burst, i = [], 0
    for t, lens in rows:
        for L in lens:
            burst.append(dict(request_id=f"b{i}", arrival_ms=t, prompt_ids=_toks(rng, L, vocab), output_tokens=24)); i += 1
    press = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=_toks(rng, 128, vocab), output_tokens=48, steady=True) for i in range(4)]
    j = 0
    for off in (0, 40, 100, 160):
        for _ in range(2):
            press.append(dict(request_id=f"l{j}", arrival_ms=off, prompt_ids=_toks(rng, 768, vocab), output_tokens=16)); j += 1
    return burst, press


def load_inputs(path):
    """Loads public-inputs.json ({'burst': [...], 'pressure': [...]}). Field names follow the PS
    (request_id, arrival_ms, prompt_ids, output_tokens, steady) -- adjust here if the kit differs."""
    import json
    d = json.load(open(path))
    return d["burst"], d["pressure"]


def synthetic(vocab, seed, kind="burst", max_prompt=768, max_out=64, max_offset=5000, max_req=24):
    """Random trace spanning the hidden envelope: 1-24 requests, odd lengths, repeated prompts,
    shared prefixes, near matches, simultaneous + irregular arrivals."""
    rng = random.Random(seed)
    n = rng.randint(1, max_req) if kind == "burst" else rng.randint(5, max_req)
    reqs, pool = [], []
    n_steady = 4 if kind == "pressure" else 0
    for i in range(n):
        steady = i < n_steady
        L = rng.choice([1, rng.randint(1, max_prompt), rng.randint(1, max_prompt), max_prompt, max(1, max_prompt // 6)])
        if steady:
            L = rng.randint(1, max(1, max_prompt // 6))
        mode = rng.random()
        if pool and mode < 0.25:                                   # exact repeat
            p = list(rng.choice(pool))
        elif pool and mode < 0.5:                                  # shared prefix / near match
            base = rng.choice(pool); k = rng.randint(1, len(base))
            p = base[:k] + _toks(rng, max(0, L - k), vocab)
            if rng.random() < 0.5 and p:
                p[rng.randrange(len(p))] = rng.randrange(vocab)    # near match: one token differs
        else:
            p = _toks(rng, L, vocab)
        p = (p or [rng.randrange(vocab)])[:max_prompt]
        pool.append(p)
        out = rng.randint(min(12, max_out) if steady else 1, max_out)
        off = 0 if (steady or rng.random() < 0.3) else rng.randint(0, max_offset)
        r = dict(request_id=f"{'s' if steady else 'r'}{i}", arrival_ms=off, prompt_ids=p, output_tokens=out)
        if steady:
            r["steady"] = True
        reqs.append(r)
    if kind == "pressure" and not any(r["arrival_ms"] == 0 and not r.get("steady") for r in reqs[n_steady:]):
        reqs[-1]["arrival_ms"] = 0                                 # >=1 delayed request at offset zero
    return reqs


def naturalize(reqs, encode, manifest, seed=0):
    """Replace random-token prompts by natural text (shuffled public records, tiled+truncated like prepare_inputs.py)
    so logit margins are realistic. Identical prompts stay identical. `encode(text)->ids` is the tokenizer."""
    rng = random.Random(seed)
    cache = {}
    for r in reqs:
        key = tuple(r["prompt_ids"])
        if key not in cache:
            recs = list(manifest["records"]); rng.shuffle(recs)
            ids = encode(manifest["common"] + "\n".join(recs) + "\nNext entry:")
            L = len(key)
            cache[key] = (ids * ((L + len(ids) - 1) // len(ids)))[:L]
        r["prompt_ids"] = list(cache[key])
    return reqs
