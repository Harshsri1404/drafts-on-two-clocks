"""Practice driver following the PS: warmup, host monotonic clock, due arrivals passed in scheduled
order (ties by fixture order), every commit timestamped inside the callback, wait for the next
release when idle. Pressure: hold back non-steady requests until the first 4th-token commit of any
steady stream, then release them at trigger + offset."""
import time

WARMUP = [dict(request_id="w0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
          dict(request_id="w1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3)]


def replay(engine, reqs, pressure=False, deadline_s=90.0):
    steady_ids = {r["request_id"] for r in reqs if r.get("steady")} if pressure else set()
    t0 = time.perf_counter()
    now = lambda: (time.perf_counter() - t0) * 1000.0
    order = {r["request_id"]: i for i, r in enumerate(reqs)}
    held = [r for r in reqs if pressure and r["request_id"] not in steady_ids]
    pend = [(float(r["arrival_ms"]), order[r["request_id"]], r) for r in reqs if r not in held]
    sched, commits, tokens, st = {}, {r["request_id"]: [] for r in reqs}, {r["request_id"]: [] for r in reqs}, {"trig": None}
    need = {r["request_id"]: int(r["output_tokens"]) for r in reqs}
    done = [0]

    per_step = {}

    def emit(rid, tok):
        t = now()
        assert isinstance(tok, int) and isinstance(rid, str), 'emit(str_id, int_token)'
        per_step[rid] = per_step.get(rid, 0) + 1
        assert per_step[rid] <= 8, 'more than 8 commits for one request in one step'
        commits[rid].append(t); tokens[rid].append(tok)
        if len(tokens[rid]) == need[rid]:
            done[0] += 1
        if pressure and st["trig"] is None and rid in steady_ids and len(tokens[rid]) == 4:
            st["trig"] = t
            for r in held:
                pend.append((t + float(r["arrival_ms"]), order[r["request_id"]], r))

    arrived = 0
    while done[0] < len(reqs):
        t = now()
        if t > deadline_s * 1000:
            raise TimeoutError("replay exceeded %.0fs" % deadline_s)
        pend.sort(key=lambda x: (x[0], x[1]))
        due = []
        while pend and pend[0][0] <= t:
            s, _, r = pend.pop(0)
            sched[r["request_id"]] = s
            due.append({k: v for k, v in r.items() if k != "steady"})
        arrived += len(due)
        if arrived == done[0] and not due:                # nothing admitted/queued: wait for next release
            if not pend:
                raise RuntimeError("no work and nothing pending")
            wait = pend[0][0] - now()
            if wait > 2: time.sleep((wait - 1) / 1000.0)
            continue
        per_step.clear()
        engine.step(due, emit)
    return dict(token_ids=tokens, scheduled_arrival_ms=sched, commit_ms=commits), steady_ids


def warmup(factory):
    e = factory()
    replay(e, [dict(r) for r in WARMUP])
