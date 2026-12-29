"""Step-driven inference engine: ingest -> admit -> plan -> forward -> sample -> emit -> trace."""
import time
from dataclasses import dataclass, field
import torch
from .cache import SlotCache
from .model import FusedModel
from .scheduler import CostModel, EngineConfig, Planner

QUEUED, PREFILL, DECODE, DONE = "queued", "prefill", "decode", "done"


@dataclass
class Req:
    rid: str
    prompt: list
    out_n: int
    slot: int = -1
    phase: str = QUEUED
    done: int = 0                       # prompt tokens already in the KV cache
    gen: int = 0                        # tokens committed so far
    last: int = -1                      # last committed token (input of the next decode)


class Engine:
    def __init__(self, context, cfg: EngineConfig, cost: CostModel = None):
        self.cfg = cfg
        self.model = FusedModel(context.target, cfg.per_row_decode, cfg.causal_first_chunk, cfg.native_gqa)
        m = self.model
        l_max = getattr(context, "l_max", 832)          # 768 prompt + 64 output
        self.max_active = int(context.max_active)
        self.cache = SlotCache(len(m.layers), self.max_active, m.nkv, l_max, m.hd, m.dtype, m.device)
        self.cost = cost or CostModel.load()
        self.planner = Planner(cfg, self.cost)
        self.queue, self.active = [], []
        self.trace = []
        self.n_steps = 0

    # ------------------------------------------------------------------
    def step(self, arrivals, emit):
        t0 = time.perf_counter()
        for a in arrivals:
            r = Req(str(a["request_id"]), list(a["prompt_ids"]), int(a["output_tokens"]))
            if len(r.prompt) + r.out_n > self.cache.l_max:
                raise ValueError("request %s needs %d positions > slot capacity %d" % (r.rid, len(r.prompt) + r.out_n, self.cache.l_max))
            self.queue.append(r)
        while self.queue and self.cache.has_free():                      # admit (<= max_active)
            r = self.queue.pop(0)
            r.slot, r.phase = self.cache.alloc(), PREFILL
            self.active.append(r)
        if not self.active:
            return

        decodes = [r for r in self.active if r.phase == DECODE]
        prefills = [r for r in self.active if r.phase == PREFILL]
        ctx = max([self.cache.length[r.slot] for r in decodes] + [0])
        decodes, chunks, ptoks, why = self.planner.plan(decodes, prefills, ctx)

        finished = []
        def run(dlist, clist):
            dec = [(r.slot, r.last, self.cache.length[r.slot]) for r in dlist]
            chk = [(r.slot, r.prompt[r.done:r.done + take], r.done, r.done + take == len(r.prompt))
                   for r, take in clist]
            dn, cn = self.model.forward(self.cache, dec, chk)     # includes the host sync
            for r, tok in zip(dlist, dn):
                self.cache.length[r.slot] += 1
                self._commit(r, tok, emit, finished)
            for (r, take), tok in zip(clist, cn):
                r.done += take
                self.cache.length[r.slot] = r.done
                if tok is not None:                                # final chunk -> first generated token
                    r.phase = DECODE
                    self._commit(r, tok, emit, finished)

        if self.cfg.fuse or not decodes or not chunks:
            run(decodes, chunks)
        else:                                                      # R1: decode forward, then prefill forward
            run(decodes, [])
            run([], chunks)

        for r in finished:
            r.phase = DONE
            self.active.remove(r)
            self.cache.release(r.slot)

        dt = (time.perf_counter() - t0) * 1000
        self.n_steps += 1
        if decodes and chunks and self.cfg.fuse:
            self.cost.observe(len(decodes), ptoks, ctx, dt)
        if self.cfg.trace:
            self.trace.append(dict(step=self.n_steps, ms=round(dt, 3), n_decode=len(decodes), prefill_tokens=ptoks,
                                   pred_ms=round(self.cost.predict(len(decodes), ptoks, ctx), 3), why=why,
                                   queue=len(self.queue), active=len(self.active)))

    def _commit(self, r, tok, emit, finished):
        emit(r.rid, int(tok))
        r.gen += 1
        r.last = int(tok)
        if r.gen >= r.out_n:
            finished.append(r)


def make_engine(context, variant, **overrides):
    from dataclasses import replace
    from .scheduler import LADDER, VARIANTS
    name = VARIANTS.get(variant, variant)
    cfg = replace(LADDER[name], **overrides)
    return Engine(context, cfg)
