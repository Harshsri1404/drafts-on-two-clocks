"""R0: the spec baseline. FIFO up to 8 active; each step decodes one token per decoding request
(one forward EACH, admission order), then processes one 128-token prefill chunk for the oldest
prefilling request. HF DynamicCache per request."""
import torch
from transformers import DynamicCache


class _R:
    def __init__(self, a):
        self.rid, self.prompt, self.out_n = str(a["request_id"]), list(a["prompt_ids"]), int(a["output_tokens"])
        self.cache = DynamicCache(); self.done = 0; self.gen = 0; self.last = -1; self.phase = "prefill"


class BaselineEngine:
    def __init__(self, context, chunk=128):
        self.t, self.dev, self.cap, self.chunk = context.target, context.device, int(context.max_active), chunk
        self.queue, self.active = [], []

    @torch.no_grad()
    def _fwd(self, r, toks):
        ids = torch.tensor([toks], dtype=torch.long, device=self.dev)
        out = self.t(input_ids=ids, past_key_values=r.cache, use_cache=True, logits_to_keep=1)
        return int(torch.argmax(out.logits[0, -1]).item())

    def step(self, arrivals, emit):
        self.queue.extend(_R(a) for a in arrivals)
        while self.queue and len(self.active) < self.cap:
            self.active.append(self.queue.pop(0))
        decoding = [r for r in self.active if r.phase == "decode"]
        finished = []
        for r in decoding:
            tok = self._fwd(r, [r.last])
            self._commit(r, tok, emit, finished)
        pre = next((r for r in self.active if r.phase == "prefill"), None)
        if pre is not None:
            take = min(self.chunk, len(pre.prompt) - pre.done)
            tok = self._fwd(pre, pre.prompt[pre.done:pre.done + take])
            pre.done += take
            if pre.done == len(pre.prompt):
                pre.phase = "decode"
                self._commit(pre, tok, emit, finished)
        for r in finished:
            self.active.remove(r)

    def _commit(self, r, tok, emit, finished):
        emit(r.rid, tok); r.gen += 1; r.last = tok
        if r.gen >= r.out_n:
            finished.append(r)
