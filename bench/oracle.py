"""Local stand-in for the judge's oracle: each request ALONE, prefill in 128-token chunks, greedy argmax
(lowest id wins ties), HF forward with a DynamicCache. `full_logits` toggles whether the last row is taken from
full [chunk, vocab] logits or from logits_to_keep=1 -- the PS does not say which the oracle uses, so we test both."""
import torch
from transformers import DynamicCache


@torch.no_grad()
def oracle_tokens(ctx, reqs, chunk=128, full_logits=False, want_margins=False):
    t, dev = ctx.target, ctx.device
    out, marg = {}, {}
    for r in reqs:
        cache = DynamicCache()
        ids, n = list(r["prompt_ids"]), int(r["output_tokens"])

        def fwd(x):
            kw = {} if full_logits else {"logits_to_keep": 1}
            o = t(input_ids=torch.tensor([x], dtype=torch.long, device=dev), past_key_values=cache, use_cache=True, **kw)
            return o.logits[0, -1]

        done, lg = 0, None
        while done < len(ids):
            take = min(chunk, len(ids) - done)
            lg = fwd(ids[done:done + take]); done += take
        toks, ms = [], []
        while True:
            top = torch.topk(lg.float(), 2)
            toks.append(int(torch.argmax(lg))); ms.append(float(top.values[0] - top.values[1]))
            if len(toks) == n:
                break
            lg = fwd([toks[-1]])
        out[r["request_id"]], marg[r["request_id"]] = toks, ms
    return (out, marg) if want_margins else out
