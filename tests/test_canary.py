"""Checks the kit's adapter-canary.json rules: argmax over the logit rows (ties -> lowest id), and that EOS (id 0)
is an ordinary token (the full budget is still emitted). The canary is synthetic logits, not a Qwen run."""
import json, sys, torch
path = sys.argv[1] if len(sys.argv) > 1 else "adapter-canary.json"
c = json.load(open(path))
for dt in (torch.float32, torch.float16):
    got = [int(torch.argmax(torch.tensor(r, dtype=dt))) for r in c["next_token_logits"]]
    assert got == c["expected_token_ids"], (dt, got, c["expected_token_ids"])
assert len(c["expected_token_ids"]) == c["request"]["output_tokens"]      # EOS (id 0) at position 3 does not shorten output
print("canary argmax/tie/EOS rules OK:", c["expected_token_ids"])
