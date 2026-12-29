"""Level-1 exactness test (no GPU): tiny random Qwen2 in FP32. Every engine variant must reproduce the
plain full-sequence greedy oracle token for token on random traces from the hidden-trace envelope."""
import sys, types, torch
sys.path.insert(0, ".")
from transformers import Qwen2Config, Qwen2ForCausalLM
from bench import traces, driver
from engine.baseline import BaselineEngine
from engine.engine import make_engine

VOCAB = 512
SMALL = dict(fixed_budget=8, b_min=4, granularity=4, max_unprotected=48)


def tiny_context(seed=0, layers=3):
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=layers,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      rope_theta=1000000.0, tie_word_embeddings=True)
    m = Qwen2ForCausalLM(cfg).eval().float()
    return types.SimpleNamespace(target=m, device="cpu", eos_id=0, max_active=8, l_max=48 + 12)


@torch.no_grad()
def oracle(ctx, reqs):
    out = {}
    for r in reqs:
        ids = list(r["prompt_ids"])
        for _ in range(r["output_tokens"]):
            lg = ctx.target(torch.tensor([ids]), use_cache=False).logits[0, -1]
            ids.append(int(torch.argmax(lg)))
        out[r["request_id"]] = ids[len(r["prompt_ids"]):]
    return out


def factories(ctx):
    return {"R0-baseline": lambda: BaselineEngine(ctx, chunk=16),
            "R1": lambda: make_engine(ctx, "R1", **SMALL),
            "R2": lambda: make_engine(ctx, "R2", **SMALL),
            "R3": lambda: make_engine(ctx, "R3", **SMALL),
            "R3-sjf": lambda: make_engine(ctx, "R3", order="sjf", **SMALL),
            "R3-faithful": lambda: make_engine(ctx, "R3", per_row_decode=True, causal_first_chunk=True, native_gqa=True, **SMALL),
            "R2-perrow": lambda: make_engine(ctx, "R2", per_row_decode=True, **SMALL),
            "optimized": lambda: make_engine(ctx, "optimized", **SMALL),
            "ablation": lambda: make_engine(ctx, "ablation", **SMALL),
            "R2-causal": lambda: make_engine(ctx, "R2", causal_first_chunk=True, **SMALL)}


def run(n_seeds=12):
    ctx = tiny_context()
    bad = 0
    for seed in range(n_seeds):
        for kind in ("burst", "pressure"):
            reqs = traces.synthetic(VOCAB, seed, kind, max_prompt=48, max_out=10, max_offset=40, max_req=14)
            ref = oracle(ctx, reqs)
            for name, f in factories(ctx).items():
                rec, steady = driver.replay(f(), [dict(r) for r in reqs], pressure=(kind == "pressure"), deadline_s=30)
                ok = rec["token_ids"] == ref
                bad += (not ok)
                if not ok:
                    print("MISMATCH", name, kind, seed)
    # edge cases: 1-token prompt/1-token output, >8 simultaneous, identical prompts
    edge = [dict(request_id=f"e{i}", arrival_ms=0, prompt_ids=[7] if i % 2 else [3] * (1 + i * 3), output_tokens=1 + (i % 3)) for i in range(12)]
    ref = oracle(ctx, edge)
    for name, f in factories(ctx).items():
        rec, _ = driver.replay(f(), [dict(r) for r in edge])
        if rec["token_ids"] != ref:
            bad += 1; print("EDGE MISMATCH", name)
    print("variants checked:", list(factories(ctx)), "| mismatches:", bad)
    return bad


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
