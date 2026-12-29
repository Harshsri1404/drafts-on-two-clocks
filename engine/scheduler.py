"""Cost model + planner (token-budget, stall-free scheduling)."""
import json, os
from dataclasses import dataclass, field, asdict
import numpy as np

COST_FILE = os.path.join(os.path.dirname(__file__), "cost_model.json")


@dataclass
class CostModel:
    """step_ms ~ scale * (t0 + a*n_decode + (b + c*ctx/1000) * prefill_tokens).
    Coefficients are fitted offline on the T4 (bench/profile_cost.py). `scale` is an online
    EMA of actual/predicted. With a ratio-based target it cancels out of the chunk size."""
    t0: float = 12.0      # fallback used only if cost_model.json is absent
    a: float = 0.4
    b: float = 0.12
    c: float = 0.02
    scale: float = 1.0
    ema: float = 0.15
    fitted: bool = False

    @classmethod
    def load(cls, path=COST_FILE):
        if os.path.exists(path):
            d = json.load(open(path))
            return cls(**{k: d[k] for k in ("t0", "a", "b", "c")}, fitted=True)
        return cls()

    def save(self, path=COST_FILE):
        json.dump({k: getattr(self, k) for k in ("t0", "a", "b", "c")}, open(path, "w"), indent=1)

    def raw(self, n_dec, ptoks, ctx):
        return self.t0 + self.a * n_dec + (self.b + self.c * ctx / 1000.0) * ptoks

    def predict(self, n_dec, ptoks, ctx):
        return self.scale * self.raw(n_dec, ptoks, ctx)

    def observe(self, n_dec, ptoks, ctx, actual_ms):
        r = actual_ms / max(self.raw(n_dec, ptoks, ctx), 1e-6)
        r = min(max(r, 0.4), 4.0)
        self.scale = (1 - self.ema) * self.scale + self.ema * r

    def max_prefill_tokens(self, n_dec, ctx, target_ms):
        slope = self.scale * (self.b + self.c * ctx / 1000.0)
        base = self.scale * (self.t0 + self.a * n_dec)
        return int((target_ms - base) / slope) if slope > 0 else 10 ** 9

    def fit(self, samples):
        """samples: list of (n_dec, ptoks, ctx, ms). Least squares on [1, n_dec, ptoks, ptoks*ctx/1000]."""
        X = np.array([[1, n, p, p * c / 1000.0] for n, p, c, _ in samples], dtype=float)
        y = np.array([m for *_, m in samples], dtype=float)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        # all coefficients >= 0 (and b > 0) so the budget solve can never become unbounded
        self.t0, self.a, self.b, self.c = [float(max(v, 1e-4 if i == 2 else 0.0)) for i, v in enumerate(coef)]
        self.fitted = True
        return float(np.sqrt(np.mean((X @ coef - y) ** 2)))


@dataclass
class EngineConfig:
    name: str = "optimized"
    fuse: bool = True               # one forward for decodes + prefill chunk (stall-free mixing)
    budget_mode: str = "adaptive"   # "fixed" | "adaptive"
    fixed_budget: int = 128         # prefill tokens/step in fixed mode
    target_ratio: float = 2.0       # adaptive: step latency target = ratio * decode-only prediction
    t_target_ms: float = None       # adaptive: absolute override
    b_min: int = 16                 # always make some prefill progress
    granularity: int = 16           # round budget down to a multiple of this
    max_unprotected: int = 768      # nobody decoding -> nobody to protect -> run whole prompts
    order: str = "fifo"             # "fifo" | "sjf" (shortest remaining prompt first)
    trace: bool = True
    # numerics-fidelity switches forwarded to FusedModel
    per_row_decode: bool = False
    causal_first_chunk: bool = False
    native_gqa: bool = False


# The ablation ladder (R0 = spec baseline lives in engine/baseline.py)
LADDER = {
    "R1": EngineConfig(name="R1", fuse=False, budget_mode="fixed"),   # batched decode only
    "R2": EngineConfig(name="R2", fuse=True, budget_mode="fixed"),    # + fused chunked prefill
    "R3": EngineConfig(name="R3", fuse=True, budget_mode="adaptive"), # + cost-model adaptive budget
    # single-mechanism ablation of R3: identical in every respect except decode and prefill run as SEPARATE forwards
    "R3-nofuse": EngineConfig(name="R3-nofuse", fuse=False, budget_mode="adaptive"),
}
VARIANTS = {"optimized": "R3", "ablation": "R3-nofuse"}


class Planner:
    def __init__(self, cfg: EngineConfig, cost: CostModel):
        self.cfg, self.cost = cfg, cost

    def budget(self, n_dec, ctx):
        c = self.cfg
        if c.budget_mode == "fixed":
            return c.fixed_budget, "fixed"
        if n_dec == 0:
            return c.max_unprotected, "unprotected"
        if c.t_target_ms is not None:
            target = c.t_target_ms
        else:
            target = c.target_ratio * self.cost.predict(n_dec, 0, ctx)
        b = self.cost.max_prefill_tokens(n_dec, ctx, target)
        b = (b // c.granularity) * c.granularity
        return min(max(b, c.b_min), c.max_unprotected), "protect(T=%.1f)" % target

    def plan(self, decodes, prefills, ctx):
        """decodes/prefills: request objects. Returns (decodes, [(req, take)], budget, reason)."""
        if not prefills:
            return decodes, [], 0, "no-prefill"
        budget, why = self.budget(len(decodes), ctx)
        order = prefills if self.cfg.order == "fifo" else sorted(prefills, key=lambda r: len(r.prompt) - r.done)
        chunks = []
        for r in order:
            take = min(len(r.prompt) - r.done, budget)
            if take <= 0:
                break
            chunks.append((r, take)); budget -= take
            if budget <= 0:
                break
        return decodes, chunks, sum(t for _, t in chunks), why
