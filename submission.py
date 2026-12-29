"""Judge adapter: make_engine(context, variant) -> object with step(arrivals, emit) -> None."""
from engine.engine import make_engine as _make
from engine.baseline import BaselineEngine


def make_engine(context, variant):
    if variant == "baseline":          # used by our practice runner only
        return BaselineEngine(context)
    if variant not in ("optimized", "ablation"):
        raise ValueError("variant must be 'optimized' or 'ablation'")
    return _make(context, variant)
