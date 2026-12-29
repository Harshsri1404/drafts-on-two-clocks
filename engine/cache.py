"""Slot-based KV cache.

Memory is NOT the constraint on this task (8 slots x 832 tokens ~ 190 MB for Qwen2.5-1.5B),
so we use fixed per-request slots instead of paged blocks: simpler, static shapes (CUDA-graph
friendly later), and prefix reuse becomes a slot-to-slot copy.
"""
import torch

_POOL = {}  # immutable-shape buffers may live in the worker process; contents are reset per engine


class SlotCache:
    def __init__(self, n_layers, n_slots, n_kv, l_max, head_dim, dtype, device):
        key = (n_layers, n_slots, n_kv, l_max, head_dim, str(dtype), str(device))
        if key not in _POOL:
            _POOL[key] = (
                [torch.zeros(n_slots, n_kv, l_max, head_dim, dtype=dtype, device=device) for _ in range(n_layers)],
                [torch.zeros(n_slots, n_kv, l_max, head_dim, dtype=dtype, device=device) for _ in range(n_layers)],
            )
        self.k, self.v = _POOL[key]
        for t in self.k + self.v:      # fresh engine => no prompt-derived state survives between replays
            t.zero_()
        self.n_slots, self.l_max = n_slots, l_max
        self.free = list(range(n_slots))[::-1]   # pop() hands out the lowest slot first
        self.length = [0] * n_slots

    def alloc(self):
        return self.free.pop()

    def release(self, slot):
        self.length[slot] = 0
        self.free.append(slot)
        self.free.sort(reverse=True)

    def has_free(self):
        return bool(self.free)
