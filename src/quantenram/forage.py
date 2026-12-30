"""Foraging: let the model eat what is already on the counter.

Optimal foraging theory (Emlen 1966, MacArthur & Pianka 1966) says an animal should not walk far
for food that is only slightly better than what lies in front of it. Here the food is an expert,
the walk is reading it from the SSD, and the price of the walk is one number:

    choose the top k experts by  (router score) - price * (not in RAM)

With ``price=0`` the model routes exactly as it was trained to. With a small price, an expert
that is *almost* as good and already in RAM wins against one that would have to be read.
Strong favourites are still fetched, because their lead is larger than the price.
"""
from __future__ import annotations

import numpy as np

from .cache import pick_experts


class Forager:
    """Routing policy for :class:`quantenram.engine.Engine`.

    price  what one read costs, in units of the lead that the best expert has over the first one that is
           not chosen. One number, or one number per layer: {layer: price}
    slots  how many experts per layer fit into RAM (least recently used ones leave first)
    bits   optional: round the experts to this many bits
    use    optional: use only this many experts per token instead of the model's top k
    """

    def __init__(self, price: float | dict[int, float], slots: int, bits: float | None = None, use: int | None = None):
        self.price = {int(k): float(v) for k, v in price.items()} if isinstance(price, dict) else float(price)
        self.slots, self.bits, self.use = int(slots), bits, use
        self.misses: dict[int, float] = {}
        self.same: dict[int, float] = {}

    def __repr__(self) -> str:
        return f"Forager(price={self.price}, slots={self.slots})"

    def choose(self, layer: int, points: np.ndarray, top_k: int, groups: int = 1, top_groups: int = 1) -> np.ndarray:
        top_k = self.use or top_k
        tokens, n = points.shape
        lead = points.max(1) - np.partition(points, n - top_k - 1, 1)[:, n - top_k - 1]  # best minus first rejected
        walk = (self.price.get(layer, 0.0) if isinstance(self.price, dict) else self.price) * lead
        chosen = np.empty((tokens, top_k), np.int64)
        used = np.full(n, -1)
        inside = np.zeros(n, bool)
        misses = 0
        for t in range(tokens):
            chosen[t] = pick_experts((points[t] - walk[t] * ~inside)[None], top_k, groups, top_groups)[0]
            misses += int((~inside[chosen[t]]).sum())
            used[chosen[t]] = t
            inside[chosen[t]] = True
            extra = int(inside.sum()) - self.slots
            if extra > 0:
                here = np.flatnonzero(inside)
                inside[here[np.argpartition(used[here], extra - 1)[:extra]]] = False
        self.misses[layer] = misses / chosen.size
        plain = pick_experts(points, top_k, groups, top_groups)
        hit = (chosen[:, :, None] == plain[:, None, :]).any(2)
        self.same[layer] = float(hit.mean())
        return chosen

    @property
    def miss_rate(self) -> float:
        return float(np.mean(list(self.misses.values())))

    @property
    def same_choice(self) -> float:
        """Share of experts that the unchanged router would have picked as well."""
        return float(np.mean(list(self.same.values())))
