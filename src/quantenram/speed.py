"""From miss rate to tokens per second.

If an expert is not in RAM it has to come from the SSD, and nothing makes a token faster than
the time its reads take. ``ceiling`` is therefore an upper limit, not a promise: computing,
attention, the operating system and small reads all come on top.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources

import numpy as np

GB = 1e9


@dataclass(frozen=True)
class Model:
    """The numbers that decide whether a model fits."""

    name: str
    moe_layers: int
    n_experts: int
    top_k: int
    expert_params: float
    other_params: float = 0.0  # everything that must stay in RAM: attention, shared experts, embeddings

    def expert_bytes(self, bits: float) -> float:
        return self.expert_params * bits / 8

    def reads_everything(self, bits: float) -> float:
        """GB per token when no expert is in RAM."""
        return self.moe_layers * self.top_k * self.expert_bytes(bits) / GB

    def slots(self, ram_for_experts_gb: float, bits: float) -> float:
        """Experts per layer that fit into the given RAM."""
        return min(self.n_experts, ram_for_experts_gb * GB / self.expert_bytes(bits) / self.moe_layers)


def reach(slots: float, n_experts: int, top_k: int) -> float:
    """How far the RAM reaches, on a logarithmic scale.

    0: only the experts that one token uses fit. 1: all experts fit. Every doubling of the RAM moves
    you by the same step. On this scale models of very different size follow nearly the same curve.
    """
    return float(np.log(slots / top_k) / np.log(n_experts / top_k))


def slots_at(reach: float, n_experts: int, top_k: int) -> float:
    return top_k * (n_experts / top_k) ** reach


def rule_of_thumb() -> dict:
    """Miss rates against reach, averaged over all traced models (made by tools/make_curve.py)."""
    return json.loads(resources.files("quantenram").joinpath("curve.json").read_text())


def miss_rate(slots: float, n_experts: int, top_k: int, rule: str = "lru", curve: dict | None = None) -> float:
    """Estimated share of needed experts that are not in RAM."""
    c = curve or rule_of_thumb()
    if slots >= n_experts:
        return 0.0
    if slots <= top_k:  # between "nothing fits" and the first measured point
        return float(1 - (1 - c[rule]["mean"][0]) * max(0.0, slots) / top_k)
    return float(np.interp(reach(slots, n_experts, top_k), c["reach"], c[rule]["mean"]))


def ceiling(model: Model, ram_for_experts_gb: float, ssd_gb_per_s: float, bits: float = 4.5, rule: str = "lru",
            curve: dict | None = None) -> dict:
    slots = model.slots(ram_for_experts_gb, bits)
    miss = miss_rate(slots, model.n_experts, model.top_k, rule, curve)
    gb = miss * model.reads_everything(bits)
    return dict(slots=slots, miss=miss, gb_per_token=gb, tokens_per_s=float("inf") if gb == 0 else ssd_gb_per_s / gb)
