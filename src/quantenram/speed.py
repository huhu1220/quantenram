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


def rule_of_thumb() -> dict:
    """Miss rates against RAM, averaged over all traced models (see results/curve.json)."""
    return json.loads(resources.files("quantenram").joinpath("curve.json").read_text())


def miss_rate(relative_slots: float, rule: str = "lru", curve: dict | None = None) -> float:
    """``relative_slots``: experts per layer in RAM divided by the experts one token uses."""
    c = curve or rule_of_thumb()
    if relative_slots <= 0:
        return 1.0
    x, y = np.log(np.array(c["relative_slots"])), np.array(c[rule]["mean"])
    if relative_slots < c["relative_slots"][0]:  # between "nothing fits" and the first measured point
        return float(1 - (1 - y[0]) * relative_slots / c["relative_slots"][0])
    return float(np.interp(np.log(relative_slots), x, y))


def ceiling(model: Model, ram_for_experts_gb: float, ssd_gb_per_s: float, bits: float = 4.5, rule: str = "lru",
            curve: dict | None = None) -> dict:
    slots = model.slots(ram_for_experts_gb, bits)
    miss = 0.0 if slots >= model.n_experts else miss_rate(slots / model.top_k, rule, curve)
    gb = miss * model.reads_everything(bits)
    return dict(slots=slots, miss=miss, gb_per_token=gb, tokens_per_s=float("inf") if gb == 0 else ssd_gb_per_s / gb)
