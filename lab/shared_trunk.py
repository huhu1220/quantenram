"""Leaf veins and tree rings: do the experts of one layer share a common trunk?

If they did, one could store the trunk once and only small twigs per expert. We compare the
energy of the average expert, and of the best shared directions, with shuffled copies.

    python lab/shared_trunk.py <local folder or Hugging Face id> [layer]
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantenram.engine import load  # noqa: E402


def shared(stack: torch.Tensor, rank: int = 16) -> tuple[float, float]:
    """Share of the energy in the mean, and in the ``rank`` best common directions."""
    x = stack.flatten(1)
    total = x.square().sum()
    mean = float(len(x) * x.mean(0).square().sum() / total)
    eig = torch.linalg.eigvalsh(x @ x.T)
    return mean, float(eig[-rank:].sum() / total)


if __name__ == "__main__":
    engine = load(sys.argv[1])
    layer = int(sys.argv[2]) if len(sys.argv) > 2 else engine.spec.moe_layers[len(engine.spec.moe_layers) // 2]
    experts = [engine._expert_weights(layer, e) for e in range(engine.spec.experts)]
    g, out = torch.Generator().manual_seed(0), {}
    for i, name in enumerate(("gate", "up", "down")):
        stack = torch.stack([e[i] for e in experts])
        real = shared(stack)
        mixed = torch.stack([w.flatten()[torch.randperm(w.numel(), generator=g)].view_as(w) for w in stack])
        chance = shared(mixed)
        out[name] = dict(mean=real[0], mean_by_chance=chance[0], best16=real[1], best16_by_chance=chance[1])
        print(f"{name:<5} average expert holds {100 * real[0]:.2f}% of the energy (chance {100 * chance[0]:.2f}%), "
              f"16 best shared directions {100 * real[1]:.1f}% (chance {100 * chance[1]:.1f}%)")
    print(json.dumps(out))
