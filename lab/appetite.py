"""Mosquitoes: after a blood meal the animal does not search better, it wants something else.

Four ways to let the model want less when reading is expensive, compared with plain foraging:

    Skip       a missing expert that is hardly better than the first rejected one is left out, not replaced
    Mood +1    satiety: right after many reads the price goes up, in quiet times it goes down
    Mood -1    curiosity: the other way round, new experts are welcome when the topic changes
    Carpool    a small model writes ahead, the tokens of one block share the price of fetching an expert

    python lab/appetite.py <local folder or Hugging Face id> [slots]

``block_reads`` answers from a trace alone what writing ahead does to the reads if the routing stays as it is.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantenram.cache import pick_experts  # noqa: E402
from quantenram.forage import Forager  # noqa: E402


class _Shelf:
    """The experts of one layer in RAM, least recently used ones leave first."""

    def __init__(self, n: int, slots: int):
        self.used, self.inside, self.slots = np.full(n, -1), np.zeros(n, bool), slots

    def take(self, t: int, experts: np.ndarray) -> int:
        reads = int((~self.inside[experts]).sum())
        self.used[experts], self.inside[experts] = t, True
        extra = int(self.inside.sum()) - self.slots
        if extra > 0:
            here = np.flatnonzero(self.inside)
            self.inside[here[np.argpartition(self.used[here], extra - 1)[:extra]]] = False
        return reads


    def take_block(self, t: int, rows: np.ndarray) -> int:
        """Several tokens at once: every missing expert is read once for all of them."""
        experts = np.unique(rows)
        reads = int((~self.inside[experts]).sum())
        for i, row in enumerate(rows):  # order of use, for the least recently used rule
            self.used[row] = t + i
        self.inside[experts] = True
        extra = int(self.inside.sum()) - self.slots
        if extra > 0:
            here = np.flatnonzero(self.inside)
            self.inside[here[np.argpartition(self.used[here], extra - 1)[:extra]]] = False
        return reads


def _same(chosen: np.ndarray, plain: np.ndarray) -> float:
    return float((chosen[:, :, None] == plain[:, None, :]).any(2).mean())


def _lead(points: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    rejected = np.partition(points, points.shape[1] - k - 1, 1)[:, points.shape[1] - k - 1]
    return points.max(1) - rejected, rejected


class Skip(Forager):
    def choose(self, layer, points, top_k, groups=1, top_groups=1):
        lead, rejected = _lead(points, top_k)
        plain, shelf, reads, empty = pick_experts(points, top_k, groups, top_groups), _Shelf(points.shape[1], self.slots), 0, 0
        chosen = plain.copy()
        for t, row in enumerate(plain):
            p = points[t, row]
            leave = ~shelf.inside[row] & (p - self.price * lead[t] < rejected[t]) & (p < p.max())
            chosen[t, leave] = -1
            empty += int(leave.sum())
            reads += shelf.take(t, row[~leave])
        self.misses[layer], self.same[layer] = reads / plain.size, 1 - empty / plain.size
        return chosen


class Mood(Forager):
    """Price times (reads of the last tokens / usual reads) ** mood."""

    def __init__(self, price, slots, mood, memory=0.8):
        super().__init__(price, slots)
        self.mood, self.memory = mood, memory

    def choose(self, layer, points, top_k, groups=1, top_groups=1):
        lead, _ = _lead(points, top_k)
        shelf, reads, now, total = _Shelf(points.shape[1], self.slots), 0, 0.3, 0.3
        chosen, self.per_token = np.empty((len(points), top_k), np.int64), getattr(self, "per_token", {})
        steps = np.empty(len(points))
        for t in range(len(points)):
            price = self.price * np.clip((now + 0.02) / (total + 0.02), 0.25, 4) ** self.mood
            chosen[t] = pick_experts((points[t] - price * lead[t] * ~shelf.inside)[None], top_k, groups, top_groups)[0]
            r = shelf.take(t, chosen[t])
            reads, steps[t] = reads + r, r
            now = self.memory * now + (1 - self.memory) * r / top_k
            total += (r / top_k - total) / (t + 2)
        self.misses[layer], self.per_token[layer] = reads / chosen.size, steps
        self.same[layer] = _same(chosen, pick_experts(points, top_k, groups, top_groups))
        return chosen


class Carpool(Forager):
    """Foraging for a block of tokens at once: all who want the same expert share the price of the walk."""

    def __init__(self, price, slots, block):
        super().__init__(price, slots)
        self.block = block

    def choose(self, layer, points, top_k, groups=1, top_groups=1):
        lead, _ = _lead(points, top_k)
        plain = pick_experts(points, top_k, groups, top_groups)
        chosen, n, reads = plain.copy(), points.shape[1], 0
        shelf = _Shelf(n, self.slots)
        for a in range(0, len(points), self.block):
            b = slice(a, a + self.block)
            for _ in range(3):  # whoever drops out makes it dearer for the others, settles quickly
                sharing = np.maximum(np.bincount(chosen[b].ravel(), minlength=n), 1)
                walk = self.price * lead[b][:, None] * ~shelf.inside / sharing
                chosen[b] = pick_experts(points[b] - walk, top_k, groups, top_groups)
            reads += shelf.take_block(a, chosen[b])
        self.misses[layer], self.same[layer] = reads / chosen.size, _same(chosen, plain)
        return chosen


def block_reads(experts: np.ndarray, n: int, slots: int, block: int) -> float:
    """Reads per needed expert if ``block`` tokens are always processed together (tokens, k)."""
    shelf = _Shelf(n, slots)
    return sum(shelf.take_block(a, experts[a : a + block]) for a in range(0, len(experts), block)) / experts.size


if __name__ == "__main__":
    from quantenram.cli import compare
    from quantenram.engine import load
    from quantenram.trace import articles, tokenize

    engine = load(sys.argv[1])
    k = engine.spec.top_k
    slots = int(sys.argv[2]) if len(sys.argv) > 2 else 5 * k
    kinds = [Forager(0, slots), Forager(0.2, slots), Forager(0.4, slots), Skip(0.2, slots), Mood(0.2, slots, 1),
             Mood(0.2, slots, -1), Carpool(0.4, slots, 4), Carpool(0.4, slots, 8)]
    rows = compare(sys.argv[1], engine.spec.experts, k, engine.run(tokenize(engine.w, articles(), 12, 768), kinds))
    for kind, r in zip(kinds, rows):
        r.update(kind=type(kind).__name__, mood=getattr(kind, "mood", None), block=getattr(kind, "block", 1))
        print(f"{r['kind']:<8} price {kind.price:<4} mood {r['mood'] or '':<3} block {r['block']}  reads {100 * r['miss']:.1f}%"
              f"  right {r['accuracy_change']:+.2f} ± {r['accuracy_error']:.2f}  surprise {r['nll_change']:+.3f}")
    print(json.dumps(rows))
