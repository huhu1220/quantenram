"""How many experts have to be read from the SSD, for a given amount of RAM?

A trace says which experts every token needed. Replaying it against a cache gives the share of
experts that were *not* in RAM and had to be read. All functions work on one layer at a time:
``need`` is a boolean array (tokens, experts) and ``slots`` is how many experts of this layer fit
into RAM. The result is a miss rate between 0 (everything was there) and 1.

``perfect`` is Belady's rule with permission to use a loaded expert once without keeping it.
It knows the future, so no cache and no predictor that leaves the routing alone can do better.
"""
from __future__ import annotations

import numpy as np

NEVER = np.iinfo(np.int32).max


def one_hot(experts: np.ndarray, n_experts: int) -> np.ndarray:
    """(tokens, top_k) expert numbers -> (tokens, n_experts) booleans."""
    need = np.zeros((len(experts), n_experts), bool)
    np.put_along_axis(need, experts.astype(np.int64), True, 1)
    return need


def pick_experts(points: np.ndarray, top_k: int, groups: int = 1, top_groups: int = 1) -> np.ndarray:
    """The model's own rule: the ``top_k`` best experts, optionally only from the best groups."""
    if groups > 1:
        g = points.reshape(len(points), groups, -1)
        best2 = np.partition(g, g.shape[2] - 2, axis=2)[:, :, -2:].sum(2)
        keep = np.argpartition(-best2, top_groups - 1, axis=1)[:, :top_groups]
        mask = np.zeros(best2.shape, bool)
        np.put_along_axis(mask, keep, True, 1)
        points = np.where(np.repeat(mask, g.shape[2], 1), points, -np.inf)
    return np.argpartition(-points, top_k - 1, axis=1)[:, :top_k]


def replay(need: np.ndarray, keep_score: np.ndarray, slots: int, warm: np.ndarray | None = None) -> float:
    """Miss rate when, after every token, the ``slots`` experts with the highest score stay in RAM.

    Only experts that are in RAM or were just loaded can stay. ``keep_score`` has the shape of ``need``.
    """
    tokens, n = need.shape
    inside = np.zeros(n, bool) if warm is None else warm.copy()
    misses = 0
    for t in range(tokens):
        misses += int((need[t] & ~inside).sum())
        candidates = np.flatnonzero(inside | need[t])
        if len(candidates) > slots:
            best = np.argpartition(-keep_score[t][candidates], slots - 1)[:slots]
            candidates = candidates[best]
        inside[:] = False
        inside[candidates] = True
    return misses / max(1, int(need.sum()))


# ----------------------------------------------------------------- what to keep: scores
def last_use(need: np.ndarray) -> np.ndarray:
    """Least recently used (LRU): the rule most software uses."""
    t = np.arange(len(need), dtype=np.int32)[:, None]
    return np.maximum.accumulate(np.where(need, t, -1), 0)


def habit(need: np.ndarray, memory: float = 0.95) -> np.ndarray:
    """Use count with forgetting: like a path that grows with every step and fades without."""
    out, s = np.empty(need.shape, np.float32), np.zeros(need.shape[1], np.float32)
    for t, row in enumerate(need):
        s = memory * s + row
        out[t] = s
    return out


def next_use(need: np.ndarray) -> np.ndarray:
    """Token index of the next use of every expert after each token (NEVER if there is none)."""
    out, s = np.empty(need.shape, np.int32), np.full(need.shape[1], NEVER, np.int32)
    for t in range(len(need) - 1, -1, -1):
        out[t] = s
        s = np.where(need[t], t, s)
    return out


def lru(need: np.ndarray, slots: int) -> float:
    return replay(need, last_use(need), slots)


def by_habit(need: np.ndarray, slots: int, memory: float = 0.95) -> float:
    return replay(need, habit(need, memory), slots)


def perfect(need: np.ndarray, slots: int) -> float:
    return replay(need, -next_use(need).astype(np.int64), slots)


RULES = {"lru": lru, "habit": by_habit, "perfect": perfect}


def popular(need: np.ndarray, slots: int) -> float:
    """Keep the most used experts of this very text in RAM for good (loading them once is not counted)."""
    uses = np.sort(need.sum(0))[::-1]
    return float(1 - uses[:slots].sum() / max(1, uses.sum()))


def curve(experts: np.ndarray, n_experts: int, slots: list[int], rules=("lru", "habit", "perfect")) -> dict[str, list[float]]:
    """Mean miss rate over all layers. ``experts``: (layers, documents, tokens, top_k); documents follow each other."""
    layers = experts.shape[0]
    needs = [one_hot(experts[i].reshape(-1, experts.shape[-1]), n_experts) for i in range(layers)]
    known = dict(RULES, popular=popular)
    return {r: [float(np.mean([known[r](n, c) for n in needs])) for c in slots] for r in rules}


# ----------------------------------------------------------------- learned from a log
class Predictor:
    """Learns from a log of earlier texts how soon an expert will be needed again.

    A handful of weights shared by all experts, so it cannot memorise the log: how recently and
    how often was the expert used, what usually follows the experts that are active right now,
    and how popular is it in general.
    """

    memories = (0.5, 0.8, 0.9, 0.95, 0.98, 0.995)

    def __init__(self, horizon: float = 0.9):
        self.horizon = horizon

    def _future(self, need):
        out, s = np.empty(need.shape, np.float32), np.zeros(need.shape[1], np.float32)
        for t in range(len(need) - 1, -1, -1):
            out[t] = s
            s = self.horizon * s + need[t]
        return out

    def _follow(self, need):
        x = need.astype(np.float32)
        y = self._future(need)
        return (x.T @ y + 20 * y.mean(0)) / (x.sum(0)[:, None] + 20)

    def _features(self, need, follow, popular):
        x = need.astype(np.float32)
        hint = x @ follow / max(1.0, float(x.sum(1).mean()))
        parts = [x] + [habit(need, m) * (1 - m) for m in self.memories]
        parts += [hint, habit(hint, 0.8) * 0.2, np.broadcast_to(popular, x.shape)]
        return np.stack(parts, -1)

    def fit(self, log: np.ndarray) -> "Predictor":
        half = len(log) // 2
        self.popular = log.mean(0).astype(np.float32)
        x = self._features(log[half:], self._follow(log[:half]), self.popular)
        a, y = x.reshape(-1, x.shape[-1]).astype(np.float64), self._future(log[half:]).reshape(-1)
        self.coef = np.linalg.solve(a.T @ a + 1e-3 * np.eye(a.shape[1]), a.T @ y)
        self.follow = self._follow(log)
        return self

    def score(self, need: np.ndarray) -> np.ndarray:
        return self._features(need, self.follow, self.popular) @ self.coef

    def miss_rate(self, need: np.ndarray, slots: int) -> float:
        return replay(need, self.score(need), slots)
