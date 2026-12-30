"""The cache rules, checked by hand and against brute force."""
from itertools import combinations

import numpy as np
import pytest

from quantenram import cache


def needs(rows, n):
    a = np.zeros((len(rows), n), bool)
    for t, r in enumerate(rows):
        a[t, list(r)] = True
    return a


def fewest_reads(need, slots):
    """Tries every possible way to run the cache (only for tiny examples)."""
    n = need.shape[1]
    states = {frozenset(): 0}
    for row in need:
        want = set(np.flatnonzero(row))
        after = {}
        for inside, cost in states.items():
            total = cost + len(want - inside)
            pool = sorted(inside | want)
            for keep in combinations(pool, min(slots, len(pool))):
                key = frozenset(keep)
                after[key] = min(after.get(key, 10**9), total)
        states = after
    assert n <= 8
    return min(states.values())


def test_lru_by_hand():
    # two slots: 0 read, 1 read, 0 there, 2 read (1 leaves), 1 read (0 leaves), 2 there
    need = needs([[0], [1], [0], [2], [1], [2]], 3)
    assert cache.lru(need, 2) == pytest.approx(4 / 6)


def test_everything_fits():
    need = needs([[0, 1], [2, 3], [0, 3], [1, 2]], 4)
    for rule in cache.RULES.values():
        assert rule(need, 4) == pytest.approx(4 / 8), "every expert is read exactly once"


@pytest.mark.parametrize("seed", range(12))
def test_perfect_is_really_the_minimum(seed):
    rng = np.random.default_rng(seed)
    n, k, slots = 6, int(rng.integers(1, 3)), int(rng.integers(1, 5))
    need = needs([rng.choice(n, k, replace=False) for _ in range(9)], n)
    assert cache.perfect(need, slots) * need.sum() == pytest.approx(fewest_reads(need, slots))


def test_nothing_beats_perfect():
    rng = np.random.default_rng(1)
    popular = rng.dirichlet(np.ones(40) * 0.3)
    need = needs([rng.choice(40, 4, replace=False, p=popular) for _ in range(600)], 40)
    guess = cache.Predictor().fit(need[:300])
    for slots in (4, 8, 16, 30):
        best = cache.perfect(need[300:], slots)
        for rate in (cache.lru(need[300:], slots), cache.by_habit(need[300:], slots), guess.miss_rate(need[300:], slots)):
            assert rate >= best - 1e-12


def test_more_ram_never_hurts_lru_and_perfect():
    rng = np.random.default_rng(2)
    need = needs([rng.choice(30, 3, replace=False) for _ in range(300)], 30)
    for rule in (cache.lru, cache.perfect):
        rates = [rule(need, s) for s in range(3, 30)]
        assert all(a >= b - 1e-12 for a, b in zip(rates, rates[1:]))


def test_popular():
    need = needs([[0, 1], [0, 2], [0, 1], [0, 3]], 4)
    assert cache.popular(need, 1) == pytest.approx(4 / 8)
    assert cache.popular(need, 2) == pytest.approx(2 / 8)
    assert cache.popular(need, 4) == 0
