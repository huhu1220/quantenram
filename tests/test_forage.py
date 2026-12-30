"""Foraging must be the unchanged model at price 0 and must save reads when the price rises."""
import numpy as np
import pytest

from quantenram import cache
from quantenram.cache import pick_experts
from quantenram.forage import Forager


def scores(seed=0, tokens=400, n=32):
    rng = np.random.default_rng(seed)
    drift = np.cumsum(rng.normal(size=(tokens, n)), 0) * 0.15
    return drift + rng.normal(size=(tokens, n))


def test_price_zero_changes_nothing():
    p = scores()
    f = Forager(0.0, slots=8)
    got = np.sort(f.choose(0, p, 4), 1)
    np.testing.assert_array_equal(got, np.sort(pick_experts(p, 4), 1))
    assert f.same_choice == 1.0
    # experts used by the same token are equally old, so ties may fall differently
    assert f.miss_rate == pytest.approx(cache.lru(cache.one_hot(got, 32), 8), abs=0.005)


def test_higher_price_fewer_reads():
    p = scores(1)
    rates = []
    for price in (0.0, 0.1, 0.3, 1.0):
        f = Forager(price, slots=8)
        f.choose(0, p, 4)
        rates.append(f.miss_rate)
    assert rates == sorted(rates, reverse=True) and rates[-1] < rates[0] / 2


def test_every_token_gets_different_experts():
    p = scores(2)
    chosen = Forager(0.4, slots=10).choose(0, p, 5)
    assert all(len(set(row)) == 5 for row in chosen)


def test_group_rule_is_respected():
    p = scores(3)
    chosen = Forager(0.2, slots=12).choose(0, p, 4, groups=8, top_groups=2)
    assert all(len(set(row // 4)) <= 2 for row in chosen), "only two of eight groups may be used"


def test_price_per_layer():
    points = np.random.default_rng(3).random((200, 30))
    one, two = Forager(0.5, 8), Forager({4: 0.5}, 8)
    for layer in (3, 4):
        one.choose(layer, points, 3)
        two.choose(layer, points, 3)
    assert two.misses[4] == one.misses[4] < two.misses[3]
