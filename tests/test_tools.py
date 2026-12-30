"""Traces on disk, the speed calculator and the command line. Needs numpy only."""
import json
from pathlib import Path

import numpy as np
import pytest

from quantenram import cache, speed
from quantenram.cli import main, measure
from quantenram.trace import Trace

ROOT = Path(__file__).resolve().parents[1]
FLASH = speed.Model("flash", 40, 384, 6, 35389440, 8.2)


def fake(tmp_path, n=40, k=4):
    rng = np.random.default_rng(0)
    popular = rng.dirichlet(np.ones(n) * 0.5)
    e = np.stack([[[rng.choice(n, k, replace=False, p=popular) for _ in range(50)] for _ in range(2)] for _ in range(3)])
    meta = dict(format=1, model="test/fake", moe_layers=3, n_experts=n, top_k=k, expert_params=1000)
    t = Trace(e, np.full(e.shape, 1 / k, np.float32), meta)
    t.save(tmp_path / "fake.npz")
    return t


def test_trace_survives_the_disk(tmp_path):
    t = fake(tmp_path)
    u = Trace.load(tmp_path / "fake.npz")
    assert (u.experts == t.experts).all() and u.meta == t.meta
    assert np.abs(u.shares - t.shares).max() < 1 / 255


def test_unknown_format_is_refused(tmp_path):
    t = fake(tmp_path)
    t.meta["format"] = 99
    t.save(tmp_path / "new.npz")
    with pytest.raises(ValueError, match="format"):
        Trace.load(tmp_path / "new.npz")


def test_curves_fall_with_more_ram(tmp_path):
    fake(tmp_path)
    m = measure(tmp_path / "fake.npz")
    for rule in cache.RULES:
        assert all(a >= b - 0.02 for a, b in zip(m[rule], m[rule][1:]))
    assert all(p <= u + 1e-9 for p, u in zip(m["perfect"], m["lru"]))


def test_bytes_per_token():
    # 40 layers, 6 experts, 35.4 million numbers, half a byte each
    assert FLASH.reads_everything(4) == pytest.approx(4.2467, abs=1e-3)
    assert FLASH.slots(17.0, 4) == pytest.approx(17e9 / 17694720 / 40)


def test_more_ram_is_never_slower():
    for rule in ("lru", "perfect"):
        v = [speed.ceiling(FLASH, gb, 5, rule=rule)["tokens_per_s"] for gb in (2, 5, 10, 20, 40, 80, 400)]
        assert all(b >= a for a, b in zip(v, v[1:]))
        assert v[-1] == float("inf"), "when everything fits, the SSD is no limit"
        c = speed.ceiling(FLASH, 20, 5, rule=rule)
        assert c["range"][0] <= c["tokens_per_s"] <= c["range"][1]


def test_shipped_curve():
    c = speed.rule_of_thumb()
    assert c["reach"][0] == 0 and c["reach"][-1] == 1
    assert all(p <= u for p, u in zip(c["perfect"]["mean"], c["lru"]["mean"]))
    assert speed.miss_rate(0, 64, 8) == 1.0 and speed.miss_rate(64, 64, 8) == 0.0


def test_reach_is_logarithmic():
    assert speed.reach(8, 64, 8) == 0 and speed.reach(64, 64, 8) == pytest.approx(1)
    assert speed.reach(16, 64, 8) == pytest.approx(1 / 3) and speed.reach(32, 64, 8) == pytest.approx(2 / 3)
    assert speed.slots_at(speed.reach(20, 384, 6), 384, 6) == pytest.approx(20)


@pytest.mark.parametrize("path", sorted((ROOT / "traces").glob("*.npz")), ids=lambda p: p.stem)
def test_shipped_traces(path):
    t = Trace.load(path)
    assert t.experts.shape == (t.meta["moe_layers"], t.meta["documents"], t.meta["tokens"], t.top_k)
    assert t.experts.max() < t.n_experts
    one = t.experts[0, 0]
    assert all(len(set(r)) == t.top_k for r in one[:50]), "a token never uses an expert twice"
    assert t.meta["accuracy"] > 0.3


def test_command_line(tmp_path, capsys):
    fake(tmp_path)
    main(["curve", str(tmp_path / "fake.npz"), "--json", str(tmp_path / "out.json")])
    assert "crystal ball" in capsys.readouterr().out
    assert json.loads((tmp_path / "out.json").read_text())[0]["model"] == "test/fake"
    main(["ceiling", "deepseek-v4.1-flash", "--ram", "32", "--ssd", "5"])
    assert "tokens/s" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main(["ceiling", "deepseek-v4.1-flash", "--ram", "8", "--ssd", "5"])
