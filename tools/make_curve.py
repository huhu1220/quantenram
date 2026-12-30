"""Replay all traces and write the measured curves.

    python tools/make_curve.py

results/curves.json          one entry per model
src/quantenram/curve.json    mean, lowest and highest value over all models, used by the calculator
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantenram.cli import measure  # noqa: E402

rows = sorted((measure(p) for p in (ROOT / "traces").glob("*.npz")), key=lambda r: (r["n_experts"] / r["top_k"], r["model"]))
grid = np.round(np.arange(0, 1.01, 0.1), 1)
out = {"reach": grid.tolist(), "models": [r["model"] for r in rows]}
for rule in ("lru", "habit", "perfect"):
    table = np.array([np.interp(grid, r["reach"] + [1.0], r[rule] + [0.0]) for r in rows])  # everything fits: nothing is missing
    out[rule] = dict(mean=table.mean(0).round(4).tolist(), low=table.min(0).round(4).tolist(), high=table.max(0).round(4).tolist())
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "curves.json").write_text(json.dumps(rows, indent=1) + "\n")
(ROOT / "src" / "quantenram" / "curve.json").write_text(json.dumps(out, indent=1) + "\n")
print("reach       ", "  ".join(f"{g:4.1f}" for g in grid))
for rule in ("lru", "perfect"):
    for part in ("mean", "low", "high"):
        print(f"{rule:<7} {part:<4}", "  ".join(f"{100 * (1 - m):3.0f}%" for m in out[rule][part]))
