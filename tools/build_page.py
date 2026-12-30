"""Put the measured numbers into docs/template.html and write docs/index.html (one file, no server)."""
import json
from pathlib import Path

import numpy as np

from figure import short

ROOT = Path(__file__).resolve().parents[1]
read = lambda p: json.loads((ROOT / p).read_text())
curves, forage = read("results/curves.json"), read("results/forage.json")
curve = read("src/quantenram/curve.json")
names = [short(c["model"]) for c in curves]

half = [100 * (1 - float(np.interp(0.5, c["reach"] + [1], c["lru"] + [0]))) for c in curves]
odd = [n for n, h in zip(names, half) if abs(h - np.median(half)) > 12]

# the three bars: one model, one amount of RAM
main = forage["headline"]
rows = [
    dict(name="Usual cache (LRU)", miss=main["lru"], note="What most software does: whoever was not used for the longest time has to leave."),
    dict(name="Perfect crystal ball", miss=main["perfect"], ball=True, note="Knows the future. No cache and no predictor can be better without changing what the model picks."),
    dict(name="Eat what is there", miss=main["forage"], note=f"The model may take an expert that is almost as good and already in RAM. The share of next tokens guessed right changes by {main['change']:+.1f} ± {main['error']:.1f} points."),
]
data = dict(
    known=read("src/quantenram/models.json"), curve=curve,
    models=[dict(name=n, reach=c["reach"] + [1], lru=c["lru"] + [0], perfect=c["perfect"] + [0]) for n, c in zip(names, curves)],
    published=read("results/published.json")["points"],
    forage=rows,
    text=dict(
        curve_title=f"{len(names) - len(odd)} of {len(names)} models lie close together",
        curve_note=f"Thin lines: {', '.join(names)}. Thick lines: the mean, which the calculator above uses.{' The low one is ' + ' and '.join(odd) + ', which uses its experts more evenly.' if odd else ''} Circles: DeepSeek V4.1 Flash on a MacBook, "
                   "measured by the authors of DeepInfer-Mac (arXiv 2610.36564), not by us.",
        measured=f"The curves come from {len(names)} models with {min(c['n_experts'] for c in curves)} to {max(c['n_experts'] for c in curves)} experts per layer, traced on Wikipedia articles. For other models and texts they are an estimate.",
        forage=f"{main['model'].split('/')[-1]}, with room for {main['slots']} of {main['n_experts']} experts per layer. The bars show how many of the needed experts must be read from the SSD.",
    ),
)
page = (ROOT / "docs" / "template.html").read_text()
assert "/*DATA*/null" in page
(ROOT / "docs" / "index.html").write_text(page.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))
print("docs/index.html written,", len(names), "models")
