"""Draw docs/figure.png from the files in results/."""
import json
import math
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INK, HOT, GREY = "#24101c", "#d8232a", "#6b6b6b"
MARKS = ["o", "s", "^", "D", "v", "P", "X"]
read = lambda p: json.loads((ROOT / "results" / p).read_text())


def draw():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False})
    curves, forage, published = read("curves.json"), read("forage.json")["rows"], read("published.json")["points"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.5), layout="constrained", width_ratios=(1.12, 1))
    for c in curves:
        for rule, color in (("lru", INK), ("perfect", HOT)):
            a.plot(c["reach"] + [1], [100 * (1 - m) for m in c[rule]] + [100], color=color, lw=1.4, alpha=0.6, solid_capstyle="round")
    for p in published:
        a.plot(p["reach"], 100 * p["found"], "o", ms=6.5, mfc="white", mec=HOT if p["rule"] == "perfect" else INK, mew=1.8, zorder=5, clip_on=False)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1], ["only what one\ntoken uses", "", "halfway", "", "all experts\nfit"])
    a.set(xlim=(-0.03, 1.03), ylim=(0, 102), xlabel="RAM, each doubling is an equal step", ylabel="Needed experts found in RAM (%)")
    a.set_yticks([0, 25, 50, 75, 100])
    a.grid(axis="y", color="#e6e0e3", lw=0.7)
    a.set_axisbelow(True)
    a.set_title(f"{len(curves)} models follow almost the same curve")
    return fig, a, b, curves, forage


def finish(fig, a, b, curves, forage):
    a.text(0.13, 82, "crystal ball", color=HOT)
    a.text(0.42, 52, "usual cache (LRU)", color=INK)
    a.text(0.15, 9, "circles: DeepSeek V4.1 Flash,\npublished by DeepInfer-Mac", color=GREY)
    for i, c in enumerate(curves):
        mine = [r for r in forage if r["model"] == c["model"] and not r["bits"] and r["use"] == r["top_k"]]
        if not mine:
            continue
        place = lambda n: math.log(n / c["top_k"]) / math.log(c["n_experts"] / c["top_k"])
        middle = min({r["slots"] for r in mine}, key=lambda n: abs(place(n) - 0.5))
        mine = sorted((r for r in mine if r["slots"] == middle), key=lambda r: r["price"])
        ball = float(np.interp(place(middle), c["reach"] + [1], c["perfect"] + [0]))
        x = [(mine[0]["miss"] - r["miss"]) / (mine[0]["miss"] - ball) for r in mine]  # 0: usual cache, 1: crystal ball
        keep = [j for j in range(len(x)) if x[j] < 1.65]
        color = plt.get_cmap("viridis")(0.05 + 0.85 * i / max(1, len(curves) - 1))
        b.errorbar([100 * x[j] for j in keep], [mine[j]["accuracy_change"] for j in keep], [mine[j]["accuracy_error"] or 0 for j in keep], color=color, marker=MARKS[i % 7],
                   ms=4.5, lw=1.2, elinewidth=0.8, capsize=2, label=c["model"].split("/")[-1])
    b.axhline(0, color=GREY, lw=0.8, zorder=0)
    b.axvline(100, color=HOT, lw=1.2, zorder=0)
    b.text(98, 0.97, "crystal ball", color=HOT, ha="right", va="top", transform=b.get_xaxis_transform())
    b.set(xlabel="Reads saved, crystal ball = 100", ylabel="Next token right, change in points")
    b.set_title("Foraging saves as much for a small loss")
    b.legend(loc="lower left", handlelength=1.6)
    b.grid(axis="y", color="#e6e0e3", lw=0.7)
    b.set_axisbelow(True)


if __name__ == "__main__":
    parts = draw()
    finish(*parts)
    (ROOT / "docs").mkdir(exist_ok=True)
    parts[0].savefig(ROOT / "docs" / "figure.png", dpi=220)
    print("docs/figure.png written")
