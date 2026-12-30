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
NAMES = {"granite-3.1-1b-a400m-base": "Granite 1B", "granite-3.1-3b-a800m-base": "Granite 3B", "OLMoE-1B-7B-0924": "OLMoE 7B", "MiniCPM5-15B-A2.5B": "MiniCPM5 15B",
         "Qwen1.5-MoE-A2.7B": "Qwen1.5-MoE", "Ling-mini-2.0": "Ling-mini 16B", "Qwen3-30B-A3B": "Qwen3 30B",
         "Moonlight-16B-A3B": "Moonlight 16B"}
short = lambda m: NAMES.get(m.split("/")[-1], m.split("/")[-1])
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
    half = [100 * (1 - float(np.interp(0.5, c["reach"] + [1], c["lru"] + [0]))) for c in curves]
    odd = [i for i, h in enumerate(half) if abs(h - np.median(half)) > 12]
    a.set_title(f"{len(curves) - len(odd)} of {len(curves)} models lie close together")
    for i in odd:
        a.annotate(short(curves[i]["model"]), (0.6, 100 * (1 - float(np.interp(0.6, curves[i]["reach"] + [1], curves[i]["lru"] + [0])))),
                   xytext=(5, -9), textcoords="offset points", color=INK)
    return fig, a, b, curves, forage


def finish(fig, a, b, curves, forage):
    a.text(0.03, 86, "red: crystal ball", color=HOT)
    a.text(0.44, 18, "dark: usual cache (LRU)", color=INK)
    a.text(0.44, 4.5, "circles: DeepSeek V4.1 Flash,\npublished by DeepInfer-Mac", color=GREY)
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
                   ms=4.5, lw=1.2, elinewidth=0.8, capsize=2, label=short(c["model"]))
    b.axhline(0, color=GREY, lw=0.8, zorder=0)
    b.axvline(100, color=HOT, lw=1.2, zorder=0)
    b.text(98, 0.97, "crystal ball", color=HOT, ha="right", va="top", transform=b.get_xaxis_transform())
    b.set(xlabel="Reads saved, crystal ball = 100", ylabel="Next token right, change in points", ylim=(None, 0.8))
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
