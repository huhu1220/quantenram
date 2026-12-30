"""Fill the tables in README.md from results/, so that text and measurements cannot drift apart."""
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from quantenram.speed import reach, slots_at  # noqa: E402

read = lambda p: json.loads((ROOT / p).read_text())
curves, forage = read("results/curves.json"), read("results/forage.json")
rows, head = forage["rows"], forage["headline"]
short = lambda m: m.split("/")[-1]


def table(header, lines):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(l) + " |" for l in lines])


def put(text, key, body):
    pattern = rf"(<!-- {key} -->).*?(<!-- /{key} -->)"
    assert re.search(pattern, text, re.S), key
    inline = key == "pricelist-model"
    return re.sub(pattern, lambda m: m[1] + ("" if inline else "\n") + body + ("" if inline else "\n") + m[2], text, flags=re.S)


text = (ROOT / "README.md").read_text()
found = lambda c, rule, at: 100 * (1 - float(np.interp(at, c["reach"] + [1.0], c[rule] + [0.0])))

text = put(text, "models", table(
    ["Model", "Experts per layer", "Used per token", "Next token right", "Halfway means", "Usual cache finds", "Crystal ball finds"],
    [[f"[{short(c['model'])}](https://huggingface.co/{c['model']})", str(c["n_experts"]), str(c["top_k"]), f"{100 * c['accuracy']:.1f} %",
      f"{round(slots_at(0.5, c['n_experts'], c['top_k']))} experts in RAM", f"{found(c, 'lru', 0.5):.0f} %", f"{found(c, 'perfect', 0.5):.0f} %"] for c in curves]))

static = [found(c, "popular", 0.5) for c in curves]
text = put(text, "why", f"Hit rates that grow with the logarithm of the cache are known from web caches, where they come from Zipf's law (Breslau et al., *Web Caching and Zipf-like Distributions*, 1999). "
           f"Popularity explains only a part here: with the most popular experts in RAM for good, {min(static):.0f} to {max(static):.0f} % are found halfway. The rest comes from reuse: what was needed a moment ago is often needed again.")

# one line per model: the price whose reads come closest to the crystal ball
plain = [r for r in rows if not r["bits"] and r["use"] == r["top_k"]]
lines, picks = [], []
for c in curves:
    mine = [r for r in plain if r["model"] == c["model"]]
    if not mine:
        continue
    middle = min({r["slots"] for r in mine}, key=lambda n: abs(reach(n, c["n_experts"], c["top_k"]) - 0.5))
    mine = [r for r in mine if r["slots"] == middle]
    at = reach(middle, c["n_experts"], c["top_k"])
    ball, usual = 100 - found(c, "perfect", at), 100 * next((r["miss"] for r in mine if r["price"] == 0), 1 - found(c, "lru", at) / 100)
    r = min((r for r in mine if r["price"] > 0), key=lambda r: abs(100 * r["miss"] - ball))
    picks.append(dict(r, usual=usual, ball=ball))
    lines.append([short(c["model"]), f"{middle} of {c['n_experts']}", f"{usual:.0f} %", f"{ball:.0f} %", f"**{100 * r['miss']:.0f} %** (price {r['price']:g})",
                  f"{r['accuracy_change']:+.2f} ± {r['accuracy_error']:.2f} points", f"{r['nll_change']:+.3f} ± {r['nll_error']:.3f}"])
text = put(text, "forage", table(["Model", "Experts in RAM", "Read: usual cache", "Read: crystal ball", "Read: foraging", "Next token right", "Surprise"], lines))

quiz = read("results/quiz.json")
text = put(text, "quiz", f"Answers in a chat: {quiz[0]['questions']} short questions with checkable answers ([tools/quiz.py](tools/quiz.py)), Ling-mini-2.0 at 4 bits, {quiz[0]['slots']} experts per layer in RAM. "
           + ", ".join(f"{q['right']} right with price {q['price']:g} ({100 * q['miss']:.0f} % read)" if q["price"] else f"{q['right']} right with normal routing ({100 * q['miss']:.0f} % read)" for q in quiz) + ". "
           "Two answers more or less mean nothing here, but the model clearly keeps working.")

if (ROOT / "results/pricelist.json").exists():
    p = read("results/pricelist.json")
    text = put(text, "pricelist-model", f"{short(p['model'])}, {p['gb']:.2f} GB for experts")
    text = put(text, "pricelist", table(["What changes", "Experts per layer in RAM", "Read per token", "Next token right", "Surprise"],
                                        [[r["name"], str(r["slots"]), f"{r['mb']:.0f} MB", f"{r['accuracy_change']:+.2f} ± {r['accuracy_error']:.2f}" if r["accuracy_error"] is not None else "",
                                          f"{r['nll_change']:+.3f}"] for r in p["rows"]]))
p = read("results/run.json")
c = p["comparison"]
text = put(text, "run", f"{p['title']} on {p['machine']}, no GPU, SSD: {p['ssd']}.\n\n" + table(
    ["Experts per layer in RAM", "Price", "RAM of the whole program", "Read per token", "Tokens per second"],
    [[f"{r['slots']} of {p['n_experts']}", f"{r['price']:g}" + (" (unchanged)" if not r["price"] else ""), f"{r['peak_ram_gib']:.2f} GiB", f"{1000 * r['gb_per_token']:.0f} MB", f"**{r['tokens_per_s']:.1f}**"] for r in p["rows"]])
    + "\n\nThe same model in [llama.cpp](https://github.com/ggml-org/llama.cpp), with the same limit for all memory, the same prompt and 60 new tokens:\n\n" + table(
    ["Memory limit", "llama.cpp (Q4_0, memory mapped)", "quantenram, normal routing", "quantenram, foraging (price 0.2)"],
    [[f"{r['limit_mib'] / 1024:.1f} GiB", f"{r['llama_cpp']:.1f} tokens/s", f"{r['unchanged']:.1f}", f"{r['forage']:.1f}"] for r in c["rows"]])
    + f"\n\nllama.cpp is faster when everything fits ({c['everything_in_ram']['llama_cpp_repacked']:.0f} tokens per second here), and it reads prompts faster because it handles them in batches. One prompt only, so take the numbers as a rough comparison.")

out = subprocess.run([sys.executable, "-m", "quantenram.cli", "ceiling", "deepseek-v4.1-flash", "--ram", "32", "--ssd", "5"], cwd=ROOT / "src", capture_output=True, text=True, check=True).stdout
text = put(text, "ceiling", "```\n" + out.rstrip() + "\n```")
half = {c["model"]: found(c, "lru", 0.5) for c in curves}
group = [c for c in curves if abs(half[c["model"]] - np.median(list(half.values()))) <= 12]
odd = [c for c in curves if c not in group]
lru, ball = ([found(c, rule, 0.5) for c in group] for rule in ("lru", "perfect"))
saved = [1 - (100 - found(c, "perfect", 0.5)) / (100 - found(c, "lru", 0.5)) for c in curves]
worst = min(picks, key=lambda r: r["accuracy_change"])
summary = [
    f"**Most models follow one curve.** Measure the RAM on a scale from \"only what one token uses\" to \"everything fits\", on which every doubling is one equal step. "
    f"{len(group)} of {len(curves)} models with {min(c['n_experts'] for c in curves)} to {max(c['n_experts'] for c in curves)} experts per layer then lie close together: halfway, the usual cache finds {min(lru):.0f} to {max(lru):.0f} % of the needed experts in RAM."
    + (f" The exception is {' and '.join(short(c['model']) for c in odd)} with {' and '.join(f'{half[c['model']]:.0f}' for c in odd)} %, which uses its experts far more evenly." if odd else ""),
    f"**Predicting has a ceiling.** Halfway, a perfect crystal ball finds {min(ball):.0f} to {max(ball):.0f} %. In all models it saves {100 * min(saved):.0f} to {100 * max(saved):.0f} % of the reads, not more.",
    f"**Foraging gets around it.** If the model may take an expert that is almost as good and already in RAM, it reads as little as with the crystal ball. "
    f"{short(head['model'])}: {100 * head['forage']:.0f} % instead of {100 * head['lru']:.0f} % of its experts, while next-token accuracy changes by {head['change']:+.1f} ± {head['error']:.1f} points. "
    f"The largest loss of all models was {worst['accuracy_change']:+.1f} ± {worst['accuracy_error']:.1f} points ({short(worst['model'])}). Not our idea, see below.",
]
small = p["rows"][0], p["rows"][1], c["rows"][0]
summary.append(f"**It runs.** {p['title']} answers with {small[0]['peak_ram_gib']:.1f} GiB of RAM for the whole program, on {p['machine']} without a GPU: {small[0]['tokens_per_s']:.1f} tokens per second with normal routing, "
               f"{small[1]['tokens_per_s']:.1f} with foraging. llama.cpp reaches {small[2]['llama_cpp']:.1f} in the same RAM.")
summary = [summary[-1], *summary[:-1]]
text = put(text, "summary", "\n".join(f"{i}. {s}" for i, s in enumerate(summary, 1)))
(ROOT / "README.md").write_text(text)
print("README.md updated")
