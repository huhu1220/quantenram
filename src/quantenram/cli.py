"""Command line: quantenram trace | curve | ceiling | forage | pack | run"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REACH = (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _trace(a) -> None:
    from .trace import record

    t = record(a.model, a.documents, a.tokens, ids=np.load(a.ids) if a.ids else None, cache_dir=a.cache, stream=a.stream)
    out = Path(a.output or f"{t.name.lower()}.npz")
    t.save(out)
    print(json.dumps(t.meta, indent=1))
    print(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)")


def measure(path, slots: list[int] | None = None) -> dict:
    """Miss rates of one trace for growing RAM, from "just what one token uses" to nearly everything."""
    from .cache import RULES, curve
    from .speed import reach, slots_at
    from .trace import Trace

    t = Trace.load(path)
    slots = slots or sorted({round(slots_at(r, t.n_experts, t.top_k)) for r in REACH})
    return dict(model=t.meta["model"], n_experts=t.n_experts, top_k=t.top_k, moe_layers=t.meta["moe_layers"], accuracy=t.meta.get("accuracy"),
                slots=slots, reach=[round(reach(s, t.n_experts, t.top_k), 4) for s in slots], **curve(t.experts, t.n_experts, slots, (*RULES, "popular")))


def _curve(a) -> None:
    rows = [measure(p) for p in a.traces]
    for r in rows:
        print(f"\n{r['model']}  ({r['n_experts']} experts per layer, {r['top_k']} used per token)")
        print("experts found in RAM, for growing RAM")
        print("  slots per layer   " + "".join(f"{s:>7}" for s in r["slots"]))
        for rule, name in (("popular", "most popular only"), ("lru", "usual rule (LRU)"), ("habit", "by habit"), ("perfect", "crystal ball")):
            print(f"  {name:<18}" + "".join(f"{100 * (1 - m):>6.0f}%" for m in r[rule]))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))


def _ceiling(a) -> None:
    from importlib import resources

    from .speed import Model, ceiling

    known = json.loads(resources.files("quantenram").joinpath("models.json").read_text())
    if a.model not in known:
        sys.exit(f"unknown model {a.model!r}. Known: {', '.join(known)}")
    k = known[a.model]
    m = Model(k["name"], k["moe_layers"], k["n_experts"], k["top_k"], k["expert_params"], k["other_gb"])
    room = a.ram - a.system - k["other_gb"]
    if room <= 0:
        sys.exit(f"{a.ram} GB is too little: {k['other_gb']} GB of this model must always be in RAM, plus {a.system} GB for the system.")
    print(f"{m.name}: {room:.1f} GB left for experts, {m.slots(room, a.bits):.0f} of {m.n_experts} per layer at {a.bits} bits")
    print(f"without any expert in RAM: {m.reads_everything(a.bits):.2f} GB to read per token\n")
    for rule, text in (("lru", "usual rule (LRU)"), ("perfect", "crystal ball: nothing that keeps the routing can be faster")):
        c = ceiling(m, room, a.ssd, a.bits, rule)
        between = "" if c["miss"] == 0 else f" ({c['range'][0]:.1f} to {c['range'][1]:.1f}, depending on the model)"
        print(f"  {text}\n     {100 * c['miss']:.0f}% of the experts missing, {c['gb_per_token']:.2f} GB per token, at most {c['tokens_per_s']:.1f} tokens/s{between}")


def compare(model: str, n_experts: int, top_k: int, runs) -> list[dict]:
    """One row per setting: reads, and what they cost compared with the first run, article by article."""
    base, rows = runs[0], []
    for r in runs:
        q, n = r.policy, len(r.accuracy)
        right, nll = 100 * (r.accuracy - base.accuracy), r.nll - base.nll
        error = lambda d: round(float(d.std(ddof=1) / n**0.5), 4) if n > 1 else None
        rows.append(dict(model=model, n_experts=n_experts, top_k=top_k, slots=q.slots, price=q.price, bits=q.bits, use=q.use or top_k,
                         miss=round(q.miss_rate, 4), same_choice=round(q.same_choice, 4), accuracy=round(100 * float(r.accuracy.mean()), 3),
                         nll=round(float(r.nll.mean()), 4), accuracy_change=round(float(right.mean()), 3), accuracy_error=error(right),
                         nll_change=round(float(nll.mean()), 4), nll_error=error(nll), articles=n))
    return rows


def _forage(a) -> None:
    from .engine import load
    from .forage import Forager
    from .trace import articles, tokenize

    e = load(a.model, cache_dir=a.cache, stream=a.stream)
    ids = tokenize(e.w, articles(), a.documents, a.tokens)
    slots = a.slots or round(5 * e.spec.top_k)
    runs = e.run(ids, [Forager(p, slots, a.bits, a.use) for p in a.prices])
    rows = compare(a.model, e.spec.experts, e.spec.top_k, runs)
    print(f"\n{a.model}: {slots} of {e.spec.experts} experts per layer in RAM")
    print("  price   needed experts read   next token right   change (± error)")
    for r in rows:
        print(f"  {r['price']:<7g} {100 * r['miss']:>13.1f}% {r['accuracy']:>20.2f}% {r['accuracy_change']:>+10.2f} ± {r['accuracy_error'] or 0:.2f}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1) + "\n")


def _pack(a) -> None:
    from .pack import pack

    out = pack(a.model, a.output, cache_dir=a.cache, stream=a.stream)
    print(f"{out}: {sum(f.stat().st_size for f in out.iterdir()) / 1e9:.1f} GB")


def question_to_ids(folder: Path, text: str, chat: bool = True) -> tuple[object, list[int], set[int]]:
    """Tokenizer, token numbers of the (chat formatted) text, and the numbers that end an answer."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    cfg = json.loads((folder / "tokenizer_config.json").read_text()) if (folder / "tokenizer_config.json").exists() else {}
    word = lambda k: v["content"] if isinstance(v := cfg.get(k), dict) else v
    if chat and cfg.get("chat_template"):
        from jinja2 import Environment

        text = Environment().from_string(cfg["chat_template"]).render(
            messages=[{"role": "user", "content": text}], add_generation_prompt=True, bos_token=word("bos_token") or "", eos_token=word("eos_token") or "")
    ends = {tok.token_to_id(w) for w in (word("eos_token"), "<|endoftext|>", "<|im_end|>", "<|role_end|>") if w}
    return tok, tok.encode(text, add_special_tokens=False).ids, ends - {None}


def _run(a) -> None:
    from .run import Pantry, write

    folder = Path(a.folder)
    tok, ids, ends = question_to_ids(folder, a.text, not a.plain)
    p = Pantry(folder, a.slots, a.price, length=len(ids) + a.limit + 1)
    done = [0]

    def show(out):
        text = tok.decode(out)
        if not text.endswith("\ufffd"):  # half of a character that needs two tokens
            print(text[done[0]:], end="", flush=True)
            done[0] = len(text)

    write(p, ids, a.limit, ends, show)
    r = p.report()
    print(f"\n\n{r['tokens']} tokens, {r['tokens_per_s']:.1f} per second, {r['peak_ram_gib']:.2f} GiB of RAM at most, "
          f"{100 * r['miss']:.0f}% of the experts read from the SSD ({r['gb_per_token']:.3f} GB per token)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="quantenram", description="Measure how fast a model that does not fit into RAM can possibly run.")
    s = p.add_subparsers(required=True)
    t = s.add_parser("trace", help="record which experts a model picks")
    t.set_defaults(run=_trace)
    f = s.add_parser("forage", help="prefer experts that are already in RAM and measure the damage")
    f.set_defaults(run=_forage)
    f.add_argument("--prices", type=float, nargs="+", default=[0, 0.1, 0.2, 0.4])
    f.add_argument("--slots", type=int, help="experts per layer in RAM (default: five times what a token uses)")
    f.add_argument("--bits", type=float, help="round the experts to this many bits")
    f.add_argument("--use", type=int, help="use only this many experts per token")
    f.add_argument("--json", help="also write the rows to this file")
    k = s.add_parser("pack", help="prepare a model for running from the SSD (4 bits per number)")
    k.set_defaults(run=_pack)
    r = s.add_parser("run", help="run a packed model with only a few experts in RAM")
    r.set_defaults(run=_run)
    r.add_argument("folder", help="what `quantenram pack` wrote")
    r.add_argument("text", help="a question, or with --plain a text to continue")
    r.add_argument("--slots", type=int, default=40, help="experts per layer in RAM")
    r.add_argument("--price", type=float, default=0.0, help="foraging: 0 changes nothing, 0.2 is a good start")
    r.add_argument("--limit", type=int, default=200, help="longest answer in tokens")
    r.add_argument("--plain", action="store_true", help="no chat format")
    for q in (t, f, k):
        q.add_argument("model", help="Hugging Face id or local folder")
        if q is not k:
            q.add_argument("--documents", type=int, default=12)
            q.add_argument("--tokens", type=int, default=768)
        q.add_argument("--cache", help="where downloads go")
        q.add_argument("--stream", action="store_true", help="delete each downloaded shard once it was used")
    t.add_argument("-o", "--output")
    t.add_argument("--ids", help="token numbers from a .npy file (documents, tokens + 1), for tokenizers that need custom code")
    k.add_argument("-o", "--output", required=True, help="folder for the packed model")
    c = s.add_parser("curve", help="replay traces against caches of different size")
    c.set_defaults(run=_curve)
    c.add_argument("traces", nargs="+")
    c.add_argument("--json")
    g = s.add_parser("ceiling", help="upper limit for tokens per second on your computer")
    g.set_defaults(run=_ceiling)
    g.add_argument("model", help="short name, see models.json")
    g.add_argument("--ram", type=float, required=True, help="GB of RAM in the computer")
    g.add_argument("--ssd", type=float, required=True, help="GB per second the SSD really reads")
    g.add_argument("--bits", type=float, default=4.5, help="bits per expert parameter, including overhead")
    g.add_argument("--system", type=float, default=5, help="GB used by the system and other programs")
    a = p.parse_args(argv)
    np.seterr(all="raise", under="ignore")
    a.run(a)


if __name__ == "__main__":
    main()
