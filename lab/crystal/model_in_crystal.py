"""Send all 494 million parameters of Qwen2.5-0.5B-Instruct through the simulated crystal.

    python lab/crystal/model_in_crystal.py            # original, then good, medium and bad material
    python lab/crystal/model_in_crystal.py --balance  # the same with loud beams turned down

Takes about 4 minutes per material level on two CPU cores and needs 8 GB of RAM.
"""
import argparse
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from crystal import Crystal, Material

T = 128


class Optical:
    """The language model with every matrix written to and read from crystals."""

    def __init__(s, name="Qwen/Qwen2.5-0.5B-Instruct"):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        s.tok = AutoTokenizer.from_pretrained(name)
        s.tok.padding_side = "left"
        s.net = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
        s.lin = {"model.embed_tokens": s.net.model.embed_tokens}
        s.lin.update({n: m for n, m in s.net.named_modules() if isinstance(m, torch.nn.Linear) and n != "lm_head"})
        s.orig = {n: m.weight.detach().clone() for n, m in s.lin.items()}
        s.gain, s.mat, s.noise = {}, None, torch.Generator()
        s.rms = {n: w.square().mean(1).sqrt().clamp_min(1e-12) for n, w in s.orig.items()}
        for n, m in s.lin.items():
            z = s.net.lm_head if n == "model.embed_tokens" else m
            z.forward = s._read(z, n)

    def _read(s, z, n):
        def forward(x):
            mat = s.mat
            if n in s.gain:
                x = x / s.gain[n]
            if mat and mat.bits:  # the light has 2^bits levels, one amplifier per 128 beams
                q = 2 ** (mat.bits - 1) - 1
                a = x.unflatten(-1, (-1, T))
                step = a.abs().amax(-1, keepdim=True).clamp_min(1e-12) / q
                x = (torch.round(a / step) * step).flatten(-2)
            y = F.linear(x, z.weight, z.bias)
            if mat and mat.detector:
                y = y + mat.detector * x.norm(dim=-1, keepdim=True) * s.rms[n] * torch.randn(y.shape, generator=s.noise)
            return y

        return forward

    @torch.no_grad()
    def write(s, mat, seed=0, n=256, gain=None):
        """Cut all matrices into 128 x 128 pages, fill cube after cube, read everything back. Returns the error."""
        s.gain = gain or {}
        want = lambda k: s.orig[k] * s.gain[k] if k in s.gain else s.orig[k]
        s.rms = {k: want(k).square().mean(1).sqrt().clamp_min(1e-12) for k in s.lin}
        s.mat = mat
        s.noise.manual_seed(seed + 1)
        for k, m in s.lin.items():
            m.weight.data.copy_(s.orig[k])
        if mat is None:
            return 0.0
        crystal, sizes, pages = Crystal(n, seed=seed), [], []
        for k in s.lin:
            w = want(k) / s.rms[k][:, None]
            rows, cols = w.shape
            t = F.pad(w, (0, -cols % T, 0, -rows % T)).unflatten(1, (-1, T)).unflatten(0, (-1, T)).permute(0, 2, 1, 3).flatten(0, 1)
            sizes.append(len(t))
            pages.append(t)
        pages, err, tot = torch.cat(pages), 0.0, 0.0
        for a in range(0, len(pages), crystal.m):
            w = pages[a : a + crystal.m].clone()
            r = crystal.through(w, mat)
            err, tot = err + float((r - w).square().sum()), tot + float(w.square().sum())
            pages[a : a + crystal.m] = r
        for (k, m), t in zip(s.lin.items(), pages.split(sizes)):
            rows, cols = s.orig[k].shape
            w = t.unflatten(0, (-(-rows // T), -1)).permute(0, 2, 1, 3).flatten(2, 3).flatten(0, 1)[:rows, :cols]
            m.weight.data.copy_(w * s.rms[k][:, None])
        return math.sqrt(err / tot)

    @torch.no_grad()
    def balance(s, ids):
        """Loud beams quieter, their gratings stronger: c = sqrt(input strength / weight strength)."""
        s.write(None)
        total, back = {}, []
        for n, m in s.lin.items():
            if n == "model.embed_tokens":
                continue
            old = m.forward

            def f(x, n=n, old=old):
                total[n] = total.get(n, 0) + x.square().flatten(0, -2).sum(0)
                return old(x)

            back.append((m, old))
            m.forward = f
        s.net(ids, use_cache=False)
        for m, old in back:
            m.forward = old
        out = {}
        for n, q in total.items():
            c = (q.sqrt().clamp_min(1e-6) / s.orig[n].square().sum(0).sqrt().clamp_min(1e-6)).sqrt()
            out[n] = c / c.log().mean().exp()
        return out

    @torch.no_grad()
    def accuracy(s, ids, batch=4):
        hits = [(s.net(b, use_cache=False).logits[:, :-1].argmax(-1) == b[:, 1:]).float().mean(1) for b in ids.split(batch)]
        return float(torch.cat(hits).mean())

    @torch.no_grad()
    def answer(s, question, length=40):
        chat = [{"role": "user", "content": question}]
        e = s.tok(s.tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True), return_tensors="pt")
        o = s.net.generate(**e, max_new_tokens=length, do_sample=False)
        return s.tok.decode(o[0, e.input_ids.shape[1] :], skip_special_tokens=True).strip()


if __name__ == "__main__":
    import sys

    p = argparse.ArgumentParser()
    p.add_argument("--balance", action="store_true")
    a = p.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from quantenram.trace import articles

    model = Optical()
    ids = [i for i in (model.tok(t).input_ids[:513] for t in articles()) if len(i) == 513]
    gain = model.balance(torch.tensor(ids[-4:])) if a.balance else None
    ids = torch.tensor(ids[:16])
    for level in (None, 1, 2, 3):
        e = model.write(None if level is None else Material.level(level), gain=gain if level else None)
        print(f"material {level or 'none'}: parameter error {100 * e:.1f}%, next token right {100 * model.accuracy(ids):.1f}%")
        print("   ", model.answer("What is the capital of France?"))
