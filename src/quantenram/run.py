"""Run a packed Mixture-of-Experts model that is larger than the RAM it may use.

Only attention, routers and a few experts per layer live in RAM. Every missing expert is read
from the SSD with one direct request that bypasses the page cache of the system, so the memory
use really is what it says. No GPU, no PyTorch: numpy and one small C file.

``price`` switches foraging on (see forage.py): experts that are almost as good and already in RAM win.
"""
from __future__ import annotations

import ctypes
import json
import mmap
import os
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from importlib import resources
from pathlib import Path

import numpy as np

from .cache import pick_experts

FP, U8P = ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint8)


def kernel() -> ctypes.CDLL:
    """Compile kernel.c for this processor, once."""
    src = Path(str(resources.files("quantenram").joinpath("kernel.c")))
    lib = Path(tempfile.gettempdir()) / f"quantenram-{os.getuid() if hasattr(os, 'getuid') else 0}-{src.stat().st_mtime_ns:x}.so"
    if not lib.exists():
        cc = next((c for c in (os.environ.get("CC"), "gcc", "cc", "clang") if c and shutil.which(c)), None)
        if cc is None:
            raise RuntimeError("a C compiler (gcc or clang) is needed once, to build kernel.c")
        part = lib.with_suffix(f".{os.getpid()}")
        base = [cc, "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", str(src), "-o", str(part), "-lm"]
        if subprocess.run([*base, "-fopenmp"], capture_output=True).returncode:
            subprocess.run(base, check=True)  # no OpenMP: one core
        part.replace(lib)
    k = ctypes.CDLL(str(lib))
    k.mul8.argtypes = [ctypes.c_void_p, FP, ctypes.c_int, ctypes.c_int, FP, FP]
    k.experts.argtypes = [ctypes.POINTER(ctypes.c_void_p), FP, ctypes.c_int, FP, ctypes.c_int, ctypes.c_int, FP]
    k.mul8.restype = k.experts.restype = None
    return k


def _f(a: np.ndarray):
    return a.ctypes.data_as(FP)


class Pantry:
    """A model on the SSD with ``slots`` experts per layer in RAM."""

    def __init__(self, folder: str | Path, slots: int, price: float | dict[int, float] = 0.0, length: int = 2048, readers: int = 4):
        self.dir = Path(folder)
        meta = json.loads((self.dir / "pantry.json").read_text())
        self.s, self.stride, self.price, self.k = meta["spec"], meta["stride"], price, kernel()
        self.expert_bytes = meta["expert_bytes"]
        s = self.s
        self.moe = [i for i in range(s["layers"]) if i not in s["dense_layers"]]
        self.slots = max(s["top_k"], min(slots, s["experts"]))
        self.a = {}
        with open(self.dir / "rest.bin", "rb") as f:
            for name, (at, kind, shape) in meta["table"].items():
                if name.startswith("embed") and "head" in meta["table"]:
                    # one row of the embedding per token: that can stay on the SSD (unless it is also the output layer)
                    self.a[name] = np.memmap(self.dir / "rest.bin", kind, "r", at, tuple(shape))
                else:
                    f.seek(at)
                    self.a[name] = np.fromfile(f, kind, int(np.prod(shape))).reshape(shape)
        flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
        try:
            self.file = os.open(self.dir / "experts.bin", flags)
        except OSError:  # some file systems do not offer direct reads
            self.file = os.open(self.dir / "experts.bin", os.O_RDONLY)
        self.shelf = mmap.mmap(-1, len(self.moe) * self.slots * self.stride)  # page aligned
        self.bytes = memoryview(self.shelf)
        self.address = ctypes.addressof(ctypes.c_char.from_buffer(self.shelf))
        self.pool = ThreadPoolExecutor(readers)
        kv, d = s["kv_heads"], s["head_dim"]
        self.keys = np.zeros((s["layers"], kv, length, d), np.float32)
        self.values = np.zeros_like(self.keys)
        inv = 1.0 / s["rope_theta"] ** (np.arange(0, s["rope_dim"], 2, dtype=np.float32) / s["rope_dim"])
        angle = np.arange(length, dtype=np.float32)[:, None] * inv[None]
        self.cos, self.sin = np.cos(angle), np.sin(angle)
        self.place = np.full((len(self.moe), s["experts"]), -1)  # expert -> slot
        self.owner = np.full((len(self.moe), self.slots), -1)  # slot -> expert
        self.used = np.full((len(self.moe), self.slots), -1)  # last token that needed the slot
        self.reset()

    def reset(self) -> None:
        """Start a new text. The experts stay where they are."""
        self.t, self.clock = 0, getattr(self, "clock", 0)
        self.reset_counters()

    def reset_counters(self) -> None:
        self.reads = self.needs = self.tokens = 0
        self.read_seconds = self.seconds = 0.0

    # -- pieces
    def mul(self, name: str, x: np.ndarray) -> np.ndarray:
        w, step = self.a[name], self.a[name + ".step"]
        x, y = np.ascontiguousarray(x, np.float32), np.empty(w.shape[0], np.float32)
        self.k.mul8(w.ctypes.data, _f(step), w.shape[0], w.shape[1], _f(x), _f(y))
        return y

    def norm(self, x: np.ndarray, gain: str) -> np.ndarray:
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + self.s["eps"]) * self.a[gain]

    def mlp(self, name: str, x: np.ndarray) -> np.ndarray:
        g = self.mul(name + ".gate", x)
        return self.mul(name + ".down", g / (1 + np.exp(-g)) * self.mul(name + ".up", x))

    def turn(self, x: np.ndarray) -> np.ndarray:
        r, c, s = self.s["rope_dim"], self.cos[self.t], self.sin[self.t]
        a, b = x[..., : r // 2].copy(), x[..., r // 2 : r].copy()
        x[..., : r // 2], x[..., r // 2 : r] = a * c - b * s, b * c + a * s
        return x

    def attention(self, i: int, x: np.ndarray) -> np.ndarray:
        s, n, d, t = self.s, f"{i}.", self.s["head_dim"], self.t
        h, kv = s["heads"], s["kv_heads"]
        y = self.mul(n + "qkv", x)
        if n + "bias" in self.a:
            y += self.a[n + "bias"]
        wide = 2 * h if s.get("gated") else h
        q, k, v = y[: wide * d], y[wide * d : (wide + kv) * d], y[(wide + kv) * d :]
        if s.get("gated"):
            q, gate = q.reshape(h, 2, d).transpose(1, 0, 2).reshape(2, -1)
        if s["qk_norm"] == "full":
            q, k = self.norm(q, n + "norm_q"), self.norm(k, n + "norm_k")
        q, k = q.reshape(kv, h // kv, d), k.reshape(kv, d)
        if s["qk_norm"] == "head":
            q, k = self.norm(q, n + "norm_q"), self.norm(k, n + "norm_k")
        self.keys[i, :, t], self.values[i, :, t] = self.turn(k), v.reshape(kv, d)
        score = self.turn(q) @ self.keys[i, :, : t + 1].transpose(0, 2, 1) * (s["attn_scale"] or d**-0.5)
        score = np.exp(score - score.max(-1, keepdims=True))
        score /= score.sum(-1, keepdims=True)
        out = (score @ self.values[i, :, : t + 1]).reshape(-1)
        return self.mul(n + "out", out / (1 + np.exp(-gate)) if s.get("gated") else out)

    def route(self, i: int, m: int, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s, n = self.s, f"{i}."
        logits = self.a[n + "router"] @ x
        if s["score"] == "sigmoid":
            score = 1 / (1 + np.exp(-logits))
        elif s["score"] == "softmax":
            score = np.exp(logits - logits.max())
            score /= score.sum()
        else:
            score = logits
        points = (score + self.a[n + "router_bias"] if n + "router_bias" in self.a else score).astype(np.float64)
        price = self.price.get(i, 0.0) if isinstance(self.price, dict) else self.price
        if price:
            lead = points.max() - np.partition(points, -s["top_k"] - 1)[-s["top_k"] - 1]
            points = points - price * lead * (self.place[m] < 0)
        idx = pick_experts(points[None], s["top_k"], s["groups"], s["top_groups"])[0]
        w = score[idx]
        if s["score"] == "softmax_topk":
            w = np.exp(w - w.max())
            w /= w.sum()
        elif s["normalize"]:
            w = w / w.sum()
        return idx, (w * s["scale"]).astype(np.float32)

    def _read(self, m: int, e: int, slot: int) -> None:
        at = (m * self.slots + slot) * self.stride
        view, offset = self.bytes[at : at + self.stride], (m * self.s["experts"] + e) * self.stride
        while len(view):
            got = os.preadv(self.file, [view], offset)
            if got <= 0:
                raise OSError("experts.bin is shorter than expected")
            view, offset = view[got:], offset + got

    def fetch(self, m: int, idx: np.ndarray) -> np.ndarray:
        """Make sure these experts are in RAM and return their addresses. The longest unused ones leave."""
        place, owner, used = self.place[m], self.owner[m], self.used[m]
        here = place[idx] >= 0
        used[place[idx[here]]] = self.clock
        missing = idx[~here]
        if len(missing):
            t0 = time.perf_counter()
            free = np.argpartition(used, len(missing) - 1)[: len(missing)]
            place[owner[free][owner[free] >= 0]] = -1
            place[missing], owner[free], used[free] = free, missing, self.clock
            list(self.pool.map(self._read, [m] * len(missing), missing.tolist(), free.tolist()))
            self.read_seconds += time.perf_counter() - t0
        self.reads += len(missing)
        self.needs += len(idx)
        return self.address + (m * self.slots + place[idx]) * self.stride

    # -- one token
    def step(self, token: int, logits: bool = True) -> np.ndarray | None:
        t0, s = time.perf_counter(), self.s
        if self.t >= self.keys.shape[2]:
            raise ValueError("the text is longer than the space for it, use a larger length")
        x = self.a["embed"][token] * np.repeat(self.a["embed.step"][token], 32) * s["embed_mult"]
        x = x.astype(np.float32)
        for i in range(s["layers"]):
            x = x + self.attention(i, self.norm(x, f"{i}.norm1")) * s["residual_mult"]
            h = self.norm(x, f"{i}.norm2")
            if i in s["dense_layers"]:
                x = x + self.mlp(f"{i}.dense", h) * s["residual_mult"]
                continue
            m = self.moe.index(i)
            idx, share = self.route(i, m, h)
            where = self.fetch(m, idx)
            out, h = np.empty(s["hidden"], np.float32), np.ascontiguousarray(h, np.float32)
            blocks = (ctypes.c_void_p * len(idx))(*where.tolist())
            self.k.experts(blocks, _f(share), len(idx), _f(h), s["hidden"], s["expert_width"], _f(out))
            if f"{i}.shared.gate" in self.a:
                extra = self.mlp(f"{i}.shared", h)
                if f"{i}.shared_gate" in self.a:
                    extra = extra / (1 + np.exp(-(self.a[f"{i}.shared_gate"] @ h)))
                out += extra
            x = x + out * s["residual_mult"]
        self.t += 1
        self.clock += 1
        self.tokens += 1
        y = self.mul("head" if "head" in self.a else "embed", self.norm(x, "norm")) / s["logit_div"] if logits else None
        self.seconds += time.perf_counter() - t0
        return y

    def report(self) -> dict:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2
        return dict(slots=self.slots, price=self.price, tokens=self.tokens, tokens_per_s=self.tokens / self.seconds,
                    miss=self.reads / max(1, self.needs), gb_per_token=self.reads * self.stride / 1e9 / self.tokens,
                    read_share=self.read_seconds / self.seconds, ssd_gb_per_s=self.reads * self.stride / 1e9 / max(1e-9, self.read_seconds),
                    peak_ram_gib=peak)


def score_text(p: Pantry, ids) -> tuple[float, float]:
    """Share of next tokens guessed right, and mean surprise in nats, on given token numbers."""
    p.reset()
    right, nll = 0, 0.0
    for a, b in zip(ids[:-1], ids[1:]):
        y = p.step(int(a)).astype(np.float64)
        right += int(y.argmax()) == int(b)
        nll -= y[int(b)] - y.max() - np.log(np.exp(y - y.max()).sum())
    return right / (len(ids) - 1), nll / (len(ids) - 1)


def write(p: Pantry, ids, limit: int = 200, stop=(), show=None) -> list[int]:
    """Read ``ids`` and continue the text, always with the most likely token."""
    p.reset()
    for i in ids[:-1]:
        p.step(int(i), logits=False)
    out, token = [], int(ids[-1])
    p.reset_counters()
    for _ in range(limit):
        token = int(p.step(token).argmax())
        if token in stop:
            break
        out.append(token)
        if show:
            show(out)
    return out
