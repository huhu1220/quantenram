"""Turn a checkpoint into a pantry: one file with all experts, one small file with everything else.

    experts.bin   every expert in one piece, 4 bits per number, ready to be read with a single request
    rest.bin      attention, routers, shared experts and the output layer, 8 bits per number
    pantry.json   where everything lies

Needs PyTorch. Running the result (run.py) does not.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .engine import Engine, load

GROUP, PAGE = 32, 4096


def four_bits(w: torch.Tensor) -> bytes:
    a = w.contiguous().view(w.shape[0], -1, GROUP)
    low = a.amin(-1).half()
    step = ((a.amax(-1) - low.float()) / 15).clamp_min(1e-7).half()
    q = ((a - low.float()[..., None]) / step.float()[..., None]).round_().clamp_(0, 15).to(torch.uint8)
    return step.numpy().tobytes() + low.numpy().tobytes() + (q[..., :16] | q[..., 16:] << 4).numpy().tobytes()


def eight_bits(w: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    a = w.contiguous().view(w.shape[0], -1, GROUP)
    step = (a.abs().amax(-1) / 127).clamp_min(1e-12)
    return (a / step[..., None]).round_().to(torch.int8).view(w.shape).numpy(), step.numpy()


class _Writer:
    def __init__(self, path: Path):
        self.f, self.table, self.at = open(path, "wb"), {}, 0

    def add(self, name: str, a: np.ndarray) -> None:
        self.f.write(b"\0" * (-self.at % 64))
        self.at += -self.at % 64
        self.table[name] = [self.at, str(a.dtype), list(a.shape)]
        self.f.write(np.ascontiguousarray(a).tobytes())
        self.at += a.nbytes

    def matrix(self, name: str, w: torch.Tensor) -> None:
        if w.shape[1] % 256:
            raise ValueError(f"{name}: width {w.shape[1]} is not a multiple of 256")
        q, step = eight_bits(w)
        self.add(name, q)
        self.add(name + ".step", step)

    def vector(self, name: str, w: torch.Tensor | None) -> None:
        if w is not None:
            self.add(name, w.numpy())


@torch.no_grad()
def pack(source: str | Engine, folder: str | Path, progress=print, **checkpoint_args) -> Path:
    e = source if isinstance(source, Engine) else load(source, **checkpoint_args)
    s, g, mb, out = e.spec, e.w.get, e.w.maybe, Path(folder)
    if s.mla or s.clip_qkv:
        raise NotImplementedError(f"the runner cannot do the attention of {s.family} yet (tracing works)")
    out.mkdir(parents=True, exist_ok=True)
    rest, t0 = _Writer(out / "rest.bin"), time.time()
    rest.matrix("embed", g(s.embed))
    head = mb("lm_head.weight")
    if head is not None:
        rest.matrix("head", head)
    rest.vector("norm", g("model.norm.weight"))
    size = 3 * (s.hidden * s.expert_width) * 5 // 8
    stride = size + -size % PAGE
    with open(out / "experts.bin", "wb") as f:
        for layer in range(s.layers):
            p, n = f"model.layers.{layer}.", f"{layer}."
            rest.vector(n + "norm1", g(p + "input_layernorm.weight"))
            rest.vector(n + "norm2", g(p + "post_attention_layernorm.weight"))
            a = p + ("attention." if s.fused_qkv else "self_attn.")
            if s.fused_qkv:
                rest.matrix(n + "qkv", g(a + "query_key_value.weight"))
                rest.matrix(n + "out", g(a + "dense.weight"))
            else:
                first = "q_gate" if a + "q_gate_proj.weight" in e.w else "q"
                rest.matrix(n + "qkv", torch.cat([g(f"{a}{c}_proj.weight") for c in (first, "k", "v")]))
                rest.matrix(n + "out", g(a + "o_proj.weight"))
                if f"{a}q_proj.bias" in e.w:
                    rest.vector(n + "bias", torch.cat([g(f"{a}{c}_proj.bias") for c in "qkv"]))
            if s.qk_norm:
                rest.vector(n + "norm_q", g(a + ("query_layernorm.weight" if s.fused_qkv else "q_norm.weight")))
                rest.vector(n + "norm_k", g(a + ("key_layernorm.weight" if s.fused_qkv else "k_norm.weight")))
            mlp = {"dense": p + "mlp."} if layer in s.dense_layers else {"shared": p + "mlp.shared_experts.", "shared2": p + "mlp.shared_expert."}
            for key, m in mlp.items():
                if m + "up_proj.weight" in e.w:
                    for c in ("gate", "up", "down"):
                        rest.matrix(f"{n}{key[:6]}.{c}", g(f"{m}{c}_proj.weight"))
            rest.vector(n + "shared_gate", mb(p + "mlp.shared_expert_gate.weight"))
            if layer in s.dense_layers:
                continue
            rest.vector(n + "router", g(p + ("block_sparse_moe.router.layer.weight" if s.family == "granitemoe" else "mlp.gate.weight")))
            for bias in ("mlp.gate.expert_bias", "mlp.gate.e_score_correction_bias"):
                rest.vector(n + "router_bias", mb(p + bias))
            for x in range(s.experts):
                block = b"".join(four_bits(w) for w in e._expert_weights(layer, x))
                f.write(block + b"\0" * (stride - len(block)))
            if progress:
                progress(f"layer {layer + 1}/{s.layers}  {time.time() - t0:.0f}s")
    rest.f.close()
    spec = {k: v for k, v in asdict(s).items() if k not in ("names", "mla", "embed")}
    (out / "pantry.json").write_text(json.dumps(dict(format=1, spec=spec, expert_bytes=size, stride=stride, table=rest.table)))
    for name in ("tokenizer.json", "tokenizer_config.json"):
        try:
            (out / name).write_bytes(e.w._file(name).read_bytes())
        except Exception:
            pass
    return out
