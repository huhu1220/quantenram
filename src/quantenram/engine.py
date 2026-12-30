"""Run a Mixture-of-Experts model one layer at a time, to watch its routing.

Only one layer is in memory at any moment, so a 33 GB checkpoint can be observed on a
machine with 16 GB of RAM and no GPU. This is a measuring instrument, not a chat engine:
it processes whole documents at once and never generates text.

Supported checkpoints (``model_type`` in config.json):
``olmoe``, ``qwen2_moe``, ``qwen3_moe``, ``granitemoe``, ``bailing_moe`` (Ling), ``deepseek_v3``, ``minicpm5_moe``.
Every family is checked against the reference code in ``transformers`` in ``tests/test_engine.py``
(Ling shares its routing code path with ``deepseek_v3`` and its attention path with the others).
"""
from __future__ import annotations

import json
import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

from .cache import pick_experts


# --------------------------------------------------------------------------- weights on disk
class Checkpoint:
    """Reads single tensors from a sharded safetensors checkpoint.

    ``source`` is a local folder or a Hugging Face model id. With ``stream=True`` shards are
    downloaded when a layer needs them and deleted again afterwards, so the model may also be
    larger than the free disk space. At most ``keep`` shards stay on disk.
    """

    def __init__(self, source: str, cache_dir: str | None = None, stream: bool = False, keep: int = 2):
        self.stream, self.keep = stream, max(1, keep)
        self.remote = None if Path(source).is_dir() else source
        self.dir = Path(source) if self.remote is None else Path(cache_dir or "checkpoints") / source.replace("/", "--")
        self._open: OrderedDict[str, object] = OrderedDict()
        self.config = json.loads(self._file("config.json").read_text())
        try:
            self.map = json.loads(self._file("model.safetensors.index.json").read_text())["weight_map"]
        except Exception:  # small models come in a single file without an index
            with safe_open(self._file("model.safetensors"), "pt") as f:
                self.map = {k: "model.safetensors" for k in f.keys()}

    def _file(self, name: str) -> Path:
        path = self.dir / name
        if path.exists() or self.remote is None:
            return path
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.remote, name, local_dir=self.dir))

    def _handle(self, name: str):
        shard = self.map[name]
        if shard in self._open:
            self._open.move_to_end(shard)
            return self._open[shard]
        if self.stream and self.remote:
            while len(self._open) >= self.keep:
                old, _ = self._open.popitem(last=False)
                (self.dir / old).unlink(missing_ok=True)
        self._open[shard] = safe_open(self._file(shard), "pt")
        return self._open[shard]

    def __contains__(self, name: str) -> bool:
        return name in self.map

    def get(self, name: str, index: int | None = None) -> torch.Tensor:
        """One tensor as float32. ``index`` reads a single row of the first dimension."""
        f = self._handle(name)
        t = f.get_tensor(name) if index is None else f.get_slice(name)[index : index + 1][0]
        return t.float()

    def maybe(self, name: str) -> torch.Tensor | None:
        return self.get(name) if name in self.map else None


# --------------------------------------------------------------------------- model description
@dataclass
class Spec:
    """Everything that differs between the supported model families."""

    family: str
    layers: int
    hidden: int
    heads: int
    kv_heads: int
    head_dim: int
    rope_dim: int
    rope_theta: float
    eps: float
    experts: int
    top_k: int
    expert_width: int
    dense_layers: tuple[int, ...] = ()
    embed: str = "model.embed_tokens.weight"
    qk_norm: str | None = None  # None, "head" (per head) or "full" (whole projection)
    fused_qkv: bool = False
    gated: bool = False  # the query matrix also makes a gate for the output of the attention
    mla: dict | None = None
    score: str = "softmax"  # softmax, softmax_topk (only over the chosen ones), sigmoid
    normalize: bool = False
    scale: float = 1.0
    groups: int = 1
    top_groups: int = 1
    embed_mult: float = 1.0
    residual_mult: float = 1.0
    attn_scale: float | None = None
    logit_div: float = 1.0
    clip_qkv: float | None = None
    names: dict = field(default_factory=dict)

    @property
    def moe_layers(self) -> list[int]:
        return [i for i in range(self.layers) if i not in self.dense_layers]

    @property
    def expert_params(self) -> int:
        return 3 * self.hidden * self.expert_width


def read_spec(cfg: dict) -> Spec:
    t = cfg["model_type"]
    heads = cfg["num_attention_heads"]
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
    rope = cfg.get("rope_parameters") or {}
    scaling = cfg.get("rope_scaling") or (rope if rope.get("rope_type", "default") != "default" else None)
    if scaling and (scaling.get("rope_type") or scaling.get("type")) not in (None, "default"):
        raise NotImplementedError(f"scaled rotary embeddings are not supported yet: {scaling}")
    base = dict(
        family=t, layers=cfg["num_hidden_layers"], hidden=cfg["hidden_size"], heads=heads,
        kv_heads=cfg.get("num_key_value_heads") or heads, head_dim=head_dim, rope_dim=head_dim,
        rope_theta=cfg.get("rope_theta") or rope.get("rope_theta", 10000.0),
        eps=cfg.get("rms_norm_eps", 1e-5 if t == "olmoe" else 1e-6),  # some files leave out the default
    )
    k = cfg["num_experts_per_tok"]
    n = next((cfg[key] for key in ("num_experts", "num_local_experts", "n_routed_experts") if cfg.get(key)), None)
    if t == "olmoe":
        return Spec(**base, experts=n, top_k=k, expert_width=cfg["intermediate_size"], qk_norm="full",
                    normalize=cfg.get("norm_topk_prob", False), clip_qkv=cfg.get("clip_qkv"))
    if t in ("qwen2_moe", "qwen3_moe"):
        step, only = cfg.get("decoder_sparse_step", 1), cfg.get("mlp_only_layers") or []
        dense = tuple(i for i in range(base["layers"]) if i in only or (i + 1) % step)
        return Spec(**base, experts=n, top_k=k, expert_width=cfg["moe_intermediate_size"],
                    dense_layers=dense, qk_norm="head" if t == "qwen3_moe" else None, normalize=cfg.get("norm_topk_prob", False))
    if t == "granitemoe":
        return Spec(**base, experts=n, top_k=k, expert_width=cfg["intermediate_size"],
                    score="softmax_topk", embed_mult=cfg["embedding_multiplier"], residual_mult=cfg["residual_multiplier"],
                    attn_scale=cfg["attention_multiplier"], logit_div=cfg["logits_scaling"])
    if t in ("bailing_moe", "bailing_moe_v2"):
        base["rope_dim"] = int(head_dim * cfg.get("partial_rotary_factor", 1.0))
        return Spec(**base, experts=n, top_k=k, expert_width=cfg["moe_intermediate_size"],
                    dense_layers=tuple(range(cfg.get("first_k_dense_replace", 0))), embed="model.word_embeddings.weight",
                    qk_norm="head" if cfg.get("use_qk_norm") else None, fused_qkv=True, score="sigmoid", normalize=True,
                    scale=cfg["routed_scaling_factor"], groups=cfg["n_group"], top_groups=cfg["topk_group"])
    if t == "minicpm5_moe":
        return Spec(**base, experts=n, top_k=k, expert_width=cfg["moe_intermediate_size"], gated=True,
                    dense_layers=tuple(range(cfg.get("first_k_dense_replace", 1))), score="sigmoid", normalize=cfg.get("norm_topk_prob", True),
                    scale=cfg["routed_scaling_factor"], groups=cfg.get("n_group", 1), top_groups=cfg.get("topk_group", 1))
    if t == "deepseek_v3":
        mla = {n: cfg[n] for n in ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")}
        mla["interleave"] = cfg.get("rope_interleave", True)
        base["rope_dim"] = base["head_dim"] = cfg["qk_rope_head_dim"]
        return Spec(**base, experts=n, top_k=k, expert_width=cfg["moe_intermediate_size"],
                    dense_layers=tuple(range(cfg.get("first_k_dense_replace", 0))), mla=mla, score="sigmoid",
                    normalize=cfg.get("norm_topk_prob", True), scale=cfg["routed_scaling_factor"], groups=cfg["n_group"],
                    top_groups=cfg["topk_group"])
    raise NotImplementedError(f"model_type {t!r} is not supported yet, see CONTRIBUTING.md")


# --------------------------------------------------------------------------- building blocks
def rms_norm(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * gain


class Rotary:
    def __init__(self, dim: int, theta: float, length: int):
        inv = 1.0 / theta ** (torch.arange(0, dim, 2).float() / dim)
        angle = torch.arange(length).float()[:, None] * inv[None]
        self.dim, self.cos, self.sin = dim, angle.cos(), angle.sin()

    def __call__(self, x: torch.Tensor, interleave: bool = False) -> torch.Tensor:
        """x: (..., length, head_dim). Only the first ``dim`` channels are rotated."""
        r, rest = x[..., : self.dim], x[..., self.dim :]
        a, b = (r[..., 0::2], r[..., 1::2]) if interleave else r.chunk(2, -1)
        return torch.cat([a * self.cos - b * self.sin, b * self.cos + a * self.sin, rest], -1)


def coarse(w: torch.Tensor, bits: float | None, group: int = 32) -> torch.Tensor:
    """Round to ``bits`` bits with one minimum and one step per ``group`` neighbouring numbers."""
    if not bits:
        return w
    a = w.reshape(-1, group)
    low = a.amin(1, keepdim=True)
    step = (a.amax(1, keepdim=True) - low).clamp_min(1e-12) / (2**bits - 1)
    return (torch.round((a - low) / step) * step + low).view_as(w)


# --------------------------------------------------------------------------- the engine
@dataclass
class Result:
    """What one pass over the documents produced."""

    experts: np.ndarray  # (moe layers, documents, tokens, top_k), strongest first
    weights: np.ndarray  # same shape, share of the routed output, sums to 1
    accuracy: np.ndarray  # per document: share of next tokens guessed right
    nll: np.ndarray  # per document: mean surprise in nats
    policy: object | None = None


class Engine:
    def __init__(self, checkpoint: Checkpoint):
        self.w = checkpoint
        self.spec = read_spec(checkpoint.config)

    # -- pieces of one layer
    def _mlp(self, x: torch.Tensor, prefix: str) -> torch.Tensor:
        g = self.w.get
        return F.linear(F.silu(F.linear(x, g(prefix + "gate_proj.weight"))) * F.linear(x, g(prefix + "up_proj.weight")),
                        g(prefix + "down_proj.weight"))

    def _expert_weights(self, layer: int, e: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The three matrices of one expert: gate, up, down."""
        p, g = f"model.layers.{layer}.", self.w.get
        if self.spec.family == "granitemoe":
            gate, up = g(p + "block_sparse_moe.input_linear.weight", e).chunk(2, 0)
            return gate, up, g(p + "block_sparse_moe.output_linear.weight", e)
        return tuple(g(f"{p}mlp.experts.{e}.{n}_proj.weight") for n in ("gate", "up", "down"))

    def _attention(self, layer: int, streams: list[torch.Tensor], rope: Rotary) -> list[torch.Tensor]:
        s, g, mb = self.spec, self.w.get, self.w.maybe
        a = f"model.layers.{layer}." + ("attention." if s.fused_qkv else "self_attn.")
        n, length = streams[0].shape[:2]
        if s.mla:
            return self._latent_attention(a, streams, rope)
        if s.fused_qkv:
            fused, out = g(a + "query_key_value.weight"), g(a + "dense.weight")
            nq, nk = g(a + "query_layernorm.weight"), g(a + "key_layernorm.weight")
            sizes = [s.heads * s.head_dim, s.kv_heads * s.head_dim, s.kv_heads * s.head_dim]
        else:
            first = "q_gate" if a + "q_gate_proj.weight" in self.w else "q"
            wq, wk, wv = ((g(f"{a}{c}_proj.weight"), mb(f"{a}{c}_proj.bias")) for c in (first, "k", "v"))
            out = g(a + "o_proj.weight")
            nq, nk = (g(a + "q_norm.weight"), g(a + "k_norm.weight")) if s.qk_norm else (None, None)
        result = []
        for x in streams:
            q, k, v = F.linear(x, fused).split(sizes, -1) if s.fused_qkv else (F.linear(x, *wq), F.linear(x, *wk), F.linear(x, *wv))
            if s.gated:
                q, gate = (t.reshape(n, length, -1) for t in q.view(n, length, s.heads, -1).chunk(2, -1))
            if s.qk_norm == "full":
                q, k = rms_norm(q, nq, s.eps), rms_norm(k, nk, s.eps)
            if s.clip_qkv:
                q, k, v = (t.clamp(-s.clip_qkv, s.clip_qkv) for t in (q, k, v))
            q, k, v = (t.view(n, length, -1, s.head_dim).transpose(1, 2) for t in (q, k, v))
            if s.qk_norm == "head":
                q, k = rms_norm(q, nq, s.eps), rms_norm(k, nk, s.eps)
            q, k = rope(q), rope(k)
            rep = s.heads // s.kv_heads
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=s.attn_scale).transpose(1, 2).reshape(n, length, -1)
            result.append(F.linear(y * torch.sigmoid(gate) if s.gated else y, out))
        return result

    def _latent_attention(self, a: str, streams: list[torch.Tensor], rope: Rotary) -> list[torch.Tensor]:
        s, m, g = self.spec, self.spec.mla, self.w.get
        n, length = streams[0].shape[:2]
        head = m["qk_nope_head_dim"] + m["qk_rope_head_dim"]
        result = []
        for x in streams:
            if m["q_lora_rank"]:
                q = F.linear(rms_norm(F.linear(x, g(a + "q_a_proj.weight")), g(a + "q_a_layernorm.weight"), 1e-6), g(a + "q_b_proj.weight"))
            else:
                q = F.linear(x, g(a + "q_proj.weight"))
            q = q.view(n, length, s.heads, head).transpose(1, 2)
            kv, k_rot = F.linear(x, g(a + "kv_a_proj_with_mqa.weight")).split([m["kv_lora_rank"], m["qk_rope_head_dim"]], -1)
            kv = F.linear(rms_norm(kv, g(a + "kv_a_layernorm.weight"), 1e-6), g(a + "kv_b_proj.weight"))
            k, v = kv.view(n, length, s.heads, -1).transpose(1, 2).split([m["qk_nope_head_dim"], m["v_head_dim"]], -1)
            k_rot = rope(k_rot[:, None], m["interleave"]).expand(-1, s.heads, -1, -1)
            q = torch.cat([q[..., : m["qk_nope_head_dim"]], rope(q[..., m["qk_nope_head_dim"] :], m["interleave"])], -1)
            y = F.scaled_dot_product_attention(q, torch.cat([k, k_rot], -1), v, is_causal=True)
            result.append(F.linear(y.transpose(1, 2).reshape(n, length, -1), g(a + "o_proj.weight")))
        return result

    def _shared(self, layer: int, x: torch.Tensor) -> torch.Tensor | float:
        p = f"model.layers.{layer}.mlp."
        if self.spec.family == "qwen2_moe":
            return torch.sigmoid(F.linear(x, self.w.get(p + "shared_expert_gate.weight"))) * self._mlp(x, p + "shared_expert.")
        return self._mlp(x, p + "shared_experts.") if p + "shared_experts.up_proj.weight" in self.w else 0.0

    def _route(self, layer: int, x: torch.Tensor, policy) -> tuple[torch.Tensor, torch.Tensor]:
        """Chosen experts and their output weights for every token, strongest first."""
        s, p = self.spec, f"model.layers.{layer}."
        gate = "block_sparse_moe.router.layer.weight" if s.family == "granitemoe" else "mlp.gate.weight"
        logits = F.linear(x, self.w.get(p + gate))
        score = torch.sigmoid(logits) if s.score == "sigmoid" else torch.softmax(logits, -1) if s.score == "softmax" else logits
        points = score
        for bias in ("mlp.gate.expert_bias", "mlp.gate.e_score_correction_bias"):
            if p + bias in self.w:
                points = score + self.w.get(p + bias)
        points = points.double().numpy()
        rule = (s.top_k, s.groups, s.top_groups)
        idx = pick_experts(points, *rule) if policy is None else policy.choose(layer, points, *rule)
        idx = torch.from_numpy(np.ascontiguousarray(idx).astype(np.int64))
        there = idx >= 0  # a policy may leave places empty (-1), the others then share the weight
        w = score.gather(1, idx.clamp_min(0))
        if s.score == "softmax_topk":
            w = torch.softmax(w.masked_fill(~there, -torch.inf), -1)
        elif s.normalize:
            w = w * there / (w * there).sum(-1, keepdim=True)
        else:
            w = w * there
        order = w.argsort(-1, descending=True)
        return idx.gather(1, order), w.gather(1, order) * s.scale

    # -- one pass
    @torch.no_grad()
    def run(self, ids, policies=(None,), last_logits: bool = False, progress=print) -> list[Result]:
        """Process documents ``ids`` (documents, tokens + 1). Several policies share one read of the weights.

        A policy is ``None`` (the unchanged model) or an object with
        ``choose(layer, points, top_k, groups, top_groups) -> (tokens, k)`` and optionally ``bits``,
        the precision of the experts. A chosen expert of -1 means: leave this place empty.
        """
        ids = torch.as_tensor(np.asarray(ids), dtype=torch.long)
        s, w = self.spec, self.w
        docs, length = ids.shape[0], ids.shape[1] - 1
        rope = Rotary(s.rope_dim, s.rope_theta, length)
        start = F.embedding(ids[:, :length], w.get(s.embed)) * s.embed_mult
        streams = [start.clone() for _ in policies]
        shape = (len(s.moe_layers), docs, length, s.top_k)
        picked = [np.zeros(shape, np.uint16) for _ in policies]
        shares = [np.zeros(shape, np.float32) for _ in policies]
        bits = [getattr(p, "bits", None) for p in policies]
        t0 = time.time()
        for layer in range(s.layers):
            p = f"model.layers.{layer}."
            n1, n2 = w.get(p + "input_layernorm.weight"), w.get(p + "post_attention_layernorm.weight")
            att = self._attention(layer, [rms_norm(x, n1, s.eps) for x in streams], rope)
            streams = [x + y * s.residual_mult for x, y in zip(streams, att)]
            normed = [rms_norm(x, n2, s.eps) for x in streams]
            if layer in s.dense_layers:
                streams = [x + self._mlp(h, p + "mlp.") * s.residual_mult for x, h in zip(streams, normed)]
                continue
            flat = [h.reshape(-1, s.hidden) for h in normed]
            routes = [self._route(layer, h, pol) for h, pol in zip(flat, policies)]
            out = [torch.zeros_like(h) for h in flat]
            for e in range(s.experts):
                hits = [(idx == e).nonzero(as_tuple=True) for idx, _ in routes]
                if not any(len(r) for r, _ in hits):
                    continue
                raw = self._expert_weights(layer, e)
                for b in sorted(set(bits), key=str):
                    who = [i for i in range(len(flat)) if bits[i] == b and len(hits[i][0])]
                    if not who:
                        continue
                    gate, up, down = (coarse(t, b) for t in raw)
                    x = torch.cat([flat[i][hits[i][0]] for i in who])
                    y = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
                    for i, part in zip(who, y.split([len(hits[i][0]) for i in who])):
                        r, c = hits[i]
                        out[i].index_add_(0, r, part * routes[i][1][r, c][:, None])
            m = s.moe_layers.index(layer)
            for i, (idx, weight) in enumerate(routes):
                k = idx.shape[1]  # a policy may use fewer experts than the model was built for
                picked[i][m, ..., :k] = idx.view(docs, length, k).numpy()
                shares[i][m, ..., :k] = (weight / weight.sum(-1, keepdim=True)).view(docs, length, k).numpy()
            streams = [x + (o.view_as(x) + self._shared(layer, h)) * s.residual_mult for x, o, h in zip(streams, out, normed)]
            if progress:
                progress(f"layer {layer + 1}/{s.layers}  {time.time() - t0:.0f}s")
        gain = w.get("model.norm.weight")
        head = w.maybe("lm_head.weight")
        head = w.get(s.embed) if head is None else head
        results = []
        for i, (x, pol) in enumerate(zip(streams, policies)):
            acc, nll = np.zeros(docs), np.zeros(docs)
            for d in range(docs):
                logits = F.linear(rms_norm(x[d], gain, s.eps), head) / s.logit_div
                acc[d] = (logits.argmax(-1) == ids[d, 1:]).float().mean()
                nll[d] = F.cross_entropy(logits, ids[d, 1:])
            r = Result(picked[i], shares[i], acc, nll, pol)
            if last_logits:
                r.logits = logits.numpy()
            results.append(r)
        return results


def load(source: str, **kw) -> Engine:
    """``source``: local folder or Hugging Face id, e.g. ``allenai/OLMoE-1B-7B-0924``."""
    return Engine(Checkpoint(source, **kw))


def threads(n: int | None = None) -> None:
    torch.set_num_threads(n or os.cpu_count() or 1)
