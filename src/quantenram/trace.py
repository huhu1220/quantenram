"""Record which experts a model picks, and store it in a small file."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT = 1


@dataclass
class Trace:
    """Routing decisions of one model on a few documents. Contains numbers only, no text."""

    experts: np.ndarray  # (moe layers, documents, tokens, top_k), strongest first
    shares: np.ndarray  # same shape: share of the routed output, 0..1
    meta: dict

    @property
    def n_experts(self) -> int:
        return self.meta["n_experts"]

    @property
    def top_k(self) -> int:
        return self.meta["top_k"]

    @property
    def expert_params(self) -> int:
        return self.meta["expert_params"]

    @property
    def name(self) -> str:
        return self.meta["model"].split("/")[-1]

    def save(self, path: str | Path) -> None:
        kind = np.uint8 if self.n_experts <= 256 else np.uint16
        np.savez_compressed(path, experts=self.experts.astype(kind), shares=np.round(self.shares * 255).astype(np.uint8),
                            meta=np.frombuffer(json.dumps(self.meta).encode(), np.uint8))

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(f["meta"].tobytes().decode())
            if meta.get("format") != FORMAT:
                raise ValueError(f"{path}: unknown trace format {meta.get('format')!r}")
            return cls(f["experts"].astype(np.int64), f["shares"].astype(np.float32) / 255, meta)


def articles(limit: int | None = None) -> list[str]:
    """Wikipedia articles from the WikiText-2 test split (CC BY-SA). Same order for everyone."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset")
    out, current = [], []
    for line in pq.read_table(path).column("text").to_pylist():
        if re.match(r"^ = [^=].* = \n?$", line) and current:
            out.append("".join(current))
            current = []
        current.append(line)
    out.append("".join(current))
    return out[:limit]


def tokenize(checkpoint, texts: list[str], documents: int, tokens: int) -> np.ndarray:
    """The first ``documents`` texts that are long enough, cut to ``tokens`` + 1."""
    from transformers import AutoTokenizer

    for f in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "vocab.json", "merges.txt"):
        try:
            checkpoint._file(f)
        except Exception:
            pass  # not every model has every file
    tok = AutoTokenizer.from_pretrained(checkpoint.dir, trust_remote_code=False)
    ids = []
    for t in texts:
        i = tok(t).input_ids
        if len(i) > tokens:
            ids.append(i[: tokens + 1])
        if len(ids) == documents:
            return np.array(ids, np.int64)
    raise ValueError(f"only {len(ids)} of {documents} texts have more than {tokens} tokens")


def describe(engine, source: str, ids: np.ndarray, result) -> dict:
    s = engine.spec
    return dict(format=FORMAT, model=source, family=s.family, layers=s.layers, moe_layers=len(s.moe_layers),
                n_experts=s.experts, top_k=s.top_k, expert_params=s.expert_params, documents=int(ids.shape[0]),
                tokens=int(ids.shape[1] - 1), text="wikitext-2-raw-v1/test",
                accuracy=round(float(result.accuracy.mean()), 4), nll=round(float(result.nll.mean()), 4))


def record(source: str, documents: int = 12, tokens: int = 768, ids=None, engine=None, progress=print, **checkpoint_args) -> Trace:
    from .engine import load

    engine = engine or load(source, **checkpoint_args)
    ids = tokenize(engine.w, articles(), documents, tokens) if ids is None else ids
    r = engine.run(ids, progress=progress)[0]
    return Trace(r.experts, r.weights, describe(engine, source, ids, r))
