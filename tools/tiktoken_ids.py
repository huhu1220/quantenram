"""Token numbers for models whose tokenizer is a tiktoken file with custom code (Moonlight, Kimi).

    python tools/tiktoken_ids.py <folder with tiktoken.model> ids.npy
    quantenram trace moonshotai/Moonlight-16B-A3B --ids ids.npy

Reads the word list as data. No code from the model repository is run.
"""
import base64
import sys
from pathlib import Path

import numpy as np
import regex

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from quantenram.trace import articles  # noqa: E402

LETTER, SMALL = r"\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}", r"\p{Ll}\p{Lm}\p{Lo}\p{M}"
END = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
PIECES = regex.compile("|".join([
    r"[\p{Han}]+", rf"[^\r\n\p{{L}}\p{{N}}]?[{LETTER}&&[^\p{{Han}}]]*[{SMALL}&&[^\p{{Han}}]]+{END}",
    rf"[^\r\n\p{{L}}\p{{N}}]?[{LETTER}&&[^\p{{Han}}]]+[{SMALL}&&[^\p{{Han}}]]*{END}",
    r"\p{N}{1,3}", r" ?[^\s\p{L}\p{N}]+[\r\n]*", r"\s*[\r\n]+", r"\s+(?!\S)", r"\s+"]), regex.V1)


def encode(text: str, rank: dict[bytes, int]) -> list[int]:
    out = []
    for piece in PIECES.findall(text):
        parts = [bytes([b]) for b in piece.encode()]
        while len(parts) > 1:  # join the pair that comes first in the word list, again and again
            best = min(range(len(parts) - 1), key=lambda i: rank.get(parts[i] + parts[i + 1], 1 << 30))
            if parts[best] + parts[best + 1] not in rank:
                break
            parts[best : best + 2] = [parts[best] + parts[best + 1]]
        out += [rank[p] for p in parts]
    return out


if __name__ == "__main__":
    lines = (Path(sys.argv[1]) / "tiktoken.model").read_text().splitlines()
    rank = {base64.b64decode(a): int(b) for a, b in (line.split() for line in lines if line)}
    word = {v: k for k, v in rank.items()}
    rows = []
    for text in articles():
        ids = encode(text, rank)
        assert b"".join(word[i] for i in ids).decode() == text
        if len(ids) > 768:
            rows.append(ids[:769])
        if len(rows) == 12:
            break
    np.save(sys.argv[2], np.array(rows, np.int64))
    print(np.array(rows).shape, "saved to", sys.argv[2])
