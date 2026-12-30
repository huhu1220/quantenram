"""Speed, reads and memory of the runner on this computer.

    python tools/benchmark.py <packed model> <token file> --slots 16 40 --prices 0 0.1 0.2 0.4

Every setting runs in its own process, so the memory that is reported belongs to it alone. The text is
a Wikipedia article from the trace set, read token by token, as in a chat. The first ``--warm`` tokens
fill the RAM and do not count.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def one(folder, tokens, slots, price, warm, count):
    import numpy as np

    from quantenram.run import Pantry

    ids = np.load(tokens)
    ids = ids.reshape(-1, ids.shape[-1])[0]
    p = Pantry(folder, slots, price, length=warm + count + 1)
    right = nll = 0
    for t in range(warm + count):
        if t == warm:
            p.reset_counters()
        y = p.step(int(ids[t])).astype(float)
        if t >= warm:
            right += int(y.argmax()) == ids[t + 1]
            nll -= y[ids[t + 1]] - y.max() - np.log(np.exp(y - y.max()).sum())
    return dict(p.report(), accuracy=right / count, nll=nll / count)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("folder")
    a.add_argument("tokens")
    a.add_argument("--slots", type=int, nargs="+", default=[40])
    a.add_argument("--prices", type=float, nargs="+", default=[0, 0.1, 0.2, 0.4])
    a.add_argument("--warm", type=int, default=100)
    a.add_argument("--count", type=int, default=300)
    a.add_argument("--json")
    a.add_argument("--single", action="store_true")
    a = a.parse_args()
    if a.single:
        print(json.dumps(one(a.folder, a.tokens, a.slots[0], a.prices[0], a.warm, a.count)))
        sys.exit()
    rows = []
    for s in a.slots:
        for q in a.prices:
            cmd = [sys.executable, __file__, a.folder, a.tokens, "--single", "--slots", str(s), "--prices", str(q), "--warm", str(a.warm), "--count", str(a.count)]
            r = json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.splitlines()[-1])
            rows.append(r)
            print(f"slots {r['slots']:>3}  price {q:<4}  {r['tokens_per_s']:5.2f} tokens/s  {r['gb_per_token']:.3f} GB per token  "
                  f"{100 * r['miss']:4.1f}% read  {r['peak_ram_gib']:.2f} GiB RAM  right {100 * r['accuracy']:.1f}%  nll {r['nll']:.3f}", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1) + "\n")
