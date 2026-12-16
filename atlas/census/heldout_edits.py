"""Gate 1 on edit families no candidate trained on: does shift training transfer beyond shifts?

Shift training (runpod-results.md) adds row shifts at loops 1 and 2 to the loss. Its matched natural control
trains on natural runs for the same compute. This scores both, with the teacher and persistence controls, on:
- delete@t: one node's row of the pair state set to zero, after loop t (1, 2);
- negate@t: one node's column multiplied by -1, after loop t (1, 2);
- shift@3, swap@3: the familiar families one loop later than any training edit.
Scoring is evaluate()'s: decisions that the edit changes and that also differ from what the edited state reads
directly ("recomputed"), compared with the teacher's continuation from the same edited state.

    python -m atlas.census.heldout_edits CHECKPOINT... --count 1024 --out OUT.json
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .simulator import LOOPS, Graphs, build, load_teacher, pointer_logits, run, teacher_run

FAMILIES = ("delete@1", "delete@2", "negate@1", "negate@2", "shift@3", "swap@3")


def edit(z, rng, kind):
    z = z.clone()
    n = z.shape[-1]
    for i in range(z.shape[0]):
        if kind == "delete":
            z[i, :, int(rng.integers(n))] = 0
        elif kind == "negate":
            u = int(rng.integers(n))
            z[i, :, :, u] = -z[i, :, :, u]
        elif kind == "shift":
            u = int(rng.integers(n))
            z[i, :, u] = torch.roll(z[i, :, u], -1, dims=-1)
        else:
            u, v = (int(k) for k in rng.choice(n, 2, replace=False))
            z[i, :, [u, v]] = z[i, :, [v, u]]
    return z


@torch.no_grad()
def score(model, data, split, count, batch, mode):
    head, blk = data.head, data.blk
    out = {key: {"changed": 0, "changed_right": 0, "recomputed": 0, "recomputed_right": 0} for key in FAMILIES}
    rng = np.random.default_rng(11)
    for begin in range(0, count, batch):
        idx = torch.arange(begin, min(begin + batch, count))
        x = data.batch(split, idx)
        m, real = x["m"], x["m"] > 0
        Z, dec = teacher_run(head, blk, x)
        for key, e in out.items():
            kind, at = key.split("@")[0], int(key.split("@")[1])
            start = edit(Z[:, at], rng, kind)
            _, dect = teacher_run(head, blk, x, loops=LOOPS - at, start=start)
            if mode == "persistence":
                final = start
            elif mode == "teacher":
                final = teacher_run(head, blk, x, loops=LOOPS - at, start=start)[0][:, -1]
            else:
                _, mem = run(model, Z[:, 0], m, loops=at, forced=Z[:, 1:])
                cont, _ = run(model, start, m, loops=LOOPS - at, mem=mem)
                final = cont[:, -1]
            got, want = pointer_logits(head, final, m).argmax(-1), dect[:, -1]
            copied = pointer_logits(head, start, m).argmax(-1)
            changed = (want != dec[:, -1]) & real
            recomputed = changed & (want != copied)
            e["changed"] += int(changed.sum())
            e["changed_right"] += int(((got == want) & changed).sum())
            e["recomputed"] += int(recomputed.sum())
            e["recomputed_right"] += int(((got == want) & recomputed).sum())
    for e in out.values():
        r, k = e["recomputed"], e["recomputed_right"]
        e["recomputed_accuracy"] = k / max(1, r)
        e["wilson95"] = wilson(k, r)
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="*")
    parser.add_argument("--split", default="test")
    parser.add_argument("--count", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    data = Graphs(*load_teacher(), args.device)
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    jobs = [("teacher", None), ("persistence", None)] + [(p.stem, p) for p in args.checkpoints]
    for name, path in jobs:
        if name in results:
            continue
        t0 = perf_counter()
        model, mode = None, name
        if path is not None:
            model = build(path.stem.split("-seed")[0]).to(args.device).eval()
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            mode = "model"
        results[name] = score(model, data, args.split, args.count, args.batch, mode)
        results[name]["seconds"] = perf_counter() - t0
        args.out.write_text(json.dumps(results, indent=1))
        print(name, {k: round(v["recomputed_accuracy"], 3) for k, v in results[name].items() if k != "seconds"},
              f"{results[name]['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
