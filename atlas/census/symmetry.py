"""Exact hidden-unit symmetries of the Cold Attention census block, verified by running the network.

Read off the block's code (witness_clrs/model.py, census_loop and mlp_update):
- mlp: the 312 MLP units (gelu is elementwise): f1 columns, bf1, f2 rows.
- witness: the best-witness channels (second half of the test channels), each with its own threshold th_t:
  a and b columns, ba and bb, th_t, and o rows.
- count: the count channels come in (more, same) pairs (2i, 2i+1); pairs move together, never split.
- residual: the 128 pair-state channels. norm() has no per-channel gain, so a joint permutation of every
  residual axis (embedding outputs, a, b, g, f1 inputs, g, o, f2 outputs, gate and read-out vectors) is exact.

"broken" is the negative control: it permutes a's test channels without moving o's rows, which should
change predictions; if it did not, the check could not tell a symmetry from a no-op.

A view counts as verified only if its predictions after every loop equal the stored reference predictions.
Runs in the JAX environment with the upstream package on the path:

    PYTHONPATH=runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.census.symmetry [val|test] [filter]
"""

import json
import sys
from pathlib import Path

import numpy as np

ZOO = Path("runs/census/cold-attention")
DATA = Path("runs/census/clrs-data")
OUT = Path("runs/census/symmetry-check.json")  # suffixed with the split
KINDS = ("mlp", "witness", "count", "residual", "all", "broken")


def permute(flat, kind, rng):
    """A permuted copy of a census model's flat JAX parameters ('blk/a', 'in30/e2', ...)."""
    p = {k: np.array(v) for k, v in flat.items()}
    D, M, h = p["blk/a"].shape[0], p["blk/f1"].shape[1], p["blk/th_t"].shape[0]
    if kind in ("mlp", "all"):
        q = rng.permutation(M)
        p["blk/f1"], p["blk/bf1"], p["blk/f2"] = p["blk/f1"][:, q], p["blk/bf1"][q], p["blk/f2"][q]
    tests = np.arange(D)
    if kind == "broken":
        p["blk/a"] = p["blk/a"][:, rng.permutation(D)]
        return p
    if kind in ("witness", "all"):
        tests[h:] = h + rng.permutation(D - h)
        p["blk/th_t"] = p["blk/th_t"][tests[h:] - h]
    if kind in ("count", "all"):
        pairs = rng.permutation(h // 2)
        tests[:h] = np.stack([2 * pairs, 2 * pairs + 1], 1).ravel()
    for k in ("blk/a", "blk/b"):
        p[k] = p[k][:, tests]
    for k in ("blk/ba", "blk/bb"):
        p[k] = p[k][tests]
    p["blk/o"] = p["blk/o"][tests]
    if kind in ("residual", "all"):
        r = rng.permutation(D)
        for k in ("blk/a", "blk/b", "blk/f1"):
            p[k] = p[k][r]
        p["blk/g"] = p["blk/g"][r][:, r]
        p["blk/o"], p["blk/f2"] = p["blk/o"][:, r], p["blk/f2"][:, r]
        for k in ("blk/bg", "blk/bo", "blk/bf2"):
            p[k] = p[k][r]
        for k, v in p.items():
            if k.startswith("blk/"):
                continue
            # Every other D-wide axis is residual: embedding outputs and read-out vectors.
            for axis, size in enumerate(v.shape):
                if size == D:
                    p[k] = np.take(p[k], r, axis=axis)
    return p


def main():
    from safetensors.numpy import load_file
    from witness_clrs import data as D
    from witness_clrs import evaluate as E
    from witness_clrs import weights as W

    rng = np.random.default_rng(310)
    folders = sorted((ZOO / "census").glob("*/seed*"))
    split = sys.argv[1] if len(sys.argv) > 1 else "val"  # val: 16-item graphs; test: 64 items, 64x the witness cost
    if len(sys.argv) > 2:
        folders = [f for f in folders if sys.argv[2] in str(f)]
    out = OUT.with_name(f"symmetry-check-{split}.json")
    report = []
    for folder in folders:
        _, cfg = W.load(folder)
        assert not cfg["model"].get("bilinear_tests") and cfg["model"].get("read", {}).get("rule", "fixed") == "fixed"
        outs = [(o["name"], o["kind"]) for o in cfg["outputs"]]
        ref = np.load(folder / "reference_predictions.npz")
        d = D.load_split(DATA / cfg["task"] / f"{split}.npz")
        flat = load_file(folder / "model.safetensors")
        row = {"name": cfg["name"]}
        for kind in KINDS:
            params = W.unflatten(permute(flat, kind, rng))
            per = E.predict_loops(params, cfg["model"], outs, d, 16, cfg["train"].get("eval_batch", 16))
            entries = sum(int(per[n].size) for n, _ in outs)
            differ = sum(int((per[n] != ref[f"{split}/per_loop/{n}"]).sum()) for n, _ in outs)
            row[kind] = {"entries": entries, "differ": differ}
        report.append(row)
        print(json.dumps(row), flush=True)
        out.write_text(json.dumps(report, indent=1))
    exact = {k: sum(r[k]["differ"] == 0 for r in report) for k in KINDS}
    print(json.dumps({"models": len(report), "exact": exact}), flush=True)


if __name__ == "__main__":
    main()
