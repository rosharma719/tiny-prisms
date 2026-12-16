"""Teacher correctness (against the algorithm's ground truth) versus graph size and loop count.

Executor and codec numbers measure agreement with the teacher. This measures the teachers themselves, natively in
JAX: for each of the 36 census graph networks, graphs of 16 (the eval16 seed), 32 (the eval32 seed) and 64 nodes,
the upstream scorer (clrs.evaluate copy) and the share of graphs whose every output is right, after each of
loops 1..16 (the census read-out is loop 8). Also: whether the decisions have stopped changing by loop 8.

    PYTHONPATH=runs/census/tfstub:runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.codec.teacher_sizes
"""
import json
from pathlib import Path

import numpy as np

ZOO = Path("runs/census/cold-attention")
TRAJ = Path("runs/census/trajectories")
OUT = Path("runs/codec")
SIZES = {16: (128, 910_002), 32: (32, 910_003), 64: (32, 910_064)}
LOOPS = 16
MASKS = ("nmask", "emask", "mask")


def exact(pred, d, outs, n):
    ok = np.ones(len(d[outs[0][0]]), bool)
    for name, kind in outs:
        t, q = d[name], np.asarray(pred[name])
        if kind in MASKS or "mask" in kind:
            good = ((q > .5) == (t > .5)) | (t == -1)
            ok &= good.reshape(len(ok), -1).all(1)
        elif kind == "node":
            ok &= (q[:, :t.shape[1]] == t).reshape(len(ok), -1).all(1)
        else:
            ok &= (q == t).reshape(len(ok), -1).all(1)
    return ok


def main():
    from witness_clrs import generate as G
    from witness_clrs import weights as W
    from witness_clrs.evaluate import predict_loops
    from witness_clrs.scoring import score

    index = json.loads((TRAJ / "index.json").read_text())
    out = OUT / "teacher-sizes.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    for e in index:
        if e["name"] in res:
            continue
        p, cfg = W.load(ZOO / e["name"])
        outs = [tuple(o) for o in e["outputs"]]
        res[e["name"]] = {}
        for n, (num, seed) in SIZES.items():
            d = G.pack(G.sample(e["task"], num, n, seed), n)
            pl = predict_loops(p, cfg, outs, d, loops=LOOPS)
            per = []
            for l in range(LOOPS):
                pred = {name: pl[name][l] for name, _ in outs}
                per.append({"score": score(pred, d, outs), "exact": float(exact(pred, d, outs, n).mean())})
            settled = float(np.mean([np.all(pl[name][7] == pl[name][-1], axis=tuple(range(1, pl[name][7].ndim)))
                                     for name, _ in outs]))
            res[e["name"]][n] = {"per_loop": per, "settled_by_8": settled}
            print(f"{e['name']:40s} n={n:3d} loop8 score {per[7]['score']:.3f} exact {per[7]['exact']:.3f} | "
                  f"loop16 score {per[15]['score']:.3f} exact {per[15]['exact']:.3f} | unchanged 8->16 {settled:.2f}", flush=True)
        out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
