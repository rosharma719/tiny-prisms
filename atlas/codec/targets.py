"""Ground-truth outputs for the evaluation graphs (same seeds as frontier-graphs.npz), so reconstructions can be
scored for recipient correctness, separately from teacher agreement. -> runs/codec/targets.npz {task/split/name}.

    PYTHONPATH=runs/census/tfstub:runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.codec.targets
"""
import json

import numpy as np

from atlas.codec.teacher_sizes import OUT, TRAJ

SPLITS = {"eval16": (16, 128, 910_002), "eval32": (32, 32, 910_003), "eval64": (64, 32, 910_064)}


def main():
    from witness_clrs import generate as G
    index = json.loads((TRAJ / "index.json").read_text())
    arrays = {}
    for task in sorted({e["task"] for e in index}):
        outs = next(e["outputs"] for e in index if e["task"] == task)
        for split, (n, num, seed) in SPLITS.items():
            d = G.pack(G.sample(task, num, n, seed), n)
            for name, _ in outs:
                arrays[f"{task}/{split}/{name}"] = np.asarray(d[name])
        print(task, flush=True)
    np.savez_compressed(OUT / "targets.npz", **arrays)


if __name__ == "__main__":
    main()
