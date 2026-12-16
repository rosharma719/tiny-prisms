"""Training graphs for the codec: 512 graphs of 16 nodes per graph task, from each task's own CLRS
sampler, seeds disjoint from frontier.py's calibration and evaluation splits. Runs in the JAX env:

    PYTHONPATH=runs/census/src/cold-attention:runs/census/tfstub:. runs/census/jax-env/bin/python -m atlas.codec.graphs
"""
import json
from pathlib import Path

import numpy as np

ZOO = Path("runs/census/cold-attention")
TRAJ = Path("runs/census/trajectories")
OUT = Path("runs/codec")
KEYS = ("A", "adj", "pos", "s1", "m")


def main():
    from witness_clrs import data as D
    from witness_clrs import generate as G
    from witness_clrs import weights as W

    index = json.loads((TRAJ / "index.json").read_text())
    arrays = {}
    for task in sorted({e["task"] for e in index}):
        _, cfg = W.load(ZOO / f"census/{task}/seed0")
        d = G.pack(G.sample(task, 512, 16, 920_001), 16)
        x = D.model_inputs(cfg["model"], d, np.arange(512))
        for k in KEYS:
            arrays[f"{task}/train16/{k}"] = np.asarray(x[k], np.float32)
        print(task, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "codec-graphs.npz", **arrays)


if __name__ == "__main__":
    main()
