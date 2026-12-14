"""Gate 1 data: BFS graphs for qualifying simulators of one census network, and JAX reference trajectories.

Only the model inputs are stored; atlas/census/simulator.py regenerates the teacher's trajectories with an
exact PyTorch port of the census block, checked here against the upstream JAX forward pass.

Splits: train (fresh 16-node BFS graphs, CLRS sampler), val and test (16 nodes, separate seeds), and size
(the official CLRS-30 BFS test split: 32 graphs of 64 nodes). The check set holds the upstream teacher's
pair states after the embedding and every loop, and its pointer decisions, for the first graphs of val and size.

    PYTHONPATH=runs/census/tfstub:runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.census.simulator_data
"""

import json
from pathlib import Path

import numpy as np

ZOO = Path("runs/census/cold-attention")
TEACHER = "census/bfs/seed0"
OUT = Path("runs/census/simulator")
NODES = 16
SPLITS = {"train": (16_000, 650_001), "val": (512, 650_002), "test": (1_024, 650_003)}
CHECK = {"val": 32, "size": 4}
LOOPS = 8
KEYS = ("A", "adj", "pos", "s1", "m")


def main():
    import jax
    import jax.numpy as jnp
    from witness_clrs import data as D
    from witness_clrs import generate as G
    from witness_clrs import model as M
    from witness_clrs import weights as W

    OUT.mkdir(parents=True, exist_ok=True)
    p, cfg = W.load(ZOO / TEACHER)
    raw = {split: G.pack(G.sample("bfs", num, NODES, seed), NODES) for split, (num, seed) in SPLITS.items()}
    raw["size"] = G.make("bfs", "test")[0]
    arrays, counts = {}, {}
    for split, d in raw.items():
        x = D.model_inputs(cfg["model"], d, np.arange(len(d["n"])))
        for k in KEYS:
            arrays[f"{split}/{k}"] = np.asarray(x[k], np.float32)
        arrays[f"{split}/gold"] = np.asarray(d["pi"])
        counts[split] = [int(v) for v in x["A"].shape]
        print(split, counts[split], flush=True)

    @jax.jit
    def run(p, x):
        e, s = M.start(p, cfg["model"], x)
        states, decisions = [s], []
        for _ in range(LOOPS):
            s = M.step(p, cfg["model"], x, e, s)
            states.append(s)
            decisions.append(M.decide(M.read_all(p, cfg["model"], x, e, s, [("pi", "node")])["pi"], "node"))
        return jnp.stack(states, 1), jnp.stack(decisions, 1)

    for split, num in CHECK.items():
        x = {k: jnp.asarray(arrays[f"{split}/{k}"][:num]) for k in KEYS}
        z, dec = run(p, x)
        arrays[f"check/{split}/z"] = np.asarray(z, np.float32)
        arrays[f"check/{split}/pi"] = np.asarray(dec)
    np.savez_compressed(OUT / "graphs.npz", **arrays)
    (OUT / "graphs.json").write_text(json.dumps({"teacher": TEACHER, "splits": counts, "seeds": SPLITS,
                                                  "check": CHECK, "loops": LOOPS}, indent=1))


if __name__ == "__main__":
    main()
