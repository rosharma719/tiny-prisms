"""Capture execution trajectories of the 36 graph-task census networks for the dynamics pilot.

Probe graphs are fresh Bellman-Ford samples at 16 nodes (CLRS's own sampler), 16 support and 16 query
graphs from separate seeds. For every network and probe, the pair states z [D, N, N] after the input
embedding (loop 0) and after loops 1..8 are stored in float16, with each network's read-out decisions
after every loop. See experiments/06-composable-faculties/dynamics-pilot.md.

    PYTHONPATH=runs/census/tfstub:runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.census.trajectories
"""

import json
from pathlib import Path

import numpy as np

ZOO = Path("runs/census/cold-attention")
OUT = Path("runs/census/trajectories")
NODES = 16
GRAPHS = 16
SEEDS = {"support": 640_001, "query": 640_002}
LOOPS = 8


def probes():
    from witness_clrs.generate import pack, sample

    return {split: pack(sample("bellman_ford", GRAPHS, NODES, seed), NODES) for split, seed in SEEDS.items()}


def main():
    import jax
    import jax.numpy as jnp
    from witness_clrs import data as D
    from witness_clrs import model as M
    from witness_clrs import weights as W
    from witness_clrs.tasks import GRAPH_TASKS

    OUT.mkdir(parents=True, exist_ok=True)
    graphs = probes()
    np.savez(OUT / "probes.npz", **{f"{s}/{k}": v for s, d in graphs.items() for k, v in d.items()})
    folders = [f for t in sorted(GRAPH_TASKS) for f in sorted((ZOO / "census" / t).glob("seed*"))]
    index = []
    for folder in folders:
        p, cfg = W.load(folder)
        outs = [(o["name"], o["kind"]) for o in cfg["outputs"]]

        @jax.jit
        def run(p, x):
            e, s = M.start(p, cfg["model"], x)
            states, decisions = [s], []
            for _ in range(LOOPS):
                s = M.step(p, cfg["model"], x, e, s)
                lg = M.read_all(p, cfg["model"], x, e, s, outs)
                states.append(s)
                decisions.append({n: M.decide(lg[n], k) for n, k in outs})
            return states, decisions

        record = {}
        for split, d in graphs.items():
            x = {k: jnp.asarray(v) for k, v in D.model_inputs(cfg["model"], d, np.arange(GRAPHS)).items()}
            states, decisions = run(p, x)
            record[f"{split}/z"] = np.stack([np.asarray(s) for s in states], 1).astype(np.float16)  # B, L+1, D, N, N
            for n, _ in outs:
                record[f"{split}/{n}"] = np.stack([np.asarray(dd[n]) for dd in decisions], 1)  # B, L, ...
        name = cfg["name"].replace("/", "__")
        np.savez(OUT / f"{name}.npz", **record)
        index.append({"name": cfg["name"], "task": cfg["task"], "outputs": outs, "file": f"{name}.npz"})
        print(cfg["name"], flush=True)
    (OUT / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
