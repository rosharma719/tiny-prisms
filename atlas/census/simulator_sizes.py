"""Gate 1 size conditions: mixed-size training pools and larger evaluation sets, stored by graph size.

Each pool keeps graphs of one size together (no padding): training batches draw one size, then graphs of it.
- train_8_16: 16,000 graphs, sizes 8..16 (about 1,778 per size); the teacher itself trained on sizes 4..16.
- train_8_32: 16,000 graphs, sizes 8..32 (640 per size).
- eval_32: 256 graphs of 32 nodes; eval_128: 32 graphs of 128 nodes. (16 nodes: graphs.npz test; 64 nodes: the
  official CLRS-30 test split in graphs.npz.)
Check: the upstream JAX teacher's states and decisions for 2 graphs at 32 and at 128 nodes.

    PYTHONPATH=runs/census/tfstub:runs/census/src/cold-attention:. runs/census/jax-env/bin/python -m atlas.census.simulator_sizes
"""

import json

import numpy as np

from atlas.census.simulator_data import KEYS, LOOPS, OUT, TEACHER, ZOO

POOLS = {"train_8_16": (range(8, 17), 16_000, 660_000), "train_8_32": (range(8, 33), 16_000, 670_000)}
EVALS = {"eval_32": (32, 256, 680_032), "eval_128": (128, 32, 680_128)}
CHECK = {"eval_32": 2, "eval_128": 2}


def main():
    import jax
    import jax.numpy as jnp
    from witness_clrs import data as D
    from witness_clrs import generate as G
    from witness_clrs import model as M
    from witness_clrs import weights as W

    p, cfg = W.load(ZOO / TEACHER)
    arrays, counts = {}, {}

    def put(name, n, num, seed):
        d = G.pack(G.sample("bfs", num, n, seed), n)
        x = D.model_inputs(cfg["model"], d, np.arange(num))
        for k in KEYS:
            arrays[f"{name}/n{n}/{k}"] = np.asarray(x[k], np.float32)
        arrays[f"{name}/n{n}/gold"] = np.asarray(d["pi"])
        counts.setdefault(name, {})[n] = num

    for name, (sizes, total, seed) in POOLS.items():
        per = -(-total // len(sizes))
        for n in sizes:
            put(name, n, per, seed + n)
        print(name, sum(counts[name].values()), flush=True)
    for name, (n, num, seed) in EVALS.items():
        put(name, n, num, seed)
        print(name, num, flush=True)

    @jax.jit
    def run(p, x):
        e, s = M.start(p, cfg["model"], x)
        states, decisions = [s], []
        for _ in range(LOOPS):
            s = M.step(p, cfg["model"], x, e, s)
            states.append(s)
            decisions.append(M.decide(M.read_all(p, cfg["model"], x, e, s, [("pi", "node")])["pi"], "node"))
        return jnp.stack(states, 1), jnp.stack(decisions, 1)

    for name, num in CHECK.items():
        n = EVALS[name][0]
        x = {k: jnp.asarray(arrays[f"{name}/n{n}/{k}"][:num]) for k in KEYS}
        z, dec = run(p, x)
        arrays[f"check/{name}/z"] = np.asarray(z, np.float32)
        arrays[f"check/{name}/pi"] = np.asarray(dec)
    np.savez_compressed(OUT / "graphs-sizes.npz", **arrays)
    (OUT / "graphs-sizes.json").write_text(json.dumps({"teacher": TEACHER, "counts": counts,
                                                       "pools": {k: [list(v[0]), v[1], v[2]] for k, v in POOLS.items()},
                                                       "evals": EVALS, "check": CHECK}, indent=1))


if __name__ == "__main__":
    main()
