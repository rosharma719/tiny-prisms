"""Prepare disjoint Bellman–Ford acquisition and generalization panels with CLRS."""

import numpy as np
from pathlib import Path


def main():
    from witness_clrs import data, generate

    task = "bellman_ford"
    jobs = (
        ("support", generate.pack(generate.sample(task, 512, 16, 718301), 16)),
        ("query", generate.pack(generate.sample(task, 128, 16, 718302), 16)),
        ("size64", generate.make(task, "test")[0]),
    )
    arrays = {}
    for split, raw in jobs:
        x = data.graph_inputs(raw, np.arange(len(raw["n"])))
        arrays.update({f"{split}/{key}": value for key, value in x.items()})
        arrays[f"{split}/gold"] = raw["pi"]
    path = Path("runs/census/simulator/bellman-ford-transfer.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    fresh = generate.pack(generate.sample("bfs", 1024, 16, 718325), 16)
    fresh_inputs = data.graph_inputs(fresh, np.arange(len(fresh["n"])))
    np.savez_compressed(path.with_name("bfs-causal-confirmation.npz"), **fresh_inputs, gold=fresh["pi"])


if __name__ == "__main__":
    main()
