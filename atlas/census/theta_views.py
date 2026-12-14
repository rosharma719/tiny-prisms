"""Is Theta's embedding a function of what a network computes, or of how its units happen to be ordered?

Each census network gets COPIES functionally identical copies, each under a fresh joint permutation of all four
verified symmetries (symmetry.py; every copy's predictions equal the original's after every loop). A
representation of computation should put each copy nearer its original than any other network. Reported per
representation (core weights, standardized as in analyze.py): the share of copies whose nearest original is
their own, the rank of their own original, and the distance to it relative to the distance to the other seeds
of the same algorithm. The cross-layer invariants are exact by construction and serve as the reference.

    runs/emergence/theta-env/bin/python -m atlas.census.theta_views
"""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from safetensors.numpy import load_file

from .analyze import spectra, standardize
from .invariants import invariants
from .zoo import ZOO, convert, load, shared_core

OUT = ZOO.parent
COPIES = 3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    from theta import WeightSpacePipeline

    from .embed import THETA, THETA_REVISION, embedding, table
    from .symmetry import permute

    pipe = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    vectors = table()
    nets = load(("census",))
    core = shared_core(nets)
    if args.limit:
        nets = nets[: args.limit]
    rng = np.random.default_rng(530)
    rows, owner = {"theta": [], "spectra": [], "invariants": []}, []
    started = perf_counter()

    def add(state, who):
        rows["theta"].append(embedding(pipe, {k: state[k] for k in core}, vectors))
        rows["spectra"].append(spectra(state, core))
        rows["invariants"].append(invariants(state))
        owner.append(who)

    for i, n in enumerate(nets):
        add(n.state, -1)
    for i, n in enumerate(nets):
        flat = load_file(ZOO / n.block / n.task / f"seed{n.seed}" / "model.safetensors")
        for _ in range(COPIES):
            add(convert(permute(flat, "all", rng)), i)
        print(n.name, f"{perf_counter() - started:.0f}s", flush=True)
    owner = np.array(owner)
    tasks = np.array([n.task for n in nets])
    report = {"networks": len(nets), "copies": COPIES}
    for name, x in rows.items():
        z = standardize(np.stack(x))
        originals, copies = z[owner < 0], z[owner >= 0]
        dist = 1 - copies @ originals.T
        own = owner[owner >= 0]
        own_d = dist[np.arange(len(own)), own]
        ranks = (dist < own_d[:, None]).sum(1)  # how many other originals are nearer than its own
        sibling = np.array([dist[k, (tasks == tasks[o]) & (np.arange(len(nets)) != o)].mean() for k, o in enumerate(own)])
        report[name] = {"own_nearest": float((ranks == 0).mean()), "mean_rank_of_own": float(ranks.mean()),
                        "own_over_same_algorithm": float(np.median(own_d / sibling))}
        print(name, json.dumps(report[name]), flush=True)
    (OUT / "theta-views.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
