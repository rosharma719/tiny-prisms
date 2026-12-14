"""Does Theta recover algorithms once every network's units are put in one canonical order?

symmetry.canonical sorts each verified symmetry group by a key the other groups leave unchanged, so any two
networks that differ only by those symmetries become identical, and each canonical network makes the same
predictions as its original. If Theta's failure in the census was only unit order, canonical Theta should
retrieve same-algorithm networks; raw weights in canonical order test the same for the coordinates alone.
Same protocol as analyze.py (core weights, z-scored, cosine) and functional.py.

    runs/emergence/theta-env/bin/python -m atlas.census.canonical_theta
"""

import argparse
import json
from time import perf_counter

import numpy as np
import torch
from safetensors.numpy import load_file

from .analyze import mcnemar, raw, retrieval, spectra, standardize
from .functional import mantel, partial_mantel, task_mean
from .zoo import ZOO, convert, load, shared_core

OUT = ZOO.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    from theta import WeightSpacePipeline
    from theta.modeling import ThetaModel

    from .embed import RANDOM_SEED, THETA, THETA_REVISION, embedding, table
    from .symmetry import canonical

    released = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    control = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    torch.manual_seed(RANDOM_SEED)
    control.model = ThetaModel(released.model.config).eval()
    vectors = table()
    nets = load(("census",))
    core = shared_core(nets)
    path = OUT / "canonical-embeddings.npz"
    if path.exists():
        saved = np.load(path)
        rows = {k: saved[k] for k in ("theta", "theta_random", "raw", "spectra")}
    else:
        rows = {"theta": [], "theta_random": [], "raw": [], "spectra": []}
        started = perf_counter()
        for n in nets:
            flat = load_file(ZOO / n.block / n.task / f"seed{n.seed}" / "model.safetensors")
            state = convert(canonical(flat))
            part = {k: state[k] for k in core}
            rows["theta"].append(embedding(released, part, vectors))
            rows["theta_random"].append(embedding(control, part, vectors))
            rows["raw"].append(raw(state, core))
            rows["spectra"].append(spectra(state, core))
            print(n.name, f"{perf_counter() - started:.0f}s", flush=True)
        rows = {k: np.stack(v) for k, v in rows.items()}
        np.savez(path, names=np.array([n.name for n in nets]), **rows)

    tasks = [n.task for n in nets]
    seeds = np.array([n.seed for n in nets])
    rng = np.random.default_rng(0)
    report, hits = {"networks": len(nets), "chance_top1": 2 / (len(nets) - 1)}, {}
    for name, x in rows.items():
        z = standardize(x)
        hits[name], ap = retrieval(z, z, tasks, tasks, True)
        sims = z @ z.T
        np.fill_diagonal(sims, -np.inf)
        nn = sims.argmax(1)
        report[name] = {"top1": float(hits[name].mean()), "map": ap,
                        "nearest_same_seed": float((seeds[nn] == seeds).mean())}
    for name in hits:
        if name != "spectra":
            p, a, b = mcnemar(hits[name], hits["spectra"])
            report[name]["vs_spectra"] = {"p": p, "only_this": a, "only_spectra": b}

    graph = np.load(OUT / "graph-cka.npz")
    order = {n.name: i for i, n in enumerate(nets)}
    pick = [order[s] for s in graph["names"]]
    gtasks = [tasks[i] for i in pick]
    loop8, loop0 = 1 - graph["cka"][8], 1 - graph["cka"][0]
    for name, x in rows.items():
        z = standardize(x)[pick]
        dist = 1 - z @ z.T
        report[name]["functional"] = {
            "all_pairs_loop8": mantel(dist, loop8, rng),
            "between_algorithms_loop8": mantel(task_mean(dist, gtasks), task_mean(loop8, gtasks), rng),
            "between_algorithms_loop8_given_loop0": partial_mantel(
                task_mean(dist, gtasks), task_mean(loop8, gtasks), task_mean(loop0, gtasks), rng),
        }
        f = report[name]["functional"]
        print(name, round(report[name]["top1"], 3), round(report[name]["map"], 3),
              "same-seed nn", round(report[name]["nearest_same_seed"], 3),
              "| functional", round(f["all_pairs_loop8"]["spearman"], 3),
              round(f["between_algorithms_loop8"]["spearman"], 3),
              round(f["between_algorithms_loop8_given_loop0"]["partial_spearman"], 3),
              round(f["between_algorithms_loop8_given_loop0"]["p"], 4), flush=True)
    (OUT / "canonical-report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
