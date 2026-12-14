"""Qualify candidate parameter views on native teacher trajectories before pairing them."""

import argparse
import json
from pathlib import Path

import numpy as np

from .clrs_capture import SOURCE, TASKS, ZOO, capture_panel, upstream


def permute_feedforward(state, order):
    """Reorder the GELU hidden units of the census block with a coupled inverse read."""
    updated = dict(state)
    updated["blk/f1"] = state["blk/f1"][:, order]
    updated["blk/bf1"] = state["blk/bf1"][order]
    updated["blk/f2"] = state["blk/f2"][order]
    return updated


def main():
    from safetensors.numpy import save_file

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--zoo", type=Path, default=ZOO)
    parser.add_argument("--cache", type=Path, default=Path("runs/process/clrs-capture"))
    parser.add_argument("--out", type=Path, default=Path("runs/process/clrs-views"))
    parser.add_argument("--cases", type=int, default=12)
    args = parser.parse_args()
    if not 1 <= args.cases <= 32:
        parser.error("expected 1–32 native validation cases")
    api = upstream(args.source)
    _, _, generate, _, weights = api
    args.out.mkdir(parents=True, exist_ok=True)
    report = {}
    for task in TASKS:
        params, cfg = weights.load(args.zoo / "census" / task / "seed2")
        base = weights.flatten(params)
        perm = np.random.default_rng(6733).permutation(len(base["blk/bf1"]))
        permuted = permute_feedforward(base, perm)
        output = cfg["outputs"][0]["name"]
        panel = {key: value[:args.cases] for key, value in generate.make(task, "val")[0].items()}
        capture = capture_panel(api, weights.unflatten(permuted), cfg["model"], output,
                                panel, 8, 12731)
        with np.load(args.cache / f"{task}-seed2-val.npz") as original:
            audited = {}
            for key in ("trace", "edit", "continuation"):
                expected = original[key][:args.cases]
                audited[key] = {"same_indices": int((capture[key] == expected).sum()),
                                "indices": int(expected.size)}
        exact = all(value["same_indices"] == value["indices"] for value in audited.values())
        report[task] = {"eligible_on_audited_probes": exact, **audited}
        if exact:
            save_file(permuted, args.out / f"{task}-seed2-ff-permutation.safetensors")
    (args.out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
