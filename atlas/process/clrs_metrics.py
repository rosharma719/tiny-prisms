"""Publish native CLRS replay and learned recipient scores from matched panels."""

import argparse
import json
from pathlib import Path

import numpy as np

from .clrs_capture import TASKS
from .clrs_recipient import EDIT_AT, score
from atlas.stage2.common import write_results


def native_metrics(original_root, reconstructed, support_count):
    from .clrs_recipient import Panel
    import torch

    for task in TASKS:
        for split in ("val", "test"):
            name = f"{task}-seed2-{split}"
            path = original_root / f"{name}.npz"
            selection = slice(support_count, None) if split == "val" else slice(None)
            with np.load(path) as original:
                if not np.array_equal(original["trace"][:, 7], original["reference"]):
                    raise ValueError(f"released native read does not match replay for {name}")
                # Across consecutive loops the pointer projection can hide a donor transition.
                trace = original["trace"][selection]
                repeat = (trace[:, 1:-1] == trace[:, :-2]).all(-1)
                evolves = (trace[:, 2:] != trace[:, 1:-1]).any(-1)
                panel = Panel.read(path).select(selection)
                for label, base in (("native", original_root), *reconstructed.items()):
                    with np.load(base / f"{name}.npz") as arrays:
                        for key in ("nodes", "pairs", "target", "reference"):
                            if not np.array_equal(original[key], arrays[key]):
                                raise ValueError(f"unmatched {key} in {name}")
                        for loops in (8, 16):
                            predicted = torch.from_numpy(arrays["trace"][selection, :loops])
                            edited = torch.from_numpy(arrays["continuation"][selection, :loops - EDIT_AT])
                            measured = score(panel, predicted, edited, loops)
                            if label == "native" and loops == 16:
                                measured["pointer_repeats_before_change"] = {
                                    "correct": int((repeat & evolves).sum()), "total": int(repeat.sum())
                                }
                            for metric, count in measured.items():
                                yield row(task, label, None, split, loops, label, metric, count)


def row(task, mode, seed, split, loops, backend, metric, count):
    return {"task": task, "mode": mode, "seed": seed, "split": split, "loops": loops,
            "backend": backend, "metric": metric, **count}


def compiled_metrics(path):
    report = json.loads(path.read_text())
    for run in report["results"]:
        for task, architectures in run["tasks"].items():
            for backend, modes in architectures.items():
                for mode, splits in modes.items():
                    for split in ("val", "test"):
                        for loops, case in splits[split].items():
                            for metric, count in case["metrics"].items():
                                yield row(task, mode, run["seed"], split, int(loops),
                                          backend, metric, count)


def multimodal_metrics(path, suffix=""):
    report = json.loads(path.read_text())
    for run in report["runs"]:
        for arm, evidence in run["arms"].items():
            for task, tables in evidence["tasks"].items():
                for split in ("val", "test"):
                    for loops, metrics in tables[split].items():
                        for metric, count in metrics.items():
                            yield row(task, f"{arm}{suffix}", run["seed"], split, int(loops),
                                      "message", metric, count)
                for metric, count in tables["shuffled_checkpoint"].items():
                    yield row(task, f"{arm}{suffix}_shuffled", run["seed"], "test", 8,
                              "message", metric, count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/process"))
    parser.add_argument("--out", type=Path, default=Path("runs/process/clrs-reconstruction.parquet"))
    args = parser.parse_args()
    report = json.loads((args.root / "clrs-recipient.json").read_text())
    rows = [
        *native_metrics(args.root / "clrs-capture", {
            "theta": args.root / "clrs-theta-capture",
            "theta_refined": args.root / "clrs-refined-capture",
            "native_scratch": args.root / "clrs-native-scratch-capture",
        }, report["settings"]["shots"]),
        *compiled_metrics(args.root / "clrs-recipient.json"),
        *multimodal_metrics(args.root / "clrs-multimodal.json"),
        *multimodal_metrics(args.root / "clrs-view-budget-96.json", "_budget96"),
        *multimodal_metrics(args.root / "clrs-view-budget-320.json", "_budget320"),
    ]
    write_results(args.out, rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
