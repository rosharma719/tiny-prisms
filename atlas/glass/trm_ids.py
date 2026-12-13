"""Recover puzzle IDs with the released TRM preprocessing order, without saving grids."""

import argparse
import json
import sys
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from atlas.iteration3.assets import MANIFEST, ROOT, verify
from atlas.iteration3.provenance import smoke_cohort

from .benchmark import OUT


def recover(tasks):
    sys.path.insert(0, str(ROOT / "upstream/trm"))
    from dataset import build_arc_dataset as builder

    convert = builder.convert_single_arc_puzzle

    def identifiers_only(results, name, puzzle, aug_count, dest_mapping):
        local = {}
        convert(local, name, puzzle, aug_count, dest_mapping)
        for split, subsets in local.items():
            for subset, groups in subsets.items():
                ids = results.setdefault(split, {}).setdefault(subset, [])
                ids.extend([item.id for item in group] for group in groups)

    config = builder.DataProcessConfig(
        input_file_prefix=str(ROOT / "upstream/trm/kaggle/combined/arc-agi"),
        output_dir=str(OUT),
        subsets=["training2", "evaluation2", "concept"],
        test_set_name="evaluation2",
    )
    np.random.seed(config.seed)
    with patch.object(builder, "convert_single_arc_puzzle", identifiers_only):
        data, _ = builder.load_puzzles_arcagi(config)
    identifiers = {}
    for split in data.values():
        for subset in split.values():
            for group in subset:
                for key in group:
                    if key not in identifiers:
                        identifiers[key] = (
                            len(identifiers) + config.puzzle_identifiers_start
                        )
    return {key: identifiers[key] for key in tasks}, len(
        identifiers
    ) + config.puzzle_identifiers_start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map-only", action="store_true")
    parser.add_argument("--reuse-map", action="store_true")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    torch.set_num_threads(3)
    began = perf_counter()
    tasks = smoke_cohort(8)
    path = OUT / "trm-native-id-map.json"
    if args.reuse_map:
        previous = json.loads(path.read_text())
        ids, total = previous["recovered_ids"], previous["identifier_count"]
        if ids.keys() != tasks.keys():
            raise RuntimeError("Saved TRM mapping covers a different smoke cohort")
    else:
        ids, total = recover(tasks)
    record = MANIFEST["assets"]["arcprize/trm_arc_prize_verification"]["files"][0]
    checkpoint = ROOT / "assets" / record["local"]
    verify(checkpoint, record)
    state = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    weights = state["_orig_mod.model.inner.puzzle_emb.weights"]
    report = {
        "recovered_ids": ids,
        "identifier_count": total,
        "checkpoint_rows": len(weights),
    }
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(report, flush=True)
    if args.map_only or total != len(weights):
        return

    from atlas.iteration3.donors import load_trm, run_trm

    device = torch.device(args.device)
    model = load_trm(device)
    baseline = run_trm(model, tasks, (1, 4), device)
    native = []
    with torch.no_grad():
        for key, task in tasks.items():
            model.inner.puzzle_emb.weights[0].copy_(weights[ids[key]])
            native.extend(run_trm(model, {key: task}, (1, 4), device))
    report.update(baseline=baseline, native=native, seconds=perf_counter() - began)
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "native",
        sum(r["exact"] for r in native),
        "baseline",
        sum(r["exact"] for r in baseline),
        flush=True,
    )


if __name__ == "__main__":
    main()
