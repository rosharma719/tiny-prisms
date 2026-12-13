"""Replicate ridge interchange on separate Stage 3 and English training lineages."""

import json
import sys

import numpy as np
import torch

from .audit import stage3_stream
from .benchmark import OUT, digest, factorial, unpack
from .native_views import learn_executor
from .platonic import UPSTREAM, stage3
from .views import CONDITIONS


def main():
    torch.set_num_threads(3)
    sys.path.insert(0, str(UPSTREAM / "platonic-reasoning"))
    from platonic_reasoning.reasoner import ridge

    anchors = factorial(np.random.default_rng(792114), 24)
    tests = factorial(np.random.default_rng(792115), 64)
    hashes = {
        scene
        for group in [*anchors, *tests]
        for case in (group["recipient"], *group["donors"].values())
        for scene in case["scene_hashes"]
    }
    report = {"calibration": anchors, "tests": tests, "lineages": {}}
    path = OUT / "platonic-independent-replication.json"
    for lineage in (1, 2):
        if any(digest(unpack(board)) in hashes for board in stage3_stream(lineage)):
            raise RuntimeError("Stage 3 training scene overlap")
        english, learned, summary = learn_executor(
            400,
            48,
            seed=792150 + 3 * lineage,
            checkpoint=OUT / f"controlled-english-executor-{lineage}.pt",
        )
        if hashes & learned:
            raise RuntimeError("English executor training scene overlap")
        conditions = {}
        for condition in CONDITIONS:
            outcome = stage3(
                ridge,
                english,
                lineage=lineage,
                condition=condition,
                calibration=anchors,
                tests=tests,
            )
            conditions[condition] = outcome
            print(
                lineage,
                condition,
                outcome["qualified"],
                outcome["exact_qualified"],
                flush=True,
            )
        report["lineages"][lineage] = {"executor": summary, "conditions": conditions}
        path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
