"""Why textual delegation fails: the same native grid under three prompt framings.

The dynamic-graft panel gave frozen Qwen the open-loop native grid as "An ARC solver
suggests: ..." inside the few-shot puzzle prompt, and Qwen solved 1/6 although the copy
oracle had qualified at 32/32. That oracle used a bare copy prompt. This replays the
delegation arm, places the grid after the query as that query's answer, and runs the
bare copy contract, all under the same supplied shapes and decoding.
"""

import argparse

import torch

from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint, sync

from .arc_dynamic_graft import (
    QwenCost,
    dynamic_panel,
    ideal_cost,
    observed_shape,
    open_trace,
    panel_schedule,
    refresh_schedule,
    rollout,
    scores_for,
)
from .arc_graft import decoder_for
from .arc_graft_data import load, save_ledger
from .arc_dynamic_graft import ColorHead
from .benchmark import OUT

ARMS = ("tool", "tool-answer", "copy")


def agreement(grids, suggestions):
    """Cells that match the grid Qwen was given, whether or not it is correct."""
    return [
        sum(a == b for ra, rb in zip(g, s, strict=True) for a, b in zip(ra, rb, strict=True))
        for g, s in zip(grids, suggestions, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    source_fit, test = load()
    _, cases = dynamic_panel(source_fit, test)
    shapes = [observed_shape(c) for c in cases]
    donor = load_mdlarc(load_mdlarc_checkpoint(), 6, device).requires_grad_(False)
    decoder = decoder_for(device, float32=False)
    head = ColorHead(decoder)
    schedule = panel_schedule(shapes, device)
    refresh = refresh_schedule(shapes, schedule.size(1))
    open_frames, suggestions = open_trace(donor, cases, shapes, schedule, device)
    native = scores_for(cases, suggestions, False)
    report = {
        "test_ids": [c.id for c in cases],
        "native": {
            "exact": sum(r["exact"] for r in native),
            "cell_correct": sum(r["cell_correct"] for r in native),
            "cells": sum(r["cells"] for r in native),
        },
        "arms": {},
    }
    cost = QwenCost(decoder)
    for arm in ARMS:
        grids, _ = rollout(
            arm, donor, decoder, {}, cases, shapes, schedule, refresh,
            open_frames, suggestions, head, False, device,
        )
        sync(device)
        rows = scores_for(cases, grids, False)
        copied = agreement(grids, suggestions)
        for row, c in zip(rows, copied, strict=True):
            row["copied_cells"] = c
        report["arms"][arm] = {
            "rows": rows,
            "exact": sum(r["exact"] for r in rows),
            "cell_correct": sum(r["cell_correct"] for r in rows),
            "copied_exact": sum(
                c == r["cells"] for c, r in zip(copied, rows, strict=True)
            ),
            "copied_cells": sum(copied),
            "estimated_flops": ideal_cost(
                donor, cost, cases, shapes, arm, suggestions, 0, decoder
            ),
        }
        a = report["arms"][arm]
        print(arm, a["exact"], a["cell_correct"], a["copied_exact"], a["copied_cells"], flush=True)
    save_ledger(OUT / "arc-delegation.json", report)


if __name__ == "__main__":
    main()
