"""Was the dynamic graft only undertrained? Fit it at 16, 64, 256 and 1,024 updates.

Each budget refits the four output adapters of the dynamic-graft panel on the same
eight fitting cases. Fitting success is measured first, teacher-forced on the fitting
cases and in free generation on them. Held-out results count only alongside their
wrong-puzzle controls: teacher-forced with another case's donor states, and the
free-running shuffled arm.
"""

import argparse
import json

import torch

from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint, sync

from .arc_dynamic_graft import (
    ColorHead,
    donor_order,
    dynamic_panel,
    fit_adapters,
    fitting_rows,
    observed_shape,
    open_trace,
    panel_schedule,
    refresh_schedule,
    rollout,
    scores_for,
)
from .arc_graft import decoder_for
from .arc_graft_data import load, save_ledger
from .benchmark import OUT

BUDGETS = (16, 64, 256, 1024)
HELD_OUT = (
    "recurrent-open",
    "recurrent-closed",
    "recurrent-shuffled",
    "post-coda-open",
    "post-coda-closed",
    "post-coda-shuffled",
)
FIT = ("recurrent-open", "post-coda-open")


def tiled(states, n):
    """Another case's donor states, cycled or cut to this case's length."""
    reps = -(-n // states.size(0))
    return states.repeat(reps, 1)[:n]


@torch.no_grad()
def teacher_forced(rows, cases, head, modules, shuffle=None):
    """Cell accuracy of the trained objective, with gold prefixes for Qwen and the donor."""
    out = {}
    for key, module in [("frozen", None), *modules.items()]:
        boundary = key.split("-dynamic")[0].split("-static")[0]
        exact = correct = total = 0
        for case, other in zip(cases, shuffle or cases, strict=True):
            row = rows[case.id]
            logits = head(row["qwen"])
            if module is not None:
                states = rows[other.id][boundary]
                states = tiled(states, len(row["target"]))
                if key.endswith("-static"):
                    states = states[:1].expand_as(states)
                logits = logits + head(module(states.to(next(module.parameters()).device)).cpu())
            hit = logits.argmax(-1) == row["target"]
            correct += hit.sum().item()
            total += hit.numel()
            exact += bool(hit.all())
        out[key] = {"exact": exact, "cases": len(cases), "cell_correct": correct, "cells": total}
    return out


def release(device):
    sync(device)
    if device.type == "mps":
        torch.mps.empty_cache()


def free(arms, donor, decoder, modules, cases, head, device, chunk=None, donors=None):
    """Free generation, optionally in chunks of cases to bound memory.

    Wrong-puzzle arms keep the full panel's donor assignment across chunks.
    """
    if donors is None:
        donors = {arm: donor_order(arm, cases) for arm in arms}
    if chunk and len(cases) > chunk:
        parts = [
            free(
                arms, donor, decoder, modules, cases[i : i + chunk], head, device,
                donors={arm: d[i : i + chunk] for arm, d in donors.items()},
            )
            for i in range(0, len(cases), chunk)
        ]
        return {
            arm: {
                "exact": sum(p[arm]["exact"] for p in parts),
                "cell_correct": sum(p[arm]["cell_correct"] for p in parts),
                "cells": sum(p[arm]["cells"] for p in parts),
                "per_case": [x for p in parts for x in p[arm]["per_case"]],
            }
            for arm in arms
        }
    shapes = [observed_shape(c) for c in cases]
    schedule = panel_schedule(shapes, device)
    refresh = refresh_schedule(shapes, schedule.size(1))
    frames, suggestions = open_trace(donor, cases, shapes, schedule, device)
    out = {}
    for arm in arms:
        grids, _ = rollout(
            arm, donor, decoder, modules, cases, shapes, schedule, refresh,
            frames, suggestions, head, False, device, donors[arm],
        )
        release(device)
        rows = scores_for(cases, grids, False)
        out[arm] = {
            "exact": sum(r["exact"] for r in rows),
            "cell_correct": sum(r["cell_correct"] for r in rows),
            "cells": sum(r["cells"] for r in rows),
            "per_case": [r["cell_correct"] for r in rows],
        }
    del frames
    release(device)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--budgets", nargs="+", type=int, default=BUDGETS)
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = torch.device(args.device)
    source_fit, test = load()
    fit, cases = dynamic_panel(source_fit, test)
    donor = load_mdlarc(load_mdlarc_checkpoint(), 6, device).requires_grad_(False)
    decoder = decoder_for(device, float32=False)
    head = ColorHead(decoder)
    fit_rows = torch.load(OUT / "arc-dynamic-fit-states.pt", map_location="cpu", weights_only=True)
    if list(fit_rows) != [c.id for c in fit]:
        raise ValueError("Cached fittings have different cases")
    held_path = OUT / "arc-graft-budget-held-states.pt"
    if held_path.exists():
        held_rows = torch.load(held_path, map_location="cpu", weights_only=True)
    else:
        held_rows = fitting_rows(donor, decoder, cases, device)
        torch.save(held_rows, held_path)
    path = OUT / "arc-graft-budget.json"
    report = json.loads(path.read_text()) if path.exists() else {
        "fit_ids": [c.id for c in fit], "test_ids": [c.id for c in cases], "budgets": {},
    }
    base = report.setdefault("frozen", {})
    if not base:
        base["fit_free"] = free(("frozen",), donor, decoder, {}, fit, head, device)["frozen"]
        base["held_free"] = free(("frozen",), donor, decoder, {}, cases, head, device)["frozen"]
        save_ledger(path, report)
    shuffle = donor_order("x-shuffled", cases)
    for steps in args.budgets:
        if str(steps) in report["budgets"]:
            continue
        modules = fit_adapters(fit_rows, fit, head, steps, device)
        entry = {
            "fit_teacher": teacher_forced(fit_rows, fit, head, modules),
            "held_teacher": teacher_forced(held_rows, cases, head, modules),
            "held_teacher_shuffled": teacher_forced(held_rows, cases, head, modules, shuffle),
            "fit_free": free(FIT, donor, decoder, modules, fit, head, device, chunk=2),
            "held_free": free(HELD_OUT, donor, decoder, modules, cases, head, device, chunk=2),
        }
        report["budgets"][str(steps)] = entry
        save_ledger(path, report)
        print(steps, json.dumps({k: {a: (v["exact"], v["cell_correct"]) for a, v in d.items()} for k, d in entry.items()}), flush=True)


if __name__ == "__main__":
    main()
