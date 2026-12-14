"""Export a small pinned RE-ARC slice with native verifier traces."""

import argparse
from importlib import import_module
from pathlib import Path
import random
import subprocess
import sys

from .corpus import export, observation

REVISION = "e5b7f1d06362a76f9d3b8c25154ff1fafca897ce"
TASKS = {
    "3c9b0459": ("train", "rotation"),
    "67a3c6ac": ("train", "mirror"),
    "68b16354": ("train", "mirror"),
    "b1948b0a": ("train", "recolor"),
    "3af2c5a8": ("test", "mirror_and_concatenate"),
    "44f52bb0": ("test", "symmetry_branch"),
    "46442a0e": ("test", "rotate_and_concatenate"),
}


def verifier_trace(verifier, grid, is_grid):
    values = {}

    def capture(frame, event, _):
        if event == "return" and frame.f_code is verifier.__code__:
            values.update(frame.f_locals)

    previous = sys.getprofile()
    sys.setprofile(capture)
    try:
        result = verifier(grid)
    finally:
        sys.setprofile(previous)
    fields = []
    for name, value in values.items():
        if not name.startswith("x") or not name[1:].isdigit():
            continue
        if is_grid(value):
            fields.append({"name": name, "kind": "grid", "value": value})
        elif type(value) in (bool, int):
            fields.append({"name": name, "kind": type(value).__name__, "value": value})
    return result, fields


def records(root, cases, seed):
    revision = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise ValueError(f"expected pinned RE-ARC revision {REVISION}, got {revision}")
    sys.path.insert(0, str(root.resolve()))
    try:
        generators = import_module("generators")
        verifiers = import_module("verifiers")
        utils = import_module("utils")
    finally:
        sys.path.pop(0)
    random.seed(seed)
    seen = set()
    for task, (split, family) in TASKS.items():
        generator = getattr(generators, f"generate_{task}")
        verifier = getattr(verifiers, f"verify_{task}")
        accepted = 0
        for _ in range(64 * cases):
            examples = generator(0, 0.45)
            utils.rng.clear()
            initial, target = examples["input"], examples["output"]
            if not utils.is_grid(initial) or not utils.is_grid(target) or initial == target or initial in seen:
                continue
            verified, trace = verifier_trace(verifier, initial, utils.is_grid)
            if verified != target:
                continue
            seen.add(initial)
            yield observation(f"RE-ARC@{revision}", task, split, {"grid": initial}, {"grid": target},
                              trace, transformation=family, trace_length=len(trace),
                              split_basis="task_id")
            accepted += 1
            if accepted == cases:
                break
        if accepted != cases:
            raise RuntimeError(f"found only {accepted} verified distinct examples for {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, default=Path("runs/iteration6/upstream/re-arc"))
    parser.add_argument("--cases", type=int, default=32)
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--out", type=Path, default=Path("runs/process/corpus/re-arc.jsonl"))
    args = parser.parse_args()
    if args.cases < 1:
        parser.error("use a positive number of cases per task")
    counts = export(records(args.checkout, args.cases, args.seed), args.out)
    print(f"Wrote {sum(counts.values())} verified examples to {args.out}")


if __name__ == "__main__":
    main()
