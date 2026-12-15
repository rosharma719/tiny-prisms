"""Test optimized task codes on fresh queries from held-out RE-ARC families."""

import argparse
import json
from pathlib import Path
from random import Random
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

import torch

from atlas.glass.arc_code_oracle import Writer, cells, fit, greedy
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint


def panel(path, seed, count):
    rng = Random(seed)
    families = []
    with ZipFile(path) as archive:
        names = sorted(p for p in archive.namelist() if p.startswith("re_arc/tasks/") and p.endswith(".json"))
        rng.shuffle(names)
        for name in names:
            pairs = json.loads(archive.read(name))
            distinct = {}
            for pair in pairs:
                if not pair["input"] or len(pair["input"]) * len(pair["input"][0]) > 72:
                    continue
                if not pair["output"] or len(pair["output"]) * len(pair["output"][0]) > 72:
                    continue
                distinct.setdefault(tuple(map(tuple, pair["input"])), pair)
            if len(distinct) >= 20:
                picked = rng.sample(list(distinct.values()), 20)
                families.append((Path(name).stem, picked[:16], picked[16:]))
            if len(families) == count:
                break
    if len(families) != count:
        raise ValueError("too few task families have the required number of distinct bounded grids")
    return families


def run(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device).requires_grad_(False)
    data = panel(args.archive, args.seed, args.families)
    report = {"seed": args.seed, "items_per_family": 4, "support_per_family": 16,
              "steps": args.steps, "families": {}}
    shape = (4, 8)
    null = SimpleNamespace(code=None)
    writer = Writer(model, args.point, cells(shape))
    start = perf_counter()
    try:
        codes = [fit(model, writer, shape, demos, device, args.steps, 0.05) for _, demos, _ in data]
        writer.close()
        for index, (key, demos, queries) in enumerate(data):
            code, steps = codes[index]
            wrong = codes[(index + 1) % len(data)][0]
            native = sum(greedy(model, null, None, shape, pair, device, 180, demos=demos[:4]) for pair in queries)
            trial = Writer(model, args.point, cells(shape))
            try:
                optimized = sum(greedy(model, trial, code, shape, pair, device, 180) for pair in queries)
                mismatched = sum(greedy(model, trial, wrong, shape, pair, device, 180) for pair in queries)
            finally:
                trial.close()
            report["families"][key] = {"native": native, "optimized": optimized, "wrong_code": mismatched,
                                       "steps": steps}
            report["seconds"] = perf_counter() - start
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(key, report["families"][key], flush=True)
    finally:
        writer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("runs/iteration3/upstream/re-arc/re_arc.zip"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--families", type=int, default=6)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--seed", type=int, default=718420)
    parser.add_argument("--point", choices=("embed", "prelude", "loop"), default="prelude")
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
