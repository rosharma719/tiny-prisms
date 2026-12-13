"""Freeze adaptation examples and source-disjoint donor evaluation candidates."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import signal
import sys
from zipfile import ZipFile

from .assets import ROOT
from .provenance import catalog, grid_area, read_trm_data

OUT = ROOT / "transfer"
SEED = 41803


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), sort_keys=True).encode()).hexdigest()


def pairs(task):
    return task["train"] + task["test"]


def task_size(task):
    return sum(grid_area(p["input"]) + grid_area(p["output"]) for p in pairs(task))


def valid(task):
    grids = [pair[key] for pair in pairs(task) for key in ("input", "output")]
    return bool(task["train"] and task["test"] and grids and all(
        1 <= len(g) <= 30 and 1 <= len(g[0]) <= 30
        and all(len(row) == len(g[0]) and all(0 <= pixel <= 9 for pixel in row) for row in g)
        for g in grids
    ) and len({digest(p["input"]) for p in pairs(task)}) == len(grids) // 2)


def donor_ids():
    families = catalog()
    ids = set(families)
    ids.update(a for family in families.values() for a in family["ancestors"])
    return {s.rsplit("/", 1)[-1] for s in ids} | set().union(*read_trm_data().values())


def prepare_adaptation():
    """Select small ARC-AGI-2 training-family episodes with disjoint task IDs."""
    folder = ROOT / "upstream/arc-agi-2/data/training"
    ranked = []
    for path in sorted(folder.glob("*.json")):
        task = json.loads(path.read_text())
        if len(task["train"]) < 3 or not valid(task):
            continue
        if max(grid_area(p["output"]) for p in pairs(task)) > 90:
            continue
        ranked.append((task_size(task), path.stem, task))
    episodes = {}
    for _, family, task in sorted(ranked)[:24]:
        demos = task["train"]
        for query_index in range(2):
            episodes[f"adapt-{family}-{query_index}"] = {
                "family": family, "train": [p for i, p in enumerate(demos) if i != query_index],
                "test": [demos[query_index]],
            }
    return episodes


def generate_mini(families, queries):
    upstream = ROOT / "upstream/arc-tgi"
    sys.path.insert(0, str(upstream))
    import numpy as np
    from Framework.execution import get_generator_class

    def timeout(_signum, _frame):
        raise TimeoutError("ARC-Mini generator timed out")

    signal.signal(signal.SIGALRM, timeout)
    files = sorted((upstream / "Generators/ARC-Mini").glob("task*.py"))
    blocked = donor_ids()
    selected = {}
    manifest = {}
    failures = Counter()
    for path in random.Random(SEED).sample(files, len(files)):
        # Suffixed revisions of the same generator belong to the same family.
        family = path.stem.split("_")[0]
        if family in selected or family.removeprefix("task") in blocked:
            continue
        scenarios = {}
        seeds = []
        try:
            signal.alarm(4)
            cls = get_generator_class(path.relative_to(upstream).as_posix())
            for attempt in range(40):
                seed = int(digest([SEED, family, attempt])[:8], 16)
                parsed = generate_case(cls, seed, np)
                # Apply a fixed input/context-compute criterion, independent of model errors.
                if not valid(parsed) or task_size(parsed) > 1350:
                    continue
                if digest(parsed["test"][0]["input"]) in {digest(x["test"][0]["input"]) for x in scenarios.values()}:
                    continue
                key = f"{family}-{len(scenarios):02}"
                scenarios[key] = dict(family=family, **parsed)
                seeds.append(seed)
                if len(scenarios) == queries:
                    break
        except (TimeoutError, ValueError, ImportError, IndexError, TypeError, AttributeError, RuntimeError, AssertionError, SystemExit) as error:
            failures[type(error).__name__] += 1
        finally:
            signal.alarm(0)
        if len(scenarios) != queries:
            failures["insufficient_valid_draws"] += 1
            continue
        selected[family] = scenarios
        manifest[family] = dict(source=path.relative_to(upstream).as_posix(),
                                sha256=hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
                                seeds=seeds)
        if len(selected) == families:
            break
    if len(selected) < families:
        raise RuntimeError(f"Only {len(selected)} ARC-Mini families generated; failures {failures}")
    print("ARC-Mini families", len(selected), "generator exclusions", dict(failures), flush=True)
    return {key: task for group in selected.values() for key, task in group.items()}, manifest


def generate_case(cls, seed, np):
    random.seed(seed)
    np.random.seed(seed)
    _, raw = cls().create_grids()
    result = {s: [{name: np.asarray(grid).tolist() for name, grid in p.items()}
                  for p in raw[s]] for s in ("train", "test")}
    result["test"] = result["test"][:1]
    return result


def replay(lock):
    upstream = ROOT / "upstream/arc-tgi"
    sys.path.insert(0, str(upstream))
    import numpy as np
    from Framework.execution import get_generator_class

    tasks = {}
    for family, row in lock["candidate_families"].items():
        with (upstream / row["source"]).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"Generator revision differs for {family}")
        cls = get_generator_class(row["source"])
        for i, seed in enumerate(row["seeds"]):
            task = generate_case(cls, seed, np)
            tasks[f"{family}-{i:02}"] = dict(family=family, **task)
    if digest(tasks) != lock["candidates_sha256"]:
        raise ValueError("Replayed ARC-Mini instances differ from the screened lock")
    return tasks


def write_json(name, value):
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, separators=(",", ":")) + "\n")
    tmp.replace(path)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=int, default=30)
    parser.add_argument("--queries", type=int, default=10)
    parser.add_argument("--extend", action="store_true")
    parser.add_argument("--from-lock", type=Path)
    args = parser.parse_args()
    adaptation = prepare_adaptation()
    print(write_json("adaptation.json", adaptation), len(adaptation), flush=True)
    if args.from_lock:
        screened = replay(json.loads(args.from_lock.read_text()))
        write_json("arc-mini-screened.json", screened)
        write_json("arc-mini-recurrence.json", {key: task for key, task in screened.items()
                                               if key.endswith(("-00", "-01"))})
        print("Replayed", len(screened), "screened queries", flush=True)
        return
    selected, manifest = generate_mini(args.families, args.queries)
    if args.extend:
        previous = json.loads((OUT / "arc-mini.json").read_text())
        if any(selected.get(key) != value for key, value in previous.items()):
            raise ValueError("Extension changed a locked ARC-Mini episode")
        selected = {key: task for key, task in selected.items() if key not in previous}
        manifest = {family: manifest[family] for family in sorted({x["family"] for x in selected.values()})}
        write_json("arc-mini-extra.json", selected)
        write_json("family-lock-extra.json", dict(candidate_families=manifest, candidates_sha256=digest(selected)))
        return
    print(write_json("arc-mini.json", selected), len(selected), flush=True)
    write_json("family-lock.json", dict(
        adaptation_families=sorted({task["family"] for task in adaptation.values()}),
        candidate_families=manifest, adaptation_sha256=digest(adaptation), candidates_sha256=digest(selected),
        qualification="source and exact ID screening; semantic overlap remains unresolved",
    ))


if __name__ == "__main__":
    main()
