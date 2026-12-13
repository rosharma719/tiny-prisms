"""Freeze ARC-to-language pilot splits and keep exposed and screened cases separate."""

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from atlas.iteration3.assets import ROOT
from atlas.iteration3.provenance import grid_area, json_files, smoke_cohort
from atlas.iteration3.transfer_data import digest

from .benchmark import OUT


@dataclass
class Case:
    id: str
    family: str
    panel: str
    task: dict


def save_ledger(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            json.dump(value, temp, indent=2)
            temp.write("\n")
            temp.flush()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def grid_text(grid):
    return "|".join("".join(str(x) for x in row) for row in grid)


def parse_grid(text):
    text = text.strip()
    text = text.removesuffix(";")
    rows = text.split("|")
    if (
        not 1 <= len(rows) <= 30
        or not 1 <= len(rows[0]) <= 30
        or any(
            len(row) != len(rows[0]) or not set(row) <= set("0123456789")
            for row in rows
        )
    ):
        return None
    return [[int(d) for d in row] for row in rows]


def question(case, tool=None):
    demos = case.task["train"]
    query = case.task["test"][0]["input"]
    prompt = "Infer the shared transformation. Return only the output grid; use digits, | between rows, and ; at the end.\n"
    prompt += "".join(
        f"Input: {grid_text(p['input'])}\nOutput: {grid_text(p['output'])};\n"
        for p in demos
    )
    if tool is not None:
        prompt += f"An ARC solver suggests: {grid_text(tool)};\n"
    return prompt + f"Input: {grid_text(query)}\nOutput:"


def gold(case):
    return case.task["test"][0]["output"]


def cost(task):
    return sum(grid_area(p["input"]) for p in task["train"] + task["test"]) + sum(
        grid_area(p["output"]) for p in task["train"]
    )


def flatten(tasks, panel):
    return [
        Case(f"{key}:{i}", key, panel, {"train": task["train"], "test": [pair]})
        for key, task in tasks.items()
        for i, pair in enumerate(task["test"])
    ]


def build():
    official = ROOT / "upstream/arc-agi-2/data"
    train = json_files(official / "training")
    public = json_files(official / "evaluation")
    # Reuse the original ARC-AGI-2 hardware diagnostic IDs to enable a replay.
    exposed = flatten(smoke_cohort(8), "arc2-public-exposed")
    examples = sorted(
        [
            c
            for c in flatten(train, "arc2-interface-fit")
            if cost(c.task) <= 800 and grid_area(gold(c)) <= 140
        ],
        key=lambda c: c.id,
    )
    by_family = {}
    for c in examples:
        by_family.setdefault(c.family, c)
    fit = random.Random(411720).sample(list(by_family.values()), 48)
    screened = json.loads((ROOT / "transfer/arc-mini-screened.json").read_text())
    matches = json.loads((ROOT / "transfer/semantic-overlap.json").read_text())[
        "families"
    ]
    locked = json.loads((ROOT / "transfer/family-lock-screened.json").read_text())
    if digest(screened) != locked["candidates_sha256"]:
        raise RuntimeError(
            "ARC-TGI fixture disagrees with its archived provenance lock"
        )
    selected = {}
    for key, task in sorted(screened.items()):
        family = task["family"]
        if family in matches and not matches[family]["matches"]:
            selected.setdefault(family, Case(key, family, "arc-tgi-screened", task))
    holdout = list(selected.values())
    families = [{c.family for c in slab} for slab in (fit, exposed, holdout)]
    if any(a & b for i, a in enumerate(families) for b in families[i + 1 :]):
        raise RuntimeError("Family overlap in the graft pilot")
    ledger = {
        "official_public_tasks": len(public),
        "official_public_queries": sum(len(t["test"]) for t in public.values()),
        "holdout_scope": "ID, archived-instance and RE-ARC verifier screen; remaining semantic overlap is possible",
        "fit": [asdict(c) for c in fit],
        "test": [asdict(c) for c in exposed + holdout],
    }
    save_ledger(OUT / "arc-graft-splits.json", ledger)
    return fit, exposed + holdout


def load():
    ledger = json.loads((OUT / "arc-graft-splits.json").read_text())
    return [Case(**row) for row in ledger["fit"]], [
        Case(**row) for row in ledger["test"]
    ]


def laptop_panel(fit, test):
    ordered = sorted(fit, key=lambda c: (cost(c.task), c.id))[:12]
    chosen = []
    for panel, count in (("arc2-public-exposed", 4), ("arc-tgi-screened", 6)):
        by_family = {}
        for case in sorted(test, key=lambda c: (cost(c.task), c.id)):
            if case.panel == panel:
                by_family.setdefault(case.family, case)
        chosen.extend(list(by_family.values())[:count])
    return ordered, chosen


if __name__ == "__main__":
    source, target = build()
    print(
        len(source),
        {
            tag: sum(c.panel == tag for c in target)
            for tag in sorted({c.panel for c in target})
        },
    )
