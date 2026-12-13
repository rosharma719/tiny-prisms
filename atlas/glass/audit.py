"""Verify stored matched views, split isolation, and specialist provenance."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from atlas.stage3 import tasks

from .benchmark import KNOWN, OUT, digest, transitions, unpack
from .qualify import decode


def check_row(row):
    checked = []
    for view in row["views"]:
        scenes, starts, labels, aliases = decode(row, view)
        if list(map(digest, scenes)) != row["scene_hashes"]:
            raise ValueError(f"Scene digest mismatch in {row['id']}/{view}")
        native = np.stack([transitions(scene) for scene in scenes])
        known = tasks.solutions(native[None], starts[None], KNOWN)[0]
        agrees = (known[:-1] == labels[:, None]).all(axis=0)
        possible = [aliases[i] for i in sorted(set(map(int, known[-1, agrees])))]
        if (
            possible != row["verifier"]["possible_answers"]
            or int(agrees.sum()) != row["verifier"]["compatible_rules"]
        ):
            raise ValueError(f"Invalid verifier ledger in {row['id']}/{view}")
        programs = (tuple(row["program"]),)
        truth = tasks.solutions(native[None], starts[None], programs)[0, :, 0]
        if (
            truth[:-1].tolist() != labels.tolist()
            or aliases[truth[-1]] != row["answer"]
        ):
            raise ValueError(f"Invalid program outcome in {row['id']}/{view}")
        checked.append(view)
    return checked


def stage3_stream(seed=0):
    """Rebuild the documented primitive and controller fitting streams."""
    for step in range(1, 451):
        cards, _ = tasks.scenes(np.random.default_rng([50000, seed, step]), 48)
        yield from cards
    for step in range(1, 126):
        yield from (
            tasks.episodes(np.random.default_rng([54000, seed, step]), 16, "train")
            .cards.flatten(0, 1)
            .numpy()
        )


def verify_file(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Manifest checksum mismatch for {path}")


def functional_splits(subset_programs):
    """Probe program equivalence across all start cells of independent witness scenes."""
    n = 128
    _, matrices = tasks.scenes(np.random.default_rng(384922), n)
    expanded = np.repeat(matrices, tasks.ENTITIES, axis=0)
    starts = np.tile(np.arange(tasks.ENTITIES), n)
    programs = (*KNOWN, (tasks.NOVEL,))
    outputs = tasks.solutions(expanded[None], starts[None], programs)[0].astype(
        np.uint8
    )
    signatures = {
        rule: outputs[:, index].tobytes() for index, rule in enumerate(programs)
    }
    fitted = {
        signatures[rule]
        for rule in subset_programs["specialist"] | subset_programs["recipient"]
    }
    for split in ("composition", "depth", "constructible", "new-operation"):
        if fitted.intersection(signatures[rule] for rule in subset_programs[split]):
            raise ValueError(
                f"An evaluation program is behaviorally indistinguishable from fitting on {split}"
            )
    return {
        "witness_scenes": n,
        "starts_per_scene": tasks.ENTITIES,
        "programs": len(programs),
        "distinct_signatures": len(set(signatures.values())),
    }


def evidence_curve(rows):
    counts = [Counter() for _ in range(tasks.DEMONSTRATIONS + 1)]
    for row in rows:
        view = next(iter(row["views"]))
        scenes, starts, labels, _ = decode(row, view)
        native = np.stack([transitions(scene) for scene in scenes])
        candidates = tasks.solutions(native[None], starts[None], KNOWN)[0]
        matched = candidates[:-1] == labels[:, None]
        for n, counts_at_n in enumerate(counts):
            survives = matched[:n].all(axis=0)
            distinct_answers = len(set(candidates[-1, survives].tolist()))
            counts_at_n["compatible_programs"] += int(survives.sum())
            counts_at_n["unique_answer"] += distinct_answers == 1
            counts_at_n["outside_grammar"] += distinct_answers == 0
    return [
        {"demonstrations": n, "n": len(rows), **values}
        for n, values in enumerate(counts)
    ]


def audit(folder, archive=True):
    data = json.loads((folder / "manifest.json").read_text())
    counts = Counter()
    scenes_seen = set()
    subset_programs = {}
    curves = {}
    for split, spec in data["splits"].items():
        path = folder / (split + ".jsonl")
        verify_file(path, spec["sha256"])
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if (
            len(rows) != spec["n"]
            or Counter(row["verifier"]["status"] for row in rows) != spec["statuses"]
        ):
            raise ValueError(f"Incorrect cohort counts in {split}")
        subset_programs[split] = {tuple(row["program"]) for row in rows}
        if split in ("fresh", "composition", "new-operation"):
            curves[split] = evidence_curve(rows)
        for row in rows:
            counts.update(check_row(row))
            if scenes_seen.intersection(row["scene_hashes"]):
                raise ValueError(f"Repeated scene in {split}")
            scenes_seen.update(row["scene_hashes"])
    fitted = subset_programs["specialist"] | subset_programs["recipient"]
    for split in ("composition", "depth", "constructible", "new-operation"):
        if fitted.intersection(subset_programs[split]):
            raise ValueError(f"Fitting includes a held-out program from {split}")
    path = folder / "factorial.json"
    verify_file(path, data["factorial"]["sha256"])
    factorial = json.loads(path.read_text())
    for pair in factorial:
        base, counter, donors = (
            pair[name] for name in ("recipient", "counterfactual", "donors")
        )
        if (
            base["scene_hashes"] != counter["scene_hashes"]
            or len(set(pair["answers"].values())) != 3
        ):
            raise ValueError("Factorial recipient scenes or outcomes fail matching")
        counts.update(check_row(counter))
        for row in (base, *donors.values()):
            counts.update(check_row(row))
            if scenes_seen.intersection(row["scene_hashes"]):
                raise ValueError(f"Reused factorial scene in {row['id']}")
            scenes_seen.update(row["scene_hashes"])
        for name, row in donors.items():
            different_rule = row["program"] != base["program"]
            different_answer = row["answer"] != base["answer"]
            if (different_rule, different_answer) != (name[0] == "1", name[1] == "1"):
                raise ValueError("Factorial arm disagrees with its outcome contract")
    report = {
        "unique_scenes": len(scenes_seen),
        "views_verified": dict(counts),
        "factorial": len(factorial),
        "functional_overlap": functional_splits(subset_programs),
        "evidence_curves": curves,
    }
    if archive:
        overlap = matched = 0
        for card in stage3_stream():
            overlap += digest(unpack(card)) in scenes_seen
            matched += 1
        if overlap:
            raise ValueError(f"{overlap} matches to the archived fitting stream")
        report["specialist_seed_zero_fitting_stream"] = {
            "scenes_checked": matched,
            "overlap": overlap,
        }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=OUT)
    args = p.parse_args()
    report = audit(args.data)
    (args.data / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
