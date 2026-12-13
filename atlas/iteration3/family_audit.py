"""Check source lineage and exact/transformed pair overlap for donor candidates."""

import argparse
from collections import defaultdict
import hashlib
import json
from zipfile import ZipFile

from .assets import ROOT
from .provenance import catalog, read_trm_data
from .transfer_data import OUT, digest, donor_ids, pairs, write_json


def packed(grid):
    return bytes((len(grid), len(grid[0]), *(x for row in grid for x in row)))


def pair_key(pair):
    return packed(pair["input"]) + packed(pair["output"])


def geometry_key(pair):
    def invariant(grid):
        shape = tuple(sorted((len(grid), len(grid[0]))))
        counts = [0] * 10
        for row in grid:
            for pixel in row:
                counts[pixel] += 1
        return shape, tuple(sorted(counts))
    return invariant(pair["input"]), invariant(pair["output"])


def symmetries(grid):
    for _ in range(4):
        yield grid
        yield tuple(row[::-1] for row in grid)
        grid = tuple(zip(*grid[::-1]))


def canonical(pair):
    choices = []
    for left, right in zip(symmetries(pair["input"]), symmetries(pair["output"]), strict=True):
        colors = {}
        parts = []
        for grid in (left, right):
            normalized = [[colors.setdefault(pixel, len(colors)) for pixel in row] for row in grid]
            parts.append(packed(normalized))
        choices.append(b"".join(parts))
    return min(choices)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", action="store_true")
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    if args.lock:
        families, accepted = {}, {}
        for suffix in ("", "-extra"):
            lock = json.loads((OUT / f"family-lock{suffix}.json").read_text())
            audit = json.loads((OUT / f"family-audit{suffix}.json").read_text())
            source = json.loads((OUT / f"arc-mini{suffix}.json").read_text())
            if lock["candidates_sha256"] != digest(source):
                raise ValueError("Candidate lock and dataset disagree")
            for key, task in source.items():
                family = task["family"]
                if family in audit["failed"]:
                    continue
                if family in families or len(families) < 30:
                    accepted[key] = task
                    families[family] = lock["candidate_families"][family]
        if len(families) != 30 or len(accepted) != 300:
            raise ValueError(f"Only {len(families)} screened families qualify")
        write_json("arc-mini-screened.json", accepted)
        write_json("family-lock-screened.json", dict(candidate_families=families,
                                                     candidates_sha256=digest(accepted)))
        print(f"Locked {len(families)} families and {len(accepted)} queries")
        return
    suffix = "-extra" if args.extra else ""
    tasks = json.loads((OUT / f"arc-mini{suffix}.json").read_text())
    lock = json.loads((OUT / f"family-lock{suffix}.json").read_text())
    candidate_by_exact = defaultdict(set)
    candidate_by_geometry = defaultdict(set)
    for task in tasks.values():
        for pair in pairs(task):
            candidate_by_exact[pair_key(pair)].add(task["family"])
            candidate_by_geometry[geometry_key(pair)].add((canonical(pair), task["family"]))
    records = defaultdict(list)
    counts = defaultdict(int)

    def examine(pair, source, origin, dihedral=False):
        counts["pairs"] += 1
        exact = candidate_by_exact.get(pair_key(pair), ())
        for family in exact:
            records[family].append((source, origin, "exact"))
        if dihedral:
            counts["original_pairs_canonical_checked"] += 1
            options = candidate_by_geometry.get(geometry_key(pair), ())
            if options:
                signature = canonical(pair)
                for key, family in options:
                    if signature == key and family not in exact:
                        records[family].append((source, origin, "symmetry_or_palette"))

    for split, rows in read_trm_data().items():
        solution_path = ROOT / f"upstream/trm/kaggle/combined/arc-agi_{split}_solutions.json"
        solutions = json.loads(solution_path.read_text())
        for origin, task in rows.items():
            for pair in task["train"]:
                examine(pair, f"trm:{split}:demos", origin, True)
            if split != "evaluation2":
                for pair, output in zip(task["test"], solutions[origin], strict=True):
                    examine(dict(input=pair["input"], output=output), f"trm:{split}:queries", origin, True)

    seen = set()
    with ZipFile(ROOT / "assets/mdlarc/arc2-family-full-counts-v1-20261024-r1.zip") as archive:
        for key, family in catalog().items():
            for item in family["instances"]:
                path = item["path"]
                if path in seen:
                    continue
                seen.add(path)
                original = item["kind"] == "original"
                task = json.loads(archive.read(path))
                for pair in pairs(task):
                    examine(pair, f"mdlarc:{item['kind']}", key, original)
    blocked = donor_ids()
    audit = {}
    for family, row in lock["candidate_families"].items():
        source = ROOT / "upstream/arc-tgi" / row["source"]
        with source.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        audit[family] = dict(source_sha256_matches=actual == row["sha256"],
                             parent_id_overlap=family.removeprefix("task") in blocked,
                             pair_overlaps=sorted(set(records[family])))
    failed = [family for family, row in audit.items() if row["pair_overlaps"]
              or row["parent_id_overlap"] or not row["source_sha256_matches"]]
    write_json(f"family-audit{suffix}.json", dict(
        pairs_checked=dict(counts), unique_mdlarc_payloads=len(seen), failed=failed, families=audit,
        scope="Exact pairs over released donor sources; geometric and palette equivalence over original tasks",
        unresolved="Rule equivalence, undocumented model exposure and full transformed synthetic overlap",
    ))
    print("Families passing automated audit", len(audit)-len(failed), "/", len(audit),
          "comparisons", dict(counts), flush=True)


if __name__ == "__main__":
    main()
