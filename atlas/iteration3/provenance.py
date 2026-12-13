"""Build a deterministic ARC smoke cohort and audit its donor exposure."""

import hashlib
import json
from zipfile import ZipFile

from .assets import ROOT


def json_files(folder):
    return {p.stem: json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))}


def read_trm_data():
    folder = ROOT / "upstream/trm/kaggle/combined"
    return {s: json.loads((folder / f"arc-agi_{s}_challenges.json").read_text())
            for s in ("training2", "evaluation2", "concept")}


def catalog():
    with ZipFile(ROOT / "assets/mdlarc/arc2-family-full-counts-v1-20261024-r1.zip") as archive:
        return json.loads(archive.read("family_catalog.json"))["families"]


def original_test_pair_overlap(public, families):
    matches, total = 0, 0
    with ZipFile(ROOT / "assets/mdlarc/arc2-family-full-counts-v1-20261024-r1.zip") as archive:
        for key, task in public.items():
            family = families.get(f"arc2_eval/{key}", {})
            originals = [i for i in family.get("instances", []) if i["kind"] == "original"]
            released_pairs = [pair for row in originals
                              for pair in json.loads(archive.read(row["path"]))["test"]]
            matches += sum(pair in released_pairs for pair in task["test"])
            total += len(task["test"])
    return {"matching": matches, "total": total}


def grid_area(grid):
    return len(grid) * len(grid[0])


def rearc_cohort(count):
    """Sample released generated instances from shared and ID-unmatched parent groups."""
    families = catalog()
    ancestors = set(families)
    ancestors.update(ancestor for row in families.values() for ancestor in row["ancestors"])
    mdlarc_ids = {node.rsplit("/", 1)[-1] for node in ancestors}
    trm_ids = set().union(*read_trm_data().values())
    tasks, groups = {}, {}
    with ZipFile(ROOT / "upstream/re-arc/re_arc.zip") as archive:
        paths = {entry.rsplit("/", 1)[1].removesuffix(".json"): entry for entry in archive.namelist()
                 if entry.startswith("re_arc/tasks/") and entry.endswith(".json")}
        groups_by_id = {
            "shared_parent_id": paths.keys() & trm_ids & mdlarc_ids,
            "unmatched_parent_id": paths.keys() - (trm_ids | mdlarc_ids),
        }
        for group, parents in groups_by_id.items():
            for key in sorted(parents)[:count]:
                pairs = json.loads(archive.read(paths[key]))
                # Pack short examples for the laptop using input geometry only.
                ordered = sorted(range(len(pairs)), key=lambda i: (grid_area(pairs[i]["input"]), i))
                unique_inputs = {}
                for i in ordered:
                    signature = tuple(map(tuple, pairs[i]["input"]))
                    unique_inputs.setdefault(signature, i)
                *demos, query = list(unique_inputs.values())[:4]
                tasks[key] = {"train": [pairs[i] for i in demos], "test": [pairs[query]]}
                groups[key] = dict(group=group, demo_indices=demos, query_index=query)
    return tasks, groups


def smoke_cohort(count=8):
    public = json_files(ROOT / "upstream/arc-agi-2/data/evaluation")
    trm = read_trm_data()
    families = catalog()
    shared = [key for key in public if key in trm["evaluation2"] and f"arc2_eval/{key}" in families]

    def length(key):
        task = public[key]
        return (sum(grid_area(p["input"]) + grid_area(p["output"]) for p in task["train"])
                + sum(grid_area(p["input"]) for p in task["test"]))

    return {key: public[key] for key in sorted(shared, key=lambda key: (length(key), key))[:count]}


def main():
    public = json_files(ROOT / "upstream/arc-agi-2/data/evaluation")
    trm = read_trm_data()
    families = catalog()
    source_ids = {node for node in families}
    source_ids.update(ancestor for family in families.values() for ancestor in family["ancestors"])
    cohort = smoke_cohort()
    concept_dir = ROOT / "upstream/conceptarc/corpus"
    concept_ids = {p.stem for p in concept_dir.glob("*/*.json")}
    with ZipFile(ROOT / "upstream/re-arc/re_arc.zip") as archive:
        rearc_ids = {entry.rsplit("/", 1)[1].removesuffix(".json") for entry in archive.namelist()
                     if entry.startswith("re_arc/tasks/") and entry.endswith(".json")}
    mdlarc_parent_ids = {entry.rsplit("/", 1)[-1] for entry in source_ids}
    trm_task_ids = set().union(*trm.values())
    report = {
        "arc2_public_count": len(public),
        "trm_public_demo_overlap": len(public.keys() & trm["evaluation2"].keys()),
        "trm_public_training_or_concept_id_overlap":
            len(public.keys() & (trm["training2"].keys() | trm["concept"].keys())),
        "trm_recipe": {s: len(tasks) for s, tasks in trm.items()},
        "mdlarc_released_families": len(families),
        "mdlarc_released_instances": sum(len(f["instances"]) for f in families.values()),
        "mdlarc_public_direct_family_overlap": sum(f"arc2_eval/{key}" in families for key in public),
        "mdlarc_public_direct_or_ancestor_overlap": sum(f"arc2_eval/{key}" in source_ids for key in public),
        "mdlarc_public_test_pairs_in_released_originals": original_test_pair_overlap(public, families),
        "conceptarc_families": sorted(p.name for p in concept_dir.iterdir() if p.is_dir()),
        "conceptarc_tasks_with_trm_recipe_ids": {
            "matching": len(concept_ids & trm["concept"].keys()), "total": len(concept_ids),
        },
        "rearc_exact_source_id_audit": {
            "parents": len(rearc_ids), "trm_recipe_matches": len(rearc_ids & trm_task_ids),
            "mdlarc_catalog_matches": len(rearc_ids & mdlarc_parent_ids),
            "unmatched_by_both": sorted(rearc_ids - (trm_task_ids | mdlarc_parent_ids)),
        },
        "smoke": [
            {"task": key, "test_pairs": len(task["test"]),
             "sha256_canonical_task": hashlib.sha256(
                 json.dumps(task, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
             "trm": "public-task demonstrations in training recipe",
             "mdlarc": "family in released training catalog",
             "mdlarc_family_instances": len(families[f"arc2_eval/{key}"]["instances"])}
            for key, task in cohort.items()
        ],
    }
    output = json.dumps(report, indent=2)
    (ROOT / "provenance.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
