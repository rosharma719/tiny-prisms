"""Audit the original factorial and test it on independently seeded rule families."""

import argparse
import json
from collections import Counter
from math import comb
from random import Random
from time import perf_counter

import torch

from atlas.iteration3.donor_transfer import score_batch
from atlas.iteration3.donors import load_mdlarc, load_mdlarc_checkpoint
from atlas.iteration3.trajectory import forward, patched
from atlas.iteration4.factorial import LOOPS, cached_choice, panel, trial
from atlas.iteration4.paired import OUT as ARCHIVE

from . import save

KEY = "different_rule_different_answer"
FAMILIES = ("panel", "reflection", "quarter-turn", "color-swap")


def transform(grid, family, rule, inverse=False):
    if family == "reflection":
        return grid[::-1] if rule else [row[::-1] for row in grid]
    if family == "quarter-turn":
        cols = [list(col) for col in zip(*grid, strict=True)]
        return cols[::-1] if rule != inverse else [col[::-1] for col in cols]
    colors = {2: (3, 4)[rule], (3, 4)[rule]: 2}
    return [[colors.get(cell, cell) for cell in row] for row in grid]


def fixtures(family, seed):
    if family == "panel":
        return trial(seed, ("horizontal", "vertical")[seed % 2])

    rng = Random(seed)
    orig_rule = seed % 2
    recipient_demo = [panel(rng) for _ in range(3)]
    donor_demo = [panel(rng) for _ in range(3)]
    while True:
        query = panel(rng)
        a, b = [transform(query, family, rule) for rule in (orig_rule, 1 - orig_rule)]
        c = panel(rng)
        if a != b and c not in (a, b):
            break

    def episode(demos, query, rule):
        def pair(grid):
            return {"input": grid, "output": transform(grid, family, rule)}

        return {"train": [pair(grid) for grid in demos], "test": [pair(query)]}

    original = episode(recipient_demo, query, orig_rule)
    alternate = episode(recipient_demo, query, 1 - orig_rule)
    arms = {}
    for different_rule in (False, True):
        rule = orig_rule ^ different_rule
        for same_answer in (True, False):
            answer = a if same_answer else c
            donor = episode(
                donor_demo, transform(answer, family, rule, inverse=True), rule
            )
            assert donor["test"][0]["output"] == answer
            label = f"{'different' if different_rule else 'same'}_rule_{'same' if same_answer else 'different'}_answer"
            arms[label] = (
                donor,
                {"original": a, "alternate": b, "donor": answer},
                int(different_rule),
            )
    return {"original": original, "alternate": alternate}, arms


def qualifies(model, family, seed, device):
    scenes, arms = fixtures(family, seed)
    labels = [*scenes, *arms]
    tasks = [*scenes.values(), *(arm[0] for arm in arms.values())]
    return dict(
        zip(
            labels,
            (row["exact"] for row in score_batch(model, tasks, device)),
            strict=True,
        )
    )


def classify(row):
    if row["matches"]:
        return row["matches"][0]
    return "other_grid" if row["prediction"] else "no_grid"


def summary(rows, treatment, control):
    counts = Counter(
        ("alternate" in r[treatment]["matches"], "alternate" in r[control]["matches"])
        for r in rows
    )
    wins, losses = counts[True, False], counts[False, True]
    n = wins + losses
    return {
        "n": len(rows),
        "outcomes": {
            arm: dict(Counter(classify(r[arm]) for r in rows))
            for arm in (treatment, control)
        },
        "both": counts[True, True],
        "treatment_only": wins,
        "control_only": losses,
        "neither": counts[False, False],
        "exact_p": min(
            1, 2 * sum(comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n
        ),
    }


def audit():
    cohorts, pooled = [], []
    for suffix in ("", "-720704"):
        qualification = json.loads(
            (ARCHIVE / f"mdlarc-factorial{suffix}.json").read_text()
        )
        rows = json.loads(
            (ARCHIVE / f"mdlarc-factorial-greedy{suffix}.json").read_text()
        )
        eligible = {
            r["seed"]
            for r in qualification["rows"]
            if r["controls"]["original"]
            and r["controls"]["alternate"]
            and all(r["controls"]["donors"].values())
        }
        assert (
            eligible
            == {r["seed"] for r in rows}
            == {r["seed"] for r in qualification["rows"] if "interventions" in r}
        )
        assert len(rows) == len(eligible) == qualification["eligible"]
        for r in rows:
            record = next(
                item for item in qualification["rows"] if item["seed"] == r["seed"]
            )
            _, arms = trial(r["seed"], record["axis"])
            answers = arms[KEY][1]
            for arm in ("patched", "noise", "identity"):
                raw = r[arm]
                assert raw["matches"] == [
                    label
                    for label, value in answers.items()
                    if raw["prediction"] == value
                ]
        pooled.extend(rows)
        cohorts.append(
            dict(
                proposed=len(qualification["rows"]),
                qualified=sorted(eligible),
                **summary(rows, "patched", "noise"),
            )
        )
    report = {
        "cohorts": cohorts,
        "noise": summary(pooled, "patched", "noise"),
        "identity": summary(pooled, "patched", "identity"),
    }
    save("audit", report)
    print(json.dumps(report), flush=True)


def full_patch(model, family, seed, device, condition=KEY, noise_offset=222):
    scenes, arms = fixtures(family, seed)
    receiver = scenes["original"]
    donor, answers, _ = arms[condition]
    _, _, base, positions = forward(model, receiver, device)
    _, _, source, _ = forward(model, donor, device)
    if source.shape != base.shape:
        raise ValueError("Native prefix token correspondence differs")
    generator = torch.Generator().manual_seed(seed + noise_offset)
    patches = {
        arm: patched(base, values, positions, LOOPS, "joint", noise)
        for arm, values, noise in (
            ("patched", source, None),
            ("noise", source, generator),
            ("identity", base, None),
        )
    }
    return {
        arm: cached_choice(model, receiver, answers, values, positions, device)
        for arm, values in patches.items()
    }


def replay(model, device):
    started = perf_counter()
    results = []
    for suffix in ("", "-720704"):
        archived = json.loads((ARCHIVE / f"mdlarc-factorial{suffix}.json").read_text())
        expected = {
            row["seed"]: row
            for row in json.loads(
                (ARCHIVE / f"mdlarc-factorial-greedy{suffix}.json").read_text()
            )
        }
        for row in archived["rows"]:
            seed = row["seed"]
            controls = row["controls"]
            prior = {
                "original": controls["original"],
                "alternate": controls["alternate"],
                **controls["donors"],
            }
            observed = qualifies(model, "panel", seed, device)
            result = {"seed": seed, "qualification_matches": prior == observed}
            if seed in expected and all(observed.values()):
                result["arm_replay"] = {
                    arm: v == expected[seed][arm]
                    for arm, v in full_patch(model, "panel", seed, device).items()
                }
            if prior != observed:
                result["expected_controls"] = prior
                result["observed_controls"] = observed
            results.append(result)
        save("audit-replay", {"rows": results, "seconds": perf_counter() - started})


def replication(model, device, count):
    started = perf_counter()
    report = {"families": {}, "seconds": 0}
    for index, family in enumerate(FAMILIES):
        seeds = range(905000 + 1000 * index, 905000 + 1000 * index + count)
        records = [
            {"seed": seed, "controls": qualifies(model, family, seed, device)}
            for seed in seeds
        ]
        report["families"][family] = records
        save("replication", report)
        eligible = [row for row in records if all(row["controls"].values())]
        print(f"{family}: {len(eligible)}/{len(records)} qualified", flush=True)
        for row in eligible:
            row.update(full_patch(model, family, row["seed"], device))
            report["seconds"] = perf_counter() - started
            save("replication", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["audit", "replay", "replicate"])
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--cases", type=int, default=64)
    args = parser.parse_args()
    if args.command == "audit":
        audit()
        return
    torch.set_num_threads(3)
    device = torch.device(args.device)
    model = load_mdlarc(load_mdlarc_checkpoint(), 6, device).requires_grad_(False)
    if args.command == "replay":
        replay(model, device)
    else:
        replication(model, device, args.cases)


if __name__ == "__main__":
    main()
