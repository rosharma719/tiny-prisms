"""Summarize exact outcomes, clustered uncertainty and the two alignment gates."""

import json
from collections import Counter, defaultdict
from itertools import product
from math import sqrt
from statistics import mean

from . import OUT, save
from .factorial import classify, summary


def wilson(successes, n):
    if n == 0:
        return None
    z = 1.959964
    rate = successes / n
    denominator = 1 + z * z / n
    mid = rate + z * z / (2 * n)
    half = z * sqrt(rate * (1 - rate) / n + z * z / (4 * n * n))
    return (max(0, (mid - half) / denominator), min(1, (mid + half) / denominator))


def group(rows, arms):
    return {
        arm: {
            "outcomes": dict(Counter(classify(row[arm]) for row in rows)),
            "wilson_95": wilson(
                sum("alternate" in row[arm]["matches"] for row in rows), len(rows)
            ),
        }
        for arm in arms
    }


def exact_families(effects):
    """Sign-flip the paired family mean effects and weight families equally."""
    if not effects:
        return None
    effect = sum(effects)
    simulated = [
        sum(sign * delta for sign, delta in zip(signs, effects, strict=True))
        for signs in product((-1, 1), repeat=len(effects))
    ]
    return {
        "families": len(effects),
        "difference": effect / len(effects),
        "exact_p": sum(abs(x) >= abs(effect) - 1e-12 for x in simulated)
        / len(simulated),
        "min_two_sided_p": 2 / len(simulated),
    }


def analyze(treatment, controls, families):
    breakdown = {}
    effects = {control: {} for control in controls}
    for family, records in families.items():
        tested = [row for row in records if treatment in row]
        paired = {control: summary(tested, treatment, control) for control in controls}
        breakdown[family] = {
            "tested": len(tested),
            "groups": group(tested, [treatment, *controls]),
            "paired": paired,
        }
        for control, pair in paired.items():
            if tested:
                effects[control][family] = (
                    pair["treatment_only"] - pair["control_only"]
                ) / len(tested)
    return {
        "families": breakdown,
        "all_families": {
            control: exact_families(list(by_family.values()))
            for control, by_family in effects.items()
        },
        "withheld": {
            control: exact_families(
                [effect for family, effect in by_family.items() if family != "panel"]
            )
            for control, by_family in effects.items()
        },
    }


def recipient_panels(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["panel"]].append(row)
    panels = {}
    for panel, records in groups.items():
        outcomes = [row["greedy"] for row in records if "greedy" in row]
        panels[panel] = {
            "forced": {
                "exact": sum(row["forced"]["exact"] for row in records),
                "n": len(records),
            },
            "greedy": {
                "exact": sum(row["exact"] for row in outcomes),
                "n": len(outcomes),
                "unparsed": sum(row["answer"] is None for row in outcomes),
                "cap_reached": sum(row["cap_reached"] for row in outcomes),
            },
        }
    return panels


def evidence_panels(loops):
    result = {}
    for depth, records in loops.items():
        groups = defaultdict(list)
        for row in records:
            for condition in row["conditions"]:
                groups[row["family"], condition["votes"]].append(condition)
        summary = {}
        for (family, pattern), rows in groups.items():
            summary.setdefault(family, {})[pattern] = {
                "n": len(rows),
                "original_exact": sum(row["original_exact"] for row in rows),
                "alternate_exact": sum(row["alternate_exact"] for row in rows),
                "mean_first_color_log_odds": mean(
                    row["first_color_log_odds"] for row in rows
                ),
            }
        result[depth] = summary
    return result


def main():
    replication = json.loads((OUT / "replication.json").read_text())["families"]
    baseline = analyze("patched", ("noise", "identity"), replication)
    for family, rows in replication.items():
        baseline["families"][family]["proposed"] = len(rows)
        baseline["families"][family]["qualified"] = sum(
            all(r["controls"].values()) for r in rows
        )
    report = {"replication": baseline}
    if (OUT / "das.json").is_file():
        das = json.loads((OUT / "das.json").read_text())
        negatives = ("random_subspace", "noise", "shuffled", "identity")
        contrasts = analyze("das", (*negatives, "full"), das["confirmation"])
        panel = contrasts["families"].get("panel")
        if panel and panel["tested"]:
            n = panel["tested"]
            hit_rate = panel["groups"]["das"]["outcomes"].get("alternate", 0) / n
            scene_gate = hit_rate >= 0.60 and all(
                (
                    panel["paired"][control]["treatment_only"]
                    - panel["paired"][control]["control_only"]
                )
                / n
                >= 0.10
                and panel["paired"][control]["exact_p"] < 0.05
                for control in negatives
            )
            family_gate = scene_gate and all(
                contrasts["withheld"][control]
                and contrasts["withheld"][control]["difference"] > 0
                and contrasts["withheld"][control]["exact_p"] < 0.05
                for control in negatives
            )
            contrasts["gates"] = {
                "scene_rate": hit_rate,
                "scene_gate": scene_gate,
                "family_gate": family_gate,
            }
        report["das"] = contrasts
    if (OUT / "das-reverse.json").is_file():
        reverse = json.loads((OUT / "das-reverse.json").read_text())
        report["das_reverse"] = analyze(
            "das",
            ("full", "random_subspace", "noise", "shuffled", "identity"),
            reverse["confirmation"],
        )
    report["qualification"] = {}
    for path in OUT.glob("qualification-*.json"):
        checkpoint = json.loads(path.read_text())
        report["qualification"][checkpoint["model"]] = recipient_panels(
            checkpoint["rows"]
        )
    if (OUT / "chronology.json").is_file():
        chronology = json.loads((OUT / "chronology.json").read_text())
        report["chronology"] = evidence_panels(chronology["loops"])
    save("statistics", report)


if __name__ == "__main__":
    main()
