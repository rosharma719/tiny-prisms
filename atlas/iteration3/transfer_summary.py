"""Summarize paired family-level evidence for the iteration 3 pilot."""

from collections import defaultdict
import json
from random import Random
from statistics import mean

from .transfer_data import OUT, write_json


def units(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"]].append(row)
    return groups


def macro(rows, key):
    grouped = units(rows)
    return mean(mean(row[key] for row in family) for family in grouped.values())


def contrast(left, right, field):
    a, b = units(left), units(right)
    if a.keys() != b.keys():
        raise ValueError("Family sets differ across conditions")
    effects = []
    for key in sorted(a):
        records_a = {(r["key"], r["shots"]): r[field] for r in a[key]}
        records_b = {(r["key"], r["shots"]): r[field] for r in b[key]}
        if records_a.keys() != records_b.keys():
            raise ValueError("Family evidence shots differ across conditions")
        effects.append(mean(records_a[i] - records_b[i] for i in records_a))
    random = Random(41804)
    interval = sorted(mean(random.choices(effects, k=len(effects))) for _ in range(4000))
    return dict(families=len(effects), mean=mean(effects), ci95=[interval[100], interval[3899]])


def main():
    path = OUT / "smollm2-seed41803"
    reports = {}
    for p in sorted(path.glob("T?.json")):
        report = json.loads(p.read_text())
        if report.get("rows"):
            reports[p.stem] = report
    conditions = {}
    contrasts = {}
    for name, report in reports.items():
        domains = {}
        for domain in sorted({r["domain"] for r in report["rows"]}):
            rows = [r for r in report["rows"] if r["domain"] == domain]
            domains[domain] = dict(family_macro_exact=macro(rows, "exact"), family_macro_nll=macro(rows, "nll"),
                                   shots={shots: macro([r for r in rows if r["shots"] == shots], "exact")
                                          for shots in sorted({r["shots"] for r in rows})},
                                   families=len(units(rows)), trials=len(rows))
        conditions[name] = dict(domains=domains, **{k: v for k, v in report.items() if k != "rows"})
    if "T4" in reports:
        for control in ("T2", "T5"):
            if control not in reports:
                continue
            contrasts[control] = {}
            for domain in conditions["T4"]["domains"]:
                left, right = ([r for r in reports[c]["rows"] if r["domain"] == domain]
                               for c in ("T4", control))
                contrasts[control][domain] = {field: contrast(left, right, field) for field in ("exact", "nll")}
    result = dict(conditions=conditions, trained_alignment_contrasts=contrasts)
    write_json("recipient-summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
