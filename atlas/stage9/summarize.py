"""Summarize proof qualification, including the fixed numerical interface controls."""

import argparse
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from ..stage2.common import write_results
from .train import CAPACITY_GAP, OUTPUT, TARGET


def read(folder, name):
    return pq.read_table(folder / f"{name}.parquet").to_pylist()


def summarise(folder):
    groups = defaultdict(list)
    for source in ("tune", "confirm", "primitives", "witness_control"):
        for row in read(folder, source):
            if row["set"] == "test":
                groups[source, row.get("method", row.get("task")), row["width"], row.get("rate"), row["seed"]].append(row)
    rows = []
    for (source, method, width, rate, seed), values in groups.items():
        pairs = [row["paired_accuracy"] for row in values if row["paired_accuracy"] is not None]
        verdicts = [row["verdict_accuracy"] for row in values if row["verdict_accuracy"] is not None]
        rows.append({"source": source, "method": method, "width": width, "rate": rate, "seed": seed,
                     "minimum_paired": min(pairs) if pairs else None, "minimum_exact": min(row["accuracy"] for row in values),
                     "minimum_verdict": min(verdicts) if verdicts else None,
                     "local_affine": values[0].get("local_affine_accuracy"), "threshold": TARGET,
                     "pairs_passed": bool(pairs and min(pairs) >= TARGET)})
    write_results(folder / "summary.parquet", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    rows = summarise(args.output)
    wide = [row for row in rows if row["source"] == "confirm" and row["width"] == 48]
    qualified = bool(wide and all(row["pairs_passed"] for row in wide))
    print(f"Unassisted wide qualification: {sum(row['pairs_passed'] for row in wide)}/{len(wide)} "
          f"at {TARGET:.0%} minimum paired accuracy")
    print(f"Required size separation for a transfer trial: {CAPACITY_GAP:.0%}; wide prerequisite {qualified}")


if __name__ == "__main__":
    main()
