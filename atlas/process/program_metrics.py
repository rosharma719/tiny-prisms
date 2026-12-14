"""Publish the compact per-seed metrics from the controlled research program."""

import argparse
import json
from pathlib import Path

from atlas.stage2.common import write_results

LEDGERS = (
    "theta-compatibility", "sequential", "representations", "representations-cpu-matched",
    "neural-transfer-44", "neural-transfer-45", "neural-transfer-46",
)


def metrics(value, path=()):
    if isinstance(value, dict):
        if set(value) == {"correct", "total"}:
            yield {"metric": "/".join(path), **value}
        else:
            for key, item in value.items():
                if key not in {"settings", "seed", "family", "shared_programs"}:
                    yield from metrics(item, (*path, key))
    elif isinstance(value, list) and path and path[-1] in {"stages", "audit"}:
        for index, item in enumerate(value):
            yield from metrics(item, (*path, item.get("family", str(index))))
    elif type(value) in (float, int):
        yield {"metric": "/".join(path), "value": value}


def rows(folder):
    for name in LEDGERS:
        report = json.loads((folder / f"{name}.json").read_text())
        runs = report.get("runs", [report])
        for run in runs:
            seed = run.get("seed", report.get("settings", {}).get("seed"))
            for measure in metrics(run):
                # Keep every field present so Arrow infers the same schema regardless of row order.
                yield {"experiment": name, "seed": seed, "correct": None,
                       "total": None, "value": None, **measure}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs/process"))
    parser.add_argument("--out", type=Path, default=Path("runs/process/research-program.parquet"))
    args = parser.parse_args()
    write_results(args.out, list(rows(args.runs)))
    print(args.out)


if __name__ == "__main__":
    main()
