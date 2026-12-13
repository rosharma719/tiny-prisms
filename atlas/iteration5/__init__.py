"""Frozen-model diagnostics for Iteration 5."""

import json
from pathlib import Path

OUT = Path("runs/iteration5")


def save(name, result):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(result, indent=2) + "\n")
    staging.replace(path)
