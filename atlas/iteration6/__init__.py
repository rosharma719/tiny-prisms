"""Iteration 6 diagnostics for frozen reasoning models."""

import json
from pathlib import Path

OUT = Path("runs/iteration6")


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)
