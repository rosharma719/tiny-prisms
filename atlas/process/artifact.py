"""Save, load, and run standalone array specialists without Theta or the compiler."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from .models import ARCHITECTURES, Specialist
from .tasks import CELLS, VALUES

FORMAT = "tiny-prisms-array-v1"
TARGETS = {architecture.name: architecture for architecture in ARCHITECTURES}


def save_specialist(specialist, path):
    path = Path(path)
    weights = specialist.weights.detach().cpu().contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        pending = Path(folder) / path.name
        save_file({"weights": weights}, pending,
                  metadata={"format": FORMAT, "architecture": specialist.architecture.name})
        pending.replace(path)


def load_specialist(path):
    with safe_open(path, framework="pt", device="cpu") as artifact:
        metadata = artifact.metadata() or {}
        if metadata.get("format") != FORMAT or metadata.get("architecture") not in TARGETS:
            raise ValueError("unrecognized array specialist format or architecture")
        architecture = TARGETS[metadata["architecture"]]
        weights = artifact.get_tensor("weights")
    if (weights.ndim != 2 or not len(weights) or weights.shape[1] != architecture.count
            or not weights.is_floating_point() or not torch.isfinite(weights).all()):
        raise ValueError("invalid weights for array specialist")
    return Specialist(architecture, weights.float()).eval()


def parse_states(text):
    states = json.loads(text)
    if not isinstance(states, list) or not states or any(
        not isinstance(row, list) or len(row) != CELLS
        or any(type(value) is not int or not 0 <= value < VALUES for value in row)
        for row in states
    ):
        raise ValueError(f"expected nonempty rows of {CELLS} integers from 0 to {VALUES - 1}")
    return torch.tensor(states, dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--states", required=True, help="JSON array of states")
    parser.add_argument("--start", type=int, default=0)
    args = parser.parse_args()
    try:
        model = load_specialist(args.artifact)
        states = parse_states(args.states)
        if not 0 <= args.start < len(model.weights):
            raise ValueError("start must be the index of a transition in the specialist")
    except (ValueError, OSError, SafetensorError) as exc:
        parser.error(str(exc))
    with torch.inference_mode():
        trace = model(states, args.start).argmax(-1).tolist()
    print(json.dumps({"outputs": [row[-1] for row in trace], "trace": trace}))


if __name__ == "__main__":
    main()
