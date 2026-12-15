"""Score fixed Gate 1 checkpoints on an independent BFS graph panel."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from atlas.census.simulator import DATA, KEYS, Graphs, build, evaluate, load_teacher, size_variance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    source = DATA / "bfs-causal-confirmation.npz"
    data = Graphs(*load_teacher(), args.device)
    with np.load(source) as panel:
        data.x["confirm"] = {key: torch.from_numpy(panel[key]) for key in KEYS}
        data.gold["confirm"] = torch.from_numpy(panel["gold"]).long()
    scale = size_variance(data, "confirm")
    results = {}
    for path in args.checkpoints:
        model = build(path.stem.split("-seed")[0]).to(args.device).eval()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        results[path.stem] = evaluate(model, data, "confirm", scale, interventions=256)
        temporary = args.out.with_suffix(".tmp")
        temporary.write_text(json.dumps(results, indent=2) + "\n")
        temporary.replace(args.out)


if __name__ == "__main__":
    main()
