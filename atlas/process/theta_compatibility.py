"""Qualify the released Theta binary separately from functional preservation scores."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path

import torch

from .neural_teacher import timed
from .teacher_weights import ArrayMLP, pack_mlp
from .weight_comparison import measure, teacher_panel
from .tasks import Lab


def qualify(pipe, lape, teachers):
    """Require exact source packing and a finite, schema-preserving native decode."""
    model = ArrayMLP().eval()
    rebuilt = []
    details = []
    for source in teachers:
        model.set_packed(source)
        schema = model.state_dict()
        torch.testing.assert_close(pack_mlp(schema), source, rtol=0, atol=0)
        encoded = pipe.encode(model, lape=lape)
        latent = torch.stack(encoded.latents)
        if not torch.isfinite(latent).all():
            raise ValueError("Theta produced a nonfinite latent")
        decoded = pipe.decode(encoded, lape=lape).state_dict
        if decoded.keys() != schema.keys():
            raise ValueError("Theta changed the teacher state-dict keys")
        for key, reference in schema.items():
            tensor = decoded[key]
            if tensor.shape != reference.shape or tensor.dtype != reference.dtype:
                raise ValueError(f"Theta changed the shape or dtype of {key}")
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Theta produced nonfinite values for {key}")
        model.load_state_dict(decoded, strict=True)
        weights = pack_mlp(model.state_dict())
        if torch.equal(weights, source):
            raise ValueError("decoded weights equal the supplied reference; round trip is unaudited")
        details.append({"shape": list(latent.shape),
                        "relative_l2": ((source - weights).norm() / source.norm()).item()})
        rebuilt.append(weights)
    return torch.stack(rebuilt), details


def main():
    from theta import WeightSpacePipeline

    from atlas.thetabridge.lape import THETA, THETA_REVISION, lape_for, load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/process/theta-compatibility.json"))
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.set_defaults(seed=44, programs=1, pairs=1, queries=32, shots=12, teacher_steps=180)
    args = parser.parse_args()
    torch.set_num_threads(2)
    lab = Lab()
    panel, teachers, _ = teacher_panel(lab, args)
    pipe = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    pipe.to(args.device)
    (decoded, audit), cost = timed(qualify, pipe, lape_for(ArrayMLP(), load("process-mlp")), teachers)
    report = {
        "checkpoint": THETA, "revision": THETA_REVISION, "package": version("wsl-theta"),
        "torch": torch.__version__, "device": args.device, "audit": audit, "cost": cost,
        "teacher": measure(lab, teachers, teachers, panel),
        "reconstruction": measure(lab, decoded, teachers, panel),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Qualified {len(audit)} native round trips at {THETA_REVISION}")
    print(args.out)


if __name__ == "__main__":
    main()
