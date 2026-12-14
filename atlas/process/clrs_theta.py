"""Apply the released Theta checkpoint to the native Cold Attention tensor layout."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors import numpy as arrays
from safetensors.torch import save_file

from .clrs_capture import TASKS, ZOO


def tensor_layout(state):
    """Map native dense kernels to (out, in), leaving lookup tables untransposed."""
    mapping = {}
    for key, value in state.items():
        prefix, _, leaf = key.rpartition("/")
        root = {"blk": "block", "in30": "item_encoder"}.get(prefix, prefix)
        stem = f"{root}." if root else ""
        if leaf in {"C", "E", "R"}:
            label = f"{stem}{leaf}_embedding.weight"
            transpose = False
        elif leaf.startswith("b") and f"{prefix + '/' if prefix else ''}{leaf[1:]}" in state:
            label = f"{stem}{leaf[1:]}.bias"
            transpose = False
        else:
            label = f"{stem}{leaf}.weight"
            transpose = value.ndim == 2
        mapping[key] = (label, transpose)
    if len({label for label, _ in mapping.values()}) != len(mapping):
        raise ValueError("checkpoint layout has colliding layer labels")
    return mapping


class Layout(torch.nn.Module):
    def __init__(self, state):
        super().__init__()
        self.mapping = tensor_layout(state)
        for native, (label, transpose) in self.mapping.items():
            module = self
            *parents, leaf = label.split(".")
            for part in parents:
                if not hasattr(module, part):
                    module.add_module(part, torch.nn.Module())
                module = getattr(module, part)
            tensor = state[native].T if transpose else state[native]
            module.register_parameter(leaf, torch.nn.Parameter(torch.from_numpy(tensor.copy()),
                                                                requires_grad=False))

    def native(self, state):
        reference = self.state_dict()
        if state.keys() != reference.keys():
            raise ValueError("Theta state dictionary does not match the native layout")
        out = {}
        for native, (label, transpose) in self.mapping.items():
            rebuilt = state[label]
            if (rebuilt.shape != reference[label].shape or rebuilt.dtype != reference[label].dtype
                    or not torch.isfinite(rebuilt).all()):
                raise ValueError(f"incompatible reconstructed tensor {label}")
            out[native] = (rebuilt.T if transpose else rebuilt).contiguous().cpu().numpy()
        return out


def main():
    from atlas.thetabridge.lape import OUTPUT, Producer, THETA, THETA_REVISION, lape_for, load
    from theta import WeightSpacePipeline
    from theta.lape import LAYER_PROMPT, layer_string

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zoo", type=Path, default=ZOO)
    parser.add_argument("--out", type=Path, default=Path("runs/process/clrs-theta-weights"))
    parser.add_argument("--seed", type=int, default=2)
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    torch.set_num_threads(2)
    sources = {name: arrays.load_file(args.zoo / "census" / name / f"seed{args.seed}" / "model.safetensors")
               for name in TASKS}
    layouts = {name: Layout(state) for name, state in sources.items()}
    lape_name = "clrs-reconstruction"
    if args.embed:
        validation = json.loads((OUTPUT / "validation.json").read_text())
        if not validation["passed"] or validation["theta_revision"] != THETA_REVISION:
            raise ValueError("the Theta LAPE producer needs a passing revision-matched validation")
        strings = sorted({layer_string(key, tuple(value.shape)) for layout in layouts.values()
                          for key, value in layout.state_dict().items()})
        producer = Producer()
        try:
            embeddings = producer([LAYER_PROMPT + value for value in strings])
        finally:
            producer.close()
        save_file({"embeddings": embeddings}, OUTPUT / f"{lape_name}.safetensors")
        (OUTPUT / f"{lape_name}.json").write_text(json.dumps(strings, indent=2) + "\n")
    table = load(lape_name)
    pipe = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    pipe.to(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    for name, layout in layouts.items():
        start = perf_counter()
        source = sources[name]
        assert all(np.array_equal(value, layout.native(layout.state_dict())[key])
                   for key, value in source.items())
        lape = lape_for(layout, table)
        encoded = pipe.encode(layout, lape=lape)
        if not torch.isfinite(torch.stack(encoded.latents)).all():
            raise ValueError(f"{name}: Theta produced nonfinite latents")
        decoded = layout.native(pipe.decode(encoded, lape=lape).state_dict)
        error_sq = sum(np.square(decoded[key] - value).sum() for key, value in source.items())
        source_sq = sum(np.square(value).sum() for value in source.values())
        if not error_sq:
            raise ValueError(f"{name}: Theta returned an exact weight copy")
        arrays.save_file(decoded, args.out / f"{name}-seed{args.seed}.safetensors")
        row = {"task": name, "seed": args.seed, "weight_relative_l2": float(np.sqrt(error_sq / source_sq)),
               "seconds": perf_counter() - start, "checkpoint_revision": THETA_REVISION}
        (args.out / f"{name}-seed{args.seed}.json").write_text(json.dumps(row, indent=2) + "\n")
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
