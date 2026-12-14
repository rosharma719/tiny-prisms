"""Theta embeddings of the zoo: released Theta-200M and a randomly initialized Theta (control).

Each network is embedded three ways: the full state dict; the census block's 13 core tensors
(census networks only); and the 11 core tensors shared with the compare-first block (census and
compare-first networks). The embedding is the encoder's posterior mean averaged over valid weight
tokens, the convention of `atlas.thetabridge.embed`.

    runs/emergence/theta-env/bin/python -m atlas.census.embed
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from safetensors.torch import load_file
from theta import WeightSpacePipeline
from theta.lape import layer_string
from theta.modeling import ThetaModel

from .lape import OUTPUT as LAPE_DIR
from .lape import THETA, THETA_REVISION
from .zoo import load, shared_core

OUT = Path("runs/census")
RANDOM_SEED = 95_000


class Weights(torch.nn.Module):
    """A module whose state dict is a given set of named tensors."""

    def __init__(self, state):
        super().__init__()
        self.tensors = state

    def state_dict(self, *args, **kwargs):  # noqa: ARG002
        return dict(self.tensors)


def table():
    strings = json.loads((LAPE_DIR / "cold-attention.json").read_text())
    return dict(zip(strings, load_file(LAPE_DIR / "cold-attention.safetensors")["embeddings"], strict=True))


@torch.inference_mode()
def embedding(pipe, state, vectors):
    lape = {k: vectors[layer_string(k, tuple(v.shape))] for k, v in state.items()}
    windows = pipe.prepare_state(state, lape)
    latents = pipe.encode(Weights(state), lape=lape).latents
    valid = [latent[window.mask.any(-1)] for latent, window in zip(latents, windows, strict=True)]
    return torch.cat(valid).float().mean(0).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    released = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    control = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    torch.manual_seed(RANDOM_SEED)
    control.model = ThetaModel(released.model.config).eval()
    assert not torch.equal(next(control.model.parameters()), next(released.model.parameters()))
    vectors = table()
    nets = load()
    census = [n for n in nets if n.block == "census"]
    core = shared_core(census)
    shared = shared_core(census + [n for n in nets if n.block == "compare_first"])
    views = {
        "full": lambda n: n.state,
        "core": lambda n: {k: n.state[k] for k in core} if n.block == "census" else None,
        "shared": lambda n: {k: n.state[k] for k in shared} if n.block in ("census", "compare_first") else None,
    }
    result = {"names": [n.name for n in nets], "core": core, "shared": shared}
    started = perf_counter()
    for view, pick in views.items():
        for encoder, pipe in (("theta", released), ("theta_random", control)):
            rows = []
            for n in nets:
                state = pick(n)
                rows.append(None if state is None else embedding(pipe, state, vectors))
            width = next(r for r in rows if r is not None).shape[0]
            result[f"{encoder}/{view}"] = np.stack([r if r is not None else np.full(width, np.nan) for r in rows])
            print(view, encoder, f"{perf_counter() - started:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "theta-embeddings.npz", **{k: np.asarray(v) for k, v in result.items()})


if __name__ == "__main__":
    main()
