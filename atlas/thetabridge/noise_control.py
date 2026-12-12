"""Exploratory control for section 1c: does Theta's reconstruction error damage reasoning less than
unstructured perturbations of the same size?

For each checkpoint, the Theta residual R_t = W_theta - W for every tensor t is compared with
  * Gaussian noise rescaled to ||R_t|| exactly (per tensor), and
  * the entries of R_t randomly permuted within the tensor (same error distribution, structure destroyed),
with several draws of each. Validation suite only; the held-out test suite is untouched.

    PYTHONPATH=. runs/emergence/theta-env/bin/python -m atlas.thetabridge.noise_control
"""

import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from theta import WeightSpacePipeline

from ..stage2.common import write_results
from ..stage9.extended import EXAMPLES
from ..stage9.model import Reasoner
from ..stage9.tasks import take
from ..stage9.train import suite
from .lape import THETA, THETA_REVISION, lape_for, load
from .reconstruct import CHECKPOINTS, SELECTION, capabilities

OUTPUT = Path("runs/theta_feasibility")
DRAWS = 10


@torch.inference_mode()
def outputs(model, cases):
    """Sigmoid proof outputs for every node and witness, concatenated over the validation suite."""
    model.eval()
    values = []
    for batch in cases.values():
        for selected in torch.arange(len(batch.goal)).split(64):
            values.append(model.prove(take(batch, selected)).sigmoid().flatten())
    return torch.cat(values)


def divergence(p, q, eps=1e-6):
    """Mean binary KL(p || q) over all proof outputs."""
    p, q = p.clamp(eps, 1 - eps), q.clamp(eps, 1 - eps)
    return (p * (p / q).log() + (1 - p) * ((1 - p) / (1 - q)).log()).mean().item()


def build(width, state):
    model = Reasoner(width)
    model.load_state_dict(state)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--draws", type=int, default=DRAWS)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    pipe = WeightSpacePipeline.from_pretrained(THETA, revision=THETA_REVISION, local_files_only=True)
    table = load("stage9")
    validation = suite(92200, EXAMPLES)
    folder = OUTPUT / "decoded"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (run, step, phase) in enumerate(SELECTION):
        width = int(run.split("-w")[1].split("-")[0])
        original = torch.load(CHECKPOINTS / run / f"step{step:06d}.pt", weights_only=True)["model"]
        model = build(width, original)
        path = folder / f"{run}-step{step:06d}.safetensors"
        if path.exists():
            decoded = load_file(path)
        else:
            lape = lape_for(model, table)
            decoded = {k: v.float().contiguous() for k, v in pipe.decode(pipe.encode(model, lape=lape), lape=lape).state_dict.items()}
            save_file(decoded, path)
        residual = {k: decoded[k].float() - original[k].float() for k in original}
        reference = outputs(model, validation)
        variants = [("original", 0, original), ("theta", 0, {k: original[k] + residual[k] for k in original})]
        generator = torch.Generator().manual_seed(93000 + index)
        for draw in range(args.draws):
            gaussian, shuffled = {}, {}
            for key, value in residual.items():
                noise = torch.randn(value.shape, generator=generator)
                gaussian[key] = original[key] + noise * (value.norm() / noise.norm().clamp_min(1e-12))
                order = torch.randperm(value.numel(), generator=generator)
                shuffled[key] = original[key] + value.flatten()[order].reshape(value.shape)
            variants += [("gaussian", draw, gaussian), ("shuffled", draw, shuffled)]
        for condition, draw, state in variants:
            perturbed = build(width, state)
            rows.append({"run": run, "width": width, "step": step, "phase": phase, "condition": condition,
                         "draw": draw, "divergence": divergence(reference, outputs(perturbed, validation)),
                         **capabilities(perturbed, validation)})
        summary = {c: [r for r in rows if r["run"] == run and r["step"] == step and r["condition"] == c]
                   for c in ("original", "theta", "gaussian", "shuffled")}
        mean = lambda c, k: sum(r[k] for r in summary[c]) / len(summary[c])
        print(f"{run}@{step} ({phase}) paired: orig {mean('original', 'worst_paired'):.1%} theta "
              f"{mean('theta', 'worst_paired'):.1%} gauss {mean('gaussian', 'worst_paired'):.1%} shuf "
              f"{mean('shuffled', 'worst_paired'):.1%} | KL theta {mean('theta', 'divergence'):.4f} gauss "
              f"{mean('gaussian', 'divergence'):.4f} shuf {mean('shuffled', 'divergence'):.4f}", flush=True)
        write_results(OUTPUT / "noise_control.parquet", rows)


if __name__ == "__main__":
    main()
