"""Run released Theta on selected donor weights with matched perturbation controls."""

import argparse
import json
from pathlib import Path
import resource
from time import perf_counter
from unittest.mock import patch

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
import torch
from theta import WeightSpacePipeline
from theta.lape import LAYER_PROMPT, layer_string

from .assets import MANIFEST, ROOT, verify
from .donors import load_mdlarc, load_mdlarc_checkpoint, load_trm, mdlarc_prefix_evaluator, run_mdlarc, run_trm
from .provenance import smoke_cohort
from ..thetabridge.lape import GGUF_FILE, GGUF_REPO, Producer

PARAMETERS = {
    "trm": ("inner.L_level.layers.0.self_attn.o_proj.weight", "inner.lm_head.weight"),
    "mdlarc": ("blocks.2.attention.target_demo_gate.weight", "lm_head.weight"),
}
LAPE_ASSET = MANIFEST["assets"][GGUF_REPO]
LAPE_REVISION = LAPE_ASSET["revision"]
LAPE_PATH = ROOT / "donor-lape.safetensors"


def prepare_lape():
    report = json.loads((ROOT.parent.parent / "configs/theta_lape/validation.json").read_text())
    if not report["passed"] or report["repo"] != GGUF_REPO or report["file"] != GGUF_FILE:
        raise ValueError("The local LAPE producer did not pass its reference validation")
    names = []
    for donor in PARAMETERS:
        if donor == "trm":
            model = load_trm(torch.device("cpu"))
            shapes = {key: tuple(model.get_parameter(key).shape) for key in PARAMETERS[donor]}
            del model
        else:
            state = load_mdlarc_checkpoint()["model_state"]
            shapes = {key: tuple(state[key].shape) for key in PARAMETERS[donor]}
            del state
        names.extend(layer_string(key, shape) for key, shape in shapes.items())
    path = hf_hub_download(GGUF_REPO, GGUF_FILE, revision=LAPE_REVISION, token=False)
    verify(Path(path), LAPE_ASSET["files"][0])
    with patch("atlas.thetabridge.lape.hf_hub_download", return_value=path):
        producer = Producer(threads=3)
    try:
        vectors = producer([LAYER_PROMPT + name for name in names])
    finally:
        producer.close()
    save_file(dict(zip(names, vectors.unbind(), strict=True)), LAPE_PATH)
    print(f"Wrote {len(names)} donor LAPE vectors to {LAPE_PATH}")


@torch.no_grad()
def compare(pipe, model, evaluate, donor, prefix_only=False):
    lape_table = load_file(LAPE_PATH)
    original_outputs = evaluate()
    results = {"original": original_outputs, "weights": {}}
    for key in PARAMETERS[donor]:
        weight = model.get_parameter(key)
        original = weight.detach().cpu().clone()
        sample = torch.nn.Linear(original.shape[1], original.shape[0], bias=False)
        sample.weight.copy_(original.float())
        lape = {"weight": lape_table[layer_string(key, tuple(original.shape))]}
        started = perf_counter()
        encoded = pipe.encode(sample, lape=lape, batch_size=4)
        encode_seconds = perf_counter() - started
        reconstructed = pipe.decode(encoded, lape=lape, batch_size=4).state_dict["weight"]
        seconds = perf_counter() - started
        dtype = original.dtype
        reconstructed = reconstructed.to(dtype)
        target_norm = (reconstructed.float() - original.float()).norm()
        left, singular, right = torch.linalg.svd(original.float(), full_matrices=False)
        rank = max(1, original.numel() // (4 * sum(original.shape)))
        generator = torch.Generator().manual_seed(316)
        directions = [torch.randn(original.shape, generator=generator) for _ in range(3)]
        controls = {
            "theta": reconstructed,
            "svd": (left[:, :rank] * singular[:rank]) @ right[:rank],
            **{f"matched_noise_{i}": original.float() + noise * (target_norm / noise.norm())
               for i, noise in enumerate(directions)},
        }
        row = results["weights"].setdefault(key, dict(
            shape=list(original.shape), svd_rank=rank, encode_seconds=encode_seconds,
            round_trip_seconds=seconds, latent_elements=sum(t.numel() for t in encoded.latents),
            lape=f"{GGUF_REPO}@{LAPE_REVISION}", conditions={},
        ))
        try:
            for name, proposed in controls.items():
                weight.copy_(proposed)
                relative_error = ((weight.detach().cpu().float() - original.float()).norm()
                                  / original.float().norm()).item()
                outputs = evaluate()
                agreement = sum(a["prediction"] == b["prediction"] for a, b in zip(original_outputs, outputs))
                metrics = dict(relative_error=relative_error, agreement=agreement, rows=outputs)
                if prefix_only:
                    baseline = torch.tensor([r["log_probabilities"] for r in original_outputs])
                    changed = torch.tensor([r["log_probabilities"] for r in outputs])
                    metrics["mean_kl_from_original"] = (baseline.exp() * (baseline - changed)).sum(-1).mean().item()
                row["conditions"][name] = metrics
                print(f"{key} {name} error={relative_error:.4f} "
                      f"exact={sum(r['exact'] for r in outputs)}/{len(outputs)}", flush=True)
        finally:
            weight.copy_(original)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("donor", choices=(*PARAMETERS, "prepare-lape"))
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    parser.add_argument("--full-grid", action="store_true", help="Run mdlARC autoregressive decoding")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.donor == "prepare-lape":
        prepare_lape()
        return
    tasks = smoke_cohort(args.count)
    device = torch.device(args.device)
    started = perf_counter()
    pipe = WeightSpacePipeline.from_pretrained(ROOT / "assets/theta", local_files_only=True)
    prefix_only = args.donor == "mdlarc" and not args.full_grid
    if args.donor == "trm":
        model = load_trm(device)

        def evaluate():
            return run_trm(model, tasks, [4], device)
    elif prefix_only:
        model = load_mdlarc(load_mdlarc_checkpoint(), 6, device)
        evaluate = mdlarc_prefix_evaluator(model, tasks, device)
    else:
        model = load_mdlarc(load_mdlarc_checkpoint(), 6, device)

        def evaluate():
            return run_mdlarc(model, tasks, device, 96)
    results = compare(pipe, model, evaluate, args.donor, prefix_only)
    results["wall_seconds"] = perf_counter() - started
    results["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    results["functional_device"] = args.device
    results["functional_metric"] = "first_output_color_exact" if prefix_only else "full_grid_exact"
    suffix = "-fullgrid" if args.full_grid else ""
    (ROOT / f"theta-{args.donor}-{args.device}-count{args.count}{suffix}.json").write_text(
        json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
