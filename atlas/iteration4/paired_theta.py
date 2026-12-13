"""Compare actual Theta latent displacement with linear compression of the same delta."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from theta import WeightSpacePipeline
from theta.lape import LAYER_PROMPT, layer_string
from transformers import AutoTokenizer

from atlas.iteration3.assets import ROOT, verify
from atlas.iteration3.reconstruct import LAPE_ASSET, LAPE_REVISION
from atlas.thetabridge.lape import GGUF_FILE, GGUF_REPO, Producer

from .paired import BASE, DONOR, OUT, load, problems, rank, save

KEY = "model.layers.23.self_attn.k_proj.weight"
LAPE = OUT / "paired-lape.safetensors"


def read_delta():
    with (
        safe_open(BASE / "model.safetensors", framework="pt") as base,
        safe_open(DONOR / "model.safetensors", framework="pt") as donor,
    ):
        a, b = (item.get_tensor(KEY).float() for item in (base, donor))
    if a.shape != b.shape:
        raise ValueError(f"Different sizes for {KEY}")
    return a, b


def prepare():
    validation = json.loads(Path("configs/theta_lape/validation.json").read_text())
    if (
        not validation["passed"]
        or validation["repo"] != GGUF_REPO
        or validation["file"] != GGUF_FILE
    ):
        raise ValueError("Use reference-validated LAPE producer")
    base, _ = read_delta()
    description = layer_string(KEY, tuple(base.shape))
    path = hf_hub_download(GGUF_REPO, GGUF_FILE, revision=LAPE_REVISION, token=False)
    verify(Path(path), LAPE_ASSET["files"][0])
    with patch("atlas.thetabridge.lape.hf_hub_download", return_value=path):
        producer = Producer(threads=3)
    try:
        (vector,) = producer([LAYER_PROMPT + description])
    finally:
        producer.close()
    OUT.mkdir(exist_ok=True)
    save_file({description: vector}, LAPE)


@torch.inference_mode()
def run(device):
    a, b = read_delta()
    true_delta = b - a
    d = layer_string(KEY, tuple(a.shape))
    lape = {"weight": load_file(LAPE)[d]}
    pipe = WeightSpacePipeline.from_pretrained(
        ROOT / "assets/theta", local_files_only=True
    )
    coefficients = None
    started = perf_counter()
    decoded = []
    latents = []
    for matrix in (a, b):
        module = torch.nn.Linear(a.size(1), a.size(0), bias=False)
        module.weight.copy_(matrix)
        z = pipe.encode(module, lape=lape, batch_size=4)
        latents.append(torch.stack([v.cpu() for v in z.latents]))
        count = sum(v.numel() for v in z.latents)
        if coefficients is not None and count != coefficients:
            raise ValueError("Theta tokenization changed between endpoints")
        coefficients = count
        decoded.append(
            pipe.decode(z, lape=lape, batch_size=4).state_dict["weight"].float()
        )
    theta_time = perf_counter() - started
    displacement = latents[1] - latents[0]
    theta_delta = decoded[1] - decoded[0]
    started = perf_counter()
    u, s, v = torch.linalg.svd(true_delta, full_matrices=False)
    dims = [min(len(s), k) for k in (8, 32, 64, max(1, coefficients // sum(a.shape)))]
    retained_energy = {
        k: s[:k].square().sum().item() / s.square().sum().item()
        for k in sorted(set(dims))
    }
    matched = dims[-1]
    lowrank = (u[:, :matched] * s[:matched]) @ v[:matched]
    linear_time = perf_counter() - started
    del pipe
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = load(DONOR, device)
    target = model.get_parameter(KEY)
    masks = {
        "full_update": true_delta,
        "zero_update": torch.zeros_like(true_delta),
        "theta_displacement": theta_delta,
        "budget_matched_svd": lowrank,
    }
    results = {}
    try:
        for name, delta in masks.items():
            target.copy_(a + delta)
            rows = rank(model, tokenizer, problems(), device)
            results[name] = {
                "relative_error": (delta - true_delta).norm().item()
                / true_delta.norm().item(),
                "cosine": F.cosine_similarity(
                    delta.flatten(), true_delta.flatten(), dim=0
                ).item(),
                "measured_rows": rows,
            }
            print(
                name,
                sum(x["exact"] for x in rows),
                results[name]["relative_error"],
                flush=True,
            )
    finally:
        target.copy_(b)
    save(
        "paired-theta.json",
        {
            "tensor": KEY,
            "shape": list(a.shape),
            "latent_delta_norm": displacement.norm().item(),
            "latent_coefficients": coefficients,
            "svd_rank": matched,
            "svd_coefficients": matched * sum(a.shape),
            "svd_update_energy": retained_energy,
            "theta_wall_seconds": theta_time,
            "svd_wall_seconds": linear_time,
            "lape_revision": LAPE_REVISION,
            "results": results,
            "endpoint": "single-tensor GSM8K ranking preservation inside released reasoning model",
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "probe"])
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.mode == "prepare":
        prepare()
    else:
        run(torch.device(args.device))


if __name__ == "__main__":
    main()
