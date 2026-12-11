"""Train the primitive prior and two matched meta-learned adaptation methods."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import save_model
import torch
from torch import nn
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from .models import (ADAPTATION_STEPS, WIDTH, ConceptHead, Encoder, adapt, balanced_loss, encoder_work, head_work,
                     logits_with, metarates, weights)
from .tasks import META_FAMILIES, meta_examples, primitive_batch


OUTPUT = Path("runs/stage4")
SEEDS = (0, 1, 2)
META_METHODS = ("meta_transformer", "weight_space")


def save_checkpoint(module, folder, condition, seed):
    folder.mkdir(parents=True, exist_ok=True)
    save_model(module, folder / f"{condition}-{seed}.safetensors")


def primitive_loss(logits, labels, rng):
    # Only two independent pair judgments supervise attribute equality in each scene.
    # The source curriculum never asks for a partition or a complete equality matrix.
    equality = labels[..., 0].numpy()
    off_diagonal = ~np.eye(equality.shape[-1], dtype=bool)
    selected_logits, selected_labels = [], []
    for graph, true in zip(logits[..., 0], equality):
        for expected in (False, True):
            pairs = np.argwhere((true == expected) & off_diagonal)
            if len(pairs):
                i, j = pairs[rng.integers(len(pairs))]
                selected_logits.append(graph[i, j])
                selected_labels.append(expected)
    equality_loss = F.binary_cross_entropy_with_logits(torch.stack(selected_logits), torch.tensor(selected_labels).float())
    correspondence = balanced_loss(logits[..., 1], labels[..., 1])
    permutation = balanced_loss(logits[..., 2], labels[..., 2])
    return (equality_loss + correspondence + permutation) / 3


def train_source(args, seed, test):
    torch.manual_seed(60000 + seed)
    encoder = Encoder()
    primitive_head = nn.Linear(WIDTH, 3)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *primitive_head.parameters()], lr=0.003)
    rng = np.random.default_rng([60000, seed])
    supervision = np.random.default_rng([60001, seed])
    started = perf_counter()
    warmup = args.source_steps // 4
    for step in range(args.source_steps):
        batch = primitive_batch(rng, args.batch)
        optimizer.zero_grad(set_to_none=True)
        logits = primitive_head(encoder(batch.inputs))
        loss = (balanced_loss(logits[..., 2], batch.labels[..., 2]) if step < warmup
                else primitive_loss(logits, batch.labels, supervision))
        loss.backward()
        optimizer.step()
    elapsed = perf_counter() - started
    encoder.eval()
    with torch.no_grad():
        predicted = primitive_head(encoder(test.inputs)) > 0
    keep = ~torch.eye(test.inputs.shape[1], dtype=torch.bool)
    correct = predicted.eq(test.labels)[:, keep].float()
    labels = test.labels[:, keep]
    balanced = ((correct * labels).sum((0, 1)) / labels.sum((0, 1)) +
                (correct * ~labels).sum((0, 1)) / (~labels).sum((0, 1))) / 2
    save_checkpoint(encoder, args.output / "checkpoints", "primitive", seed)
    save_checkpoint(primitive_head, args.output / "checkpoints", "primitive_head", seed)
    total = args.source_steps * args.batch * 3 * (encoder_work(8) + 2 * 8**2 * WIDTH * 3)
    rows = [{"seed": seed, "method": "primitive", "phase": task, "balanced_accuracy": accuracy,
             "examples": args.source_steps * args.batch, "estimated_flops": total, "seconds": elapsed}
            for task, accuracy in zip(("equality", "correspondence", "permutations"), balanced.tolist())]
    print(f"Primitive prior seed {seed}: " + ", ".join(f"{result:.1%}" for result in balanced.tolist()), flush=True)
    return encoder.requires_grad_(False), rows


def train_meta(args, seed, encoder, method):
    torch.manual_seed(61000 + seed)
    head = ConceptHead()
    rates = metarates(head) if method == "weight_space" else None
    module = nn.ModuleDict({"head": head, "rates": rates}) if rates is not None else head
    optimizer = torch.optim.AdamW(module.parameters(), lr=0.003)
    rng = np.random.default_rng([61000, seed])
    started = perf_counter()
    scenes, work = 0, 0
    for _ in range(args.meta_steps):
        family = META_FAMILIES[int(rng.integers(len(META_FAMILIES)))]
        shots = int(rng.choice((1, 2, 4)))
        support = meta_examples(rng, shots, 8, family)
        query = meta_examples(rng, 4, 8, family)
        with torch.no_grad():
            support_encoded = encoder(support.inputs)
            query_encoded = encoder(query.inputs)
        optimizer.zero_grad(set_to_none=True)
        trained = adapt(head, weights(head), support_encoded, support.labels, log_rates=rates)
        balanced_loss(logits_with(head, trained, query_encoded), query.labels).backward()
        optimizer.step()
        scenes += shots + len(query.inputs)
        work += (shots + len(query.inputs)) * encoder_work(8) + 3 * head_work(8) * (ADAPTATION_STEPS * shots + len(query.inputs))
    save_checkpoint(module, args.output / "checkpoints", method, seed)
    print(f"{method} seed {seed}: {scenes} meta-training scenes", flush=True)
    return {"seed": seed, "method": method, "phase": "meta", "balanced_accuracy": None,
            "examples": scenes, "estimated_flops": work, "seconds": perf_counter() - started}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--source-steps", type=int, default=450)
    parser.add_argument("--meta-steps", type=int, default=250)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if min(args.source_steps, args.meta_steps, args.batch) < 1:
        parser.error("Training counts must be positive")
    cpu_setup()
    test = primitive_batch(np.random.default_rng(62000), 256)
    rows = []
    for seed in args.seeds:
        encoder, source = train_source(args, seed, test)
        rows.extend(source)
        rows.extend(train_meta(args, seed, encoder, method) for method in META_METHODS)
    write_results(args.output / "training.parquet", rows)


if __name__ == "__main__":
    main()
