"""Run an exploratory process-reconstruction pilot with matched intervention controls."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .models import ARCHITECTURES, ProcessAutoencoder, local_transitions, rollout
from .tasks import Lab

CONDITIONS = {"full": "causal", "without_causal": "trace", "direct_io": "io"}


def loss(logits, target):
    return F.cross_entropy(logits.flatten(0, -2), target.flatten())


def fit(lab, evidence, args, seed, *, causal_loss=None, episodes=None):
    if causal_loss is None:
        causal_loss = evidence == "causal"
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = ProcessAutoencoder()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for step in range(args.steps):
        if episodes is None:
            indices = torch.randint(len(lab.train), (args.batch,), generator=rng)
            programs = lab.train[indices]
            support, trace, interventions, effects = lab.sample(
                programs, args.shots, args.train_queries, rng
            )
            continuation = lab.suffix(programs, interventions[:, :, 1], start=1) if causal_loss else None
        else:
            support, trace, interventions, effects, continuation = episodes(rng)
        code = model.encoder(support, evidence)
        architecture = step % len(ARCHITECTURES)
        targets = [(ARCHITECTURES[architecture].transition, model.weights(code, architecture))]
        if evidence != "io":
            targets.append((model.executor, code))
        objectives = []
        for transition, parameters in targets:
            predictions = rollout(transition, parameters, trace[:, :, 0])
            objective = loss(predictions[:, :, -1], trace[:, :, -1])
            if evidence != "io":
                objective = objective + loss(predictions[:, :, :-1], trace[:, :, 1:-1])
                objective = objective + loss(
                    local_transitions(transition, parameters, trace[:, :, :-1]), trace[:, :, 1:]
                )
            if causal_loss:
                objective = objective + loss(local_transitions(transition, parameters, interventions), effects)
                objective = objective + loss(
                    rollout(transition, parameters, interventions[:, :, 1], start=1)[:, :, -1],
                    continuation,
                )
            objectives.append(objective)
        optimizer.zero_grad()
        torch.stack(objectives).mean().backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
    return model.eval()


def fit_per_program(architecture, support, steps, distilled, seed, paired, *, causal=False):
    """Train independent, random-init specialists on the same support budget."""
    rng = torch.Generator().manual_seed(seed)
    count = len(support) // 2 if paired else len(support)
    initial = torch.randn(count, support.shape[2], architecture.count, generator=rng) * 0.15
    if paired:
        initial = initial.repeat_interleave(2, dim=0)
    weights = nn.Parameter(initial)
    optimizer = torch.optim.Adam([weights], lr=0.03)
    for _ in range(steps):
        predictions = rollout(architecture.transition, weights, support[:, :, 0, 0])
        objective = loss(predictions[:, :, -1], support[:, :, -1, 1])
        if distilled:
            objective = objective + loss(
                local_transitions(architecture.transition, weights, support[:, :, :, 0]),
                support[:, :, :, 1],
            )
        if causal:
            objective = objective + loss(
                local_transitions(architecture.transition, weights, support[:, :, :, 2]),
                support[:, :, :, 3],
            )
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
    return weights.detach()


@torch.no_grad()
def scores(lab, transition, parameters, programs, trace, interventions, paired):
    inputs, target = trace[:, :, 0], trace[:, :, -1]
    predictions = rollout(transition, parameters, inputs).argmax(-1)
    restart = interventions[:, :, 1]
    continuation = rollout(transition, parameters, restart, start=1)[:, :, -1].argmax(-1)
    gold = lab.suffix(programs, restart, start=1)
    exact = (continuation == gold).all(-1)
    result = {
        "output_exact": (predictions[:, :, -1] == target).all(-1),
        "trace_exact": (predictions == trace[:, :, 1:]).all(dim=(-1, -2)),
        "intervention_exact": exact,
    }
    if paired:
        # Both programs must produce their respective answers for the same edited state.
        result["pair_both_exact"] = exact.unflatten(0, (-1, 2)).all(dim=1)
        result["pair_prediction_differs"] = (
            continuation[::2] != continuation[1::2]
        ).any(dim=-1)
    return {name: {"correct": int(values.sum()), "total": values.numel()}
            for name, values in result.items()}


def evaluate(lab, models, args, seed):
    rng = torch.Generator().manual_seed(seed + 100_000)
    results = defaultdict(dict)
    for panel, population in lab.panels.items():
        paired = panel == "identical_traces"
        if paired:
            indices = torch.randperm(len(lab.pairs), generator=rng)[:args.eval_programs // 2]
            programs = lab.pairs[indices].flatten(0, 1)
        else:
            indices = torch.randperm(len(population), generator=rng)[:args.eval_programs]
            programs = population[indices]
        support, trace, interventions, _ = lab.sample(
            programs, args.shots, args.eval_queries, rng, evaluation=True, paired=paired
        )
        for name, model in models.items():
            with torch.no_grad():
                code = model.encoder(support, CONDITIONS[name])
                if name != "direct_io":
                    results[panel][f"{name}/executor"] = scores(
                        lab, model.executor, code, programs, trace, interventions, paired
                    )
                for index, arch in enumerate(ARCHITECTURES):
                    weights = model.weights(code, index)
                    results[panel][f"{name}/{arch.name}"] = scores(
                        lab, arch.transition, weights, programs, trace, interventions, paired
                    )
        for arch in ARCHITECTURES:
            controls = ("scratch", "distillation", "causal_distillation") if paired else (
                "scratch", "distillation"
            )
            for name in controls:
                weights = fit_per_program(
                    arch, support, args.adapt_steps, name != "scratch", seed, paired,
                    causal=name == "causal_distillation",
                )
                results[panel][f"{name}/{arch.name}"] = scores(
                    lab, arch.transition, weights, programs, trace, interventions, paired
                )
    return dict(results)


@torch.no_grad()
def export_specialists(lab, model, args, seed):
    """Save two standalone specialists for the first program in the familiar panel."""
    program = lab.panels["familiar_primitives"][:1]
    rng = torch.Generator().manual_seed(seed + 200_000)
    support, trace, _, _ = lab.sample(program, args.shots, 8, rng, evaluation=True)
    code = model.encoder(support, "causal")[0]
    directory = args.export_dir / str(seed)
    directory.mkdir(parents=True, exist_ok=True)
    for index, architecture in enumerate(ARCHITECTURES):
        specialist = model.compile(code, index)
        torch.save(specialist.state_dict(), directory / f"{architecture.name}.pt")
    examples = {
        "program": [lab.ops[op].name for op in program[0]],
        "inputs": trace[0, :, 0].tolist(),
        "expected": trace[0, :, -1].tolist(),
    }
    (directory / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--shots", type=int, default=12)
    parser.add_argument("--train-queries", type=int, default=6)
    parser.add_argument("--eval-queries", type=int, default=32)
    parser.add_argument("--eval-programs", type=int, default=64)
    parser.add_argument("--adapt-steps", type=int, default=80)
    parser.add_argument("--seeds", type=int, nargs="+", default=[44, 45, 46])
    parser.add_argument("--out", type=Path, default=Path("runs/process/pilot.json"))
    parser.add_argument("--export-dir", type=Path)
    args = parser.parse_args()
    if (min(args.steps, args.batch, args.shots, args.train_queries, args.eval_queries,
            args.adapt_steps) < 1 or args.eval_programs < 2 or args.eval_queries > 125
            or args.shots + args.train_queries > 500):
        parser.error("use positive budgets, at least two evaluation programs, at most 125 "
                     "evaluation queries, and at most 500 training examples per episode")
    torch.set_num_threads(1)
    lab = Lab()
    settings = vars(args).copy()
    settings.pop("out")
    settings.pop("export_dir")
    report = {"settings": settings, "train_programs": len(lab.train),
              "panel_sizes": {name: len(programs) for name, programs in lab.panels.items()},
              "runs": []}
    for seed in args.seeds:
        models = {}
        for name, evidence in CONDITIONS.items():
            print(f"seed {seed}: fitting {name}", flush=True)
            models[name] = fit(lab, evidence, args, seed)
        print(f"seed {seed}: evaluating specialists and fitting controls", flush=True)
        report["runs"].append({"seed": seed, "panels": evaluate(lab, models, args, seed)})
        if args.export_dir is not None:
            export_specialists(lab, models["full"], args, seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
