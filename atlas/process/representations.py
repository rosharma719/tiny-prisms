"""A controlled weight/process fusion and predictive-state ablation."""

import argparse
import json
from pathlib import Path
from time import process_time

import torch
from torch import nn
from torch.nn import functional as F

from .experiment import loss
from .models import FEATURES, LATENT, ProcessAutoencoder, local_transitions, one_hot, rollout
from .neural_teacher import observe, train_reference
from .sequential import timed
from .tasks import STATES, Lab
from .teacher_weights import MLP
from .weight_comparison import measure, teacher_panel

MODALITIES = ("weight", "process", "hybrid")


class RepresentationCompiler(nn.Module):
    def __init__(self, teacher_weights):
        super().__init__()
        self.model = ProcessAutoencoder()
        self.weight_encoder = nn.Sequential(nn.Linear(MLP.count, 48), nn.GELU(),
                                            nn.Linear(48, LATENT))
        self.fuse = nn.Linear(2 * LATENT, LATENT)
        self.state = nn.Sequential(nn.Linear(FEATURES, LATENT), nn.LayerNorm(LATENT))
        self.advance = nn.GRUCell(LATENT, LATENT)
        self.read_state = nn.Linear(LATENT, FEATURES)
        self.register_buffer("weight_mean", teacher_weights.mean(dim=(0, 1, 2)))
        self.register_buffer("weight_scale", teacher_weights.std(dim=(0, 1, 2), unbiased=False).clamp_min(0.01))

    def codes(self, weights, support, modality, *, shuffle_weight=False, shuffle_process=False):
        layout = weights.shape[:-1] + (LATENT,)
        weight_code = weights.new_zeros(layout)
        process_code = weights.new_zeros(layout)
        if modality != "process":
            inputs = weights.roll(1, dims=0) if shuffle_weight else weights
            weight_code = self.weight_encoder((inputs - self.weight_mean) / self.weight_scale)
        if modality != "weight":
            inputs = support.roll(1, dims=0) if shuffle_process else support
            process_code = self.model.encoder(inputs, "causal")
        return self.fuse(torch.cat((weight_code, process_code), dim=-1))

    def latent_rollout(self, states, codes):
        batch, queries = states.shape[:2]
        shape = (batch, queries, LATENT)
        current = self.state(one_hot(states).flatten(-2)).reshape(-1, LATENT)
        predictions = []
        latents = []
        for code in codes.unbind(dim=1):
            repeated = code[:, None].expand(shape).reshape(-1, LATENT)
            current = self.advance(repeated, current)
            decoded = self.read_state(current).reshape(*states.shape, -1)
            predictions.append(decoded)
            latents.append(current.reshape(shape))
        return torch.stack(predictions, dim=2), torch.stack(latents, dim=2)

    def predictive_loss(self, codes, trace, edit, continuation):
        logits, hidden = self.latent_rollout(trace[:, :, 0], codes)
        expected = trace[:, :, 1:]
        embedded = self.state(one_hot(expected).flatten(-2))
        anchored = self.read_state(embedded).reshape_as(logits)
        edited_logits, _ = self.latent_rollout(edit, codes[:, 1:])
        return (loss(logits, expected) + loss(anchored, expected)
                + F.mse_loss(hidden, embedded.detach()) + loss(edited_logits[:, :, -1], continuation))


def draw_episode(lab, weights, args, rng):
    sample_count = args.shots + args.train_queries
    order = torch.rand((len(weights), len(lab.train_inputs)), generator=rng).argsort(dim=-1)
    starts = STATES[lab.train_inputs[order[:, :sample_count]]]
    observations = observe(MLP, weights, starts, rng)
    support, query = observations.split((args.shots, args.train_queries), dim=1)
    trace = torch.cat((query[:, :, :1, 0], query[:, :, :, 1]), dim=2)
    edited = query[:, :, :, 2]
    continuation = rollout(MLP.transition, weights, edited[:, :, 1], start=1)[:, :, -1].argmax(-1)
    return support, trace, edited, query[:, :, :, 3], continuation


def train(lab, population, modality, predictive, args, seed):
    start = process_time()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed + 630_000)
    model = RepresentationCompiler(population)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    for update in range(1, args.steps + 1):
        ids = torch.randint(len(population), (args.batch,), generator=generator)
        implementation = torch.randint(2, ids.shape, generator=generator)
        weights = population[ids, implementation]
        support, trace, edits, effects, continuation = draw_episode(lab, weights, args, generator)
        code = model.codes(weights, support, modality)
        compiled = model.model.weights(code, 0)
        predicted = rollout(MLP.transition, compiled, trace[:, :, 0])
        other = local_transitions(MLP.transition, compiled, edits)
        loss_from_weights = loss(predicted, trace[:, :, 1:]) + loss(other, effects)
        if predictive:
            loss_from_weights = loss_from_weights + 0.4 * model.predictive_loss(
                code, trace, edits[:, :, 1], continuation
            )
        optimizer.zero_grad()
        loss_from_weights.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        if args.cpu_budget is not None and process_time() - start >= args.cpu_budget:
            break
    return model.eval(), update


def counts(exact):
    return {"correct": int(exact.sum()), "total": exact.numel()}


def alignment(left, right, programs):
    unlike = programs != programs.roll(1, dims=0)
    same = F.cosine_similarity(left, right, dim=-1)
    different = F.cosine_similarity(left, right.roll(1, dims=0), dim=-1)
    return {"same_mean": float(same.mean()), "different_mean": float(different[unlike].mean()),
            "comparison_slots": int(unlike.sum())}


@torch.no_grad()
def evaluate(model, lab, modality, predictive, evaluation):
    panel, teachers, support, alternate, second_support = evaluation
    code = model.codes(teachers, support, modality)
    alternate_code = model.codes(alternate, second_support, modality)
    compiled = model.model.weights(code, 0)
    result = {"compiled": measure(lab, compiled, teachers, panel)}
    programs = torch.cat([values[1] for values in panel.values()])
    result["alignment"] = alignment(code, alternate_code, programs)
    if modality == "hybrid":
        mismatched = model.codes(teachers, support, modality, shuffle_weight=True)
        swapped = model.model.weights(mismatched, 0)
        result["mismatched_weights"] = measure(lab, swapped, teachers, panel)
        mismatched = model.codes(teachers, support, modality, shuffle_process=True)
        swapped = model.model.weights(mismatched, 0)
        result["mismatched_support"] = measure(lab, swapped, teachers, panel)
    if predictive:
        latent = {}
        for name, (pick, ops, _, trace, edits) in panel.items():
            predicted, _ = model.latent_rollout(trace[:, :, 0], code[pick])
            counterfactual, _ = model.latent_rollout(edits[:, :, 1], code[pick, 1:])
            expected = lab.suffix(ops, edits[:, :, 1], start=1)
            latent[name] = {
                "one_step_exact": counts((predicted[:, :, 0].argmax(-1) == trace[:, :, 1]).all(-1)),
                "rollout_exact": counts((predicted.argmax(-1) == trace[:, :, 1:]).all(dim=(-1, -2))),
                "counterfactual_exact": counts((counterfactual[:, :, -1].argmax(-1) == expected).all(-1)),
            }
        result["latent"] = latent
    return result


def run(args):
    torch.set_num_threads(1)
    lab = Lab()
    records = []
    for seed in args.seeds:
        args.seed = seed
        rng = torch.Generator().manual_seed(seed + 620_000)
        training = lab.train[torch.randperm(len(lab.train), generator=rng)[:args.population]]
        print(f"seed {seed}: training independent teacher pairs", flush=True)
        weights, teacher_cost = timed(train_reference, lab, training.repeat_interleave(2, dim=0),
                                     MLP, args.teacher_steps, rng)
        population = weights.unflatten(0, (-1, 2))
        panel, heldout, support = teacher_panel(lab, args)
        programs = torch.cat([values[1] for values in panel.values()])
        alternate = train_reference(lab, programs, MLP, args.teacher_steps, rng)
        starts = STATES[lab.train_inputs[torch.rand((len(alternate), len(lab.train_inputs)),
                                                  generator=rng).argsort(dim=-1)[:, :args.shots]]]
        second_support = observe(MLP, alternate, starts, rng)
        evaluation = panel, heldout, support, alternate, second_support
        result = {}
        objectives = (False,) if args.without_predictive else (False, True)
        for modality in MODALITIES:
            for predictive in objectives:
                name = f"{modality}_{'predictive' if predictive else 'control'}"
                print(f"seed {seed}: {name}", flush=True)
                (model, updates), cost = timed(train, lab, population, modality, predictive, args, seed)
                metrics = evaluate(model, lab, modality, predictive, evaluation)
                result[name] = {
                    "cost": cost, "updates": updates,
                    "parameters": sum(value.numel() for value in model.parameters()),
                    **metrics,
                }
        records.append({"seed": seed, "teacher_training": teacher_cost, "results": result})
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--population", type=int, default=96)
    parser.add_argument("--teacher-steps", type=int, default=140)
    parser.add_argument("--cpu-budget", type=float, help="stop at this many training CPU seconds per arm")
    parser.add_argument("--without-predictive", action="store_true")
    parser.add_argument("--seeds", type=int, nargs="+", default=[44, 45, 46])
    parser.add_argument("--out", type=Path, default=Path("runs/process/representations.json"))
    parser.set_defaults(shots=12, train_queries=6, batch=20, programs=4, pairs=4, queries=32)
    args = parser.parse_args()
    if min(args.steps, args.population, args.teacher_steps) < 1 or (
        args.cpu_budget is not None and args.cpu_budget <= 0
    ):
        parser.error("use positive budgets")
    records = run(args)
    settings = {name: value for name, value in vars(args).items() if name not in ("out", "seed")}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"settings": settings, "runs": records}, indent=2) + "\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
