"""Learn compare-exchange from a fixed bank of standalone transitions."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

from .experiment import fit, loss, scores
from .models import ARCHITECTURES, LATENT, ProcessAutoencoder, local_transitions, one_hot, rollout
from .tasks import CELLS, PLACE, STATES, STEPS, VALUES, Lab

GRAPH = 1
ARCH = ARCHITECTURES[GRAPH]
METHODS = ("latent", "encoder", "adapter", "full_finetune", "full_retrain")


def standalone_observations(lab, shots, rng):
    """One nested support bank per primitive, drawn only from the training input pool."""
    count = len(lab.ops)
    choose = torch.rand((count, len(lab.train_inputs)), generator=rng).argsort(dim=-1)
    initial = STATES[lab.train_inputs[choose[:, :shots]]]
    op = torch.arange(count)
    offsets = torch.eye(CELLS, dtype=torch.long)[:, None, :] * torch.arange(1, VALUES)[None, :, None]
    alternatives = (initial.unsqueeze(2) + offsets.flatten(0, 1)) % VALUES
    usable = torch.isin((alternatives * PLACE).sum(-1), lab.train_inputs)
    scores = torch.rand(usable.shape, generator=rng).masked_fill(~usable, -1)
    selected = scores.argmax(-1)
    edited = alternatives[torch.arange(count)[:, None], torch.arange(shots), selected]
    return torch.stack((initial, lab.step(op, initial), edited, lab.step(op, edited)), dim=2)


def encode_primitives(model, evidence):
    # The pretrained encoder expects three slots. Repeat each isolated transition set
    # across slots and take the center code, without any composed teacher observation.
    repeated = evidence.unsqueeze(2).expand(-1, -1, STEPS, -1, -1)
    return model.encoder(repeated, "causal")[:, STEPS // 2]


class Acquisition(nn.Module):
    def __init__(self, base, method, novel_count):
        super().__init__()
        self.method = method
        self.model = ProcessAutoencoder() if method == "full_retrain" else deepcopy(base)
        self.model.requires_grad_(False)
        if method == "latent":
            self.offset = nn.Parameter(torch.zeros(novel_count, LATENT))
        if method == "encoder":
            self.model.encoder.code.requires_grad_(True)
        if method == "adapter":
            self.adapter = nn.Sequential(nn.Linear(LATENT, 4, bias=False),
                                         nn.Linear(4, ARCH.count, bias=False))
            nn.init.zeros_(self.adapter[-1].weight)
        if method in ("full_finetune", "full_retrain"):
            self.model.encoder.requires_grad_(True)
            self.model.hypernetwork.requires_grad_(True)

    def weights(self, code):
        weights = self.model.weights(code, GRAPH)
        if self.method == "adapter":
            weights = weights + self.adapter(code)
        return weights

    def bank(self, evidence, novel):
        code = encode_primitives(self.model, evidence)
        if self.method == "latent":
            code = code.index_add(0, novel, self.offset)
        return self.weights(code)


def observed_loss(weights, evidence):
    initial = torch.cat((evidence[:, :, 0], evidence[:, :, 2]), dim=1)
    expected = torch.cat((evidence[:, :, 1], evidence[:, :, 3]), dim=1)
    return loss(ARCH.transition(weights, one_hot(initial)), expected)


def fit_adaptation(base, method, lab, evidence, novel, args, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = Acquisition(base, method, len(novel))
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    steps = args.steps if method == "full_retrain" else args.adapt_steps
    rate = {"latent": 0.04, "adapter": 0.01, "encoder": 0.002,
            "full_finetune": 0.0007, "full_retrain": 0.002}[method]
    optimizer = torch.optim.AdamW(parameters, lr=rate)
    # The same examples are reused for every update. Only familiar data are resampled.
    examples = evidence[novel]
    start = perf_counter()
    for _ in range(steps):
        code = encode_primitives(model.model, examples)
        if method == "latent":
            code = code + model.offset
        objective = observed_loss(model.weights(code), examples)
        if method != "latent":
            programs = lab.train[torch.randint(len(lab.train), (args.batch,), generator=rng)]
            support, trace, edits, effects = lab.sample(
                programs, args.shots, args.train_queries, rng
            )
            replay = model.weights(model.model.encoder(support, "causal"))
            natural = local_transitions(ARCH.transition, replay, trace[:, :, :-1])
            counterfactual = local_transitions(ARCH.transition, replay, edits)
            objective = objective + loss(natural, trace[:, :, 1:]) + loss(counterfactual, effects)
        optimizer.zero_grad()
        objective.backward()
        nn.utils.clip_grad_norm_(parameters, 5)
        optimizer.step()
    return model.eval(), {"updates": steps, "seconds": perf_counter() - start,
                          "trainable_parameters": sum(p.numel() for p in parameters)}


def count_exact(predicted, expected, mask=None):
    exact = (predicted == expected).all(-1)
    if mask is not None:
        exact = exact[mask]
    return {"correct": int(exact.sum()), "total": exact.numel()}


def comparison_panel(lab, novel, args, rng):
    pool = lab.panels["heldout_compare"]
    draws = []
    for op in novel:
        candidates = pool[pool[:, 1] == op]
        draws.append(candidates[torch.randperm(len(candidates), generator=rng)[:args.programs_per_primitive]])
    programs = torch.cat(draws)
    order = torch.rand((len(programs), len(lab.test_inputs)), generator=rng).argsort(dim=-1)
    states = STATES[lab.test_inputs[order[:, :args.eval_queries]]]
    first = lab.step(programs[:, 0], states)
    actual = lab.step(programs[:, 2], lab.step(programs[:, 1], first))
    skipped = lab.step(programs[:, 2], first)
    return programs, states, first, actual, (actual != skipped).any(-1)


@torch.no_grad()
def evaluate(model, lab, bank_evidence, novel, panel, familiar, paired):
    weights = model.bank(bank_evidence, novel)
    states = STATES[lab.test_inputs].unsqueeze(0).expand(len(novel), -1, -1)
    primitive_gold = lab.step(novel, states)
    primitive_output = ARCH.transition(weights[novel], one_hot(states)).argmax(-1)
    programs, inputs, compare_inputs, gold, changed = panel
    composed = rollout(ARCH.transition, weights[programs], inputs)[:, :, -1].argmax(-1)
    observed = bank_evidence[programs[:, 1]][:, :, [0, 2]].flatten(1, 2)
    seen = (compare_inputs.unsqueeze(2) == observed.unsqueeze(1)).all(-1).any(-1)
    result = {
        "primitive_exact": count_exact(primitive_output, primitive_gold),
        "primitive_changes_exact": count_exact(primitive_output, primitive_gold,
                                               (primitive_gold != states).any(-1)),
        "composition_exact": count_exact(composed, gold),
        "composition_changes_exact": count_exact(composed, gold, changed),
        "composition_changes_unseen_state_exact": count_exact(composed, gold, changed & ~seen),
    }
    for label, (programs, support, traces, interventions) in (
        ("familiar", familiar), ("paired", paired)
    ):
        contextual = model.weights(model.model.encoder(support, "causal"))
        measured = scores(lab, ARCH.transition, contextual, programs, traces, interventions,
                          label == "paired")
        result[label] = measured["pair_both_exact" if label == "paired" else "output_exact"]
    return result


def retention_panel(lab, name, args, rng):
    population = lab.pairs if name == "identical_traces" else lab.panels[name]
    paired = name == "identical_traces"
    count = 24 if paired else 48
    programs = population[torch.randperm(len(population), generator=rng)[:count]]
    if paired:
        programs = programs.flatten(0, 1)
    support, trace, interventions, _ = lab.sample(
        programs, args.shots, args.eval_queries, rng, evaluation=True, paired=paired
    )
    return programs, support, trace, interventions


def run(args):
    torch.set_num_threads(1)
    lab = Lab()
    novel = torch.tensor([i for i, op in enumerate(lab.ops) if op.family == "compare"])
    runs = []
    for seed in args.seeds:
        print(f"seed {seed}: pretraining without compare-exchange", flush=True)
        base = fit(lab, "causal", args, seed)
        rng = torch.Generator().manual_seed(seed + 410_000)
        bank = standalone_observations(lab, max(args.budgets), rng)
        panel = comparison_panel(lab, novel, args, rng)
        familiar = retention_panel(lab, "familiar_primitives", args, rng)
        paired = retention_panel(lab, "identical_traces", args, rng)
        unadapted = Acquisition(base, "zero_shot", len(novel)).eval()
        for shots in args.budgets:
            evidence = bank[:, :shots]
            print(f"seed {seed}: adapting from {shots} observations per primitive", flush=True)
            record = {"seed": seed, "shots": shots, "conditions": {}}
            record["conditions"]["zero_shot"] = {
                "metrics": evaluate(unadapted, lab, evidence, novel, panel, familiar, paired)
            }
            for method in METHODS:
                if method == "full_retrain" and shots != max(args.budgets):
                    continue
                model, cost = fit_adaptation(base, method, lab, evidence, novel, args, seed)
                record["conditions"][method] = {
                    **cost, "metrics": evaluate(model, lab, evidence, novel, panel, familiar, paired)
                }
            runs.append(record)
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--adapt-steps", type=int, default=120)
    parser.add_argument("--budgets", type=int, nargs="+", default=[4, 12, 32])
    parser.add_argument("--seeds", type=int, nargs="+", default=[44, 45, 46])
    parser.add_argument("--programs-per-primitive", type=int, default=64)
    parser.add_argument("--eval-queries", type=int, default=32)
    parser.add_argument("--out", type=Path, default=Path("runs/process/acquisition.json"))
    parser.set_defaults(shots=12, train_queries=6, batch=24)
    args = parser.parse_args()
    if (min(args.steps, args.adapt_steps, args.programs_per_primitive, args.eval_queries,
            *args.budgets) < 1 or max(args.budgets) > 500 or args.eval_queries > 125):
        parser.error("use positive budgets, at most 500 shots, and at most 125 evaluation queries")
    runs = run(args)
    settings = {key: value for key, value in vars(args).items() if key != "out"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"settings": settings, "runs": runs}, indent=2) + "\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
