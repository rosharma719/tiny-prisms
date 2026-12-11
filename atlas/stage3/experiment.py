"""Run the Stage 3 induction matrix and causal specialist probes."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from safetensors.torch import load_model, save_model
import torch
from torch import nn
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from .models import DemonstrationRouter, bank_work, routing_work
from .pretrain import KINDS, OUTPUT, SEEDS
from .tasks import DEMONSTRATIONS, ENTITIES, MAX_DEPTH, OPERATIONS, SPLITS, episodes, grammar, solutions


CONDITIONS = {
    "dense_scratch": ("dense", False, True),
    "dense_pretrained": ("dense", True, True),
    "field_matched_pretrained": ("field_matched", True, True),
    "field_matched_frozen": ("field_matched", True, False),
    "random_frozen_modular": ("modular", False, False),
    "joint_modular": ("modular", False, True),
    "frozen_specialists": ("modular", True, False),
    "adaptable_specialists": ("modular", True, True),
}


def setup(condition, seed, folder):
    kind, pretrained, trainable = CONDITIONS[condition]
    constructor, width = KINDS[kind]
    torch.manual_seed(52000 + seed)
    bank = constructor(width).requires_grad_(trainable)
    if pretrained:
        load_model(bank, folder / "primitives" / f"{kind}-{seed}.safetensors")
    router = DemonstrationRouter()
    parameters = [*filter(lambda parameter: parameter.requires_grad, bank.parameters()), *router.parameters()]
    return bank, router, torch.optim.AdamW(parameters, lr=0.003)


def prior_costs(folder):
    rows = pq.read_table(folder / "primitives.parquet").to_pylist()
    latest = {}
    for row in rows:
        key = row["architecture"], row["seed"]
        if key not in latest or row["step"] > latest[key]["step"]:
            latest[key] = row
    return {key: (row["estimated_flops"], row["wall_seconds"]) for key, row in latest.items()}


def evaluate_batches(seed, count, split, batch=16):
    rng = np.random.default_rng(seed)
    return tuple(episodes(rng, min(batch, count - start), split) for start in range(0, count, batch))


def fit_step(bank, router, optimizer, data):
    bank.train()
    optimizer.zero_grad(set_to_none=True)
    transitions = bank(data.cards).softmax(dim=-1)
    predicted = router(transitions, data.starts, data.demonstrated, depth=2)
    F.nll_loss(predicted.clamp_min(1e-12).log(), data.target).backward()
    optimizer.step()


def work(condition, batch, depth, training):
    kind, _, trainable = CONDITIONS[condition]
    width = KINDS[kind][1]
    multiplier = 3 if training and trainable else 1
    return batch * (DEMONSTRATIONS + 1) * multiplier * (bank_work(kind, width) + routing_work(depth))


@torch.inference_mode()
def evaluate(bank, router, batches):
    bank.eval()
    correct = 0
    for data in batches:
        predicted = router(bank(data.cards).softmax(-1), data.starts, data.demonstrated, MAX_DEPTH).argmax(-1)
        correct += predicted.eq(data.target).sum().item()
    return correct


def oracle_prediction(transitions, starts, rules):
    outcomes = []
    for table, start, rule in zip(transitions, starts, rules):
        if any(operation >= len(OPERATIONS) for operation in rule):
            outcomes.append(-1)
            continue
        distribution = F.one_hot(start, ENTITIES).float()
        for operation in rule:
            distribution = distribution @ table[operation]
        outcomes.append(distribution.argmax().item())
    return torch.tensor(outcomes)


def symbolic_predict(data, extended=False):
    candidates = grammar(MAX_DEPTH)
    if extended:
        candidates = (*candidates, (len(OPERATIONS),))
    outcomes = solutions(data.exact.numpy(), data.starts.numpy(), candidates)
    valid = (outcomes[:, :-1] == data.demonstrated.numpy()[..., None]).all(axis=1)
    lengths = np.array([len(rule) for rule in candidates])
    shortest = np.where(valid, lengths, MAX_DEPTH + 1).min(axis=1, keepdims=True)
    valid &= lengths == shortest
    counts = (np.eye(ENTITIES, dtype=np.int32)[outcomes[:, -1]] * valid[..., None]).sum(axis=1)
    return torch.from_numpy(np.where(valid.any(axis=-1), counts.argmax(axis=-1), -1))


@torch.inference_mode()
def route_audit(bank, router, tests, condition, seed, step):
    route_index = {rule: index for index, rule in enumerate(grammar(MAX_DEPTH))}
    bank.eval()
    for split in ("induction", "composition", "depth", "constructible"):
        routes, final, examples = 0, 0, 0
        for data in tests[split]:
            output, posterior = router(bank(data.cards).softmax(-1), data.starts, data.demonstrated,
                                       MAX_DEPTH, return_routes=True)
            expected = torch.tensor([route_index[rule] for rule in data.rules])
            routes += posterior.argmax(-1).eq(expected).sum().item()
            final += output.argmax(-1).eq(data.target).sum().item()
            examples += len(expected)
        yield {"condition": condition, "seed": seed, "step": step, "split": split, "examples": examples,
               "exact_rules": routes, "exact_rule_accuracy": routes / examples,
               "correct_answers": final, "answer_accuracy": final / examples}


def metric(condition, seed, step, split, correct, examples, training, source, seconds, source_seconds, inference, params):
    return {"condition": condition, "seed": seed, "step": step, "split": split, "correct": correct,
            "examples": examples, "accuracy": correct / examples, "marginal_flops": training,
            "source_flops": source, "total_flops": training + source, "train_seconds": seconds,
            "source_seconds": source_seconds, "inference_flops_per_episode": inference, "parameters": params}


@torch.inference_mode()
def causal_checks(bank, router, seed, count, split):
    bank.eval()
    batches = evaluate_batches([55000, SPLITS.index(split), seed], count, split)
    stats = {op: np.zeros(8, dtype=np.int64) for op in range(len(OPERATIONS))}
    for data in batches:
        transitions = bank(data.cards).softmax(dim=-1)
        baseline = router(transitions, data.starts, data.demonstrated, MAX_DEPTH).argmax(-1)
        for op in range(len(OPERATIONS)):
            used = torch.tensor([op in rule for rule in data.rules])
            donor = transitions[:, -1, op].roll(1, dims=0)
            patched = transitions.clone()
            patched[:, -1, op] = donor
            prediction = router(patched, data.starts, data.demonstrated, MAX_DEPTH).argmax(-1)
            exact = data.exact[:, -1].clone()
            exact[:, op] = exact[:, op].roll(1, dims=0)
            expected = torch.tensor([symbolic_chain(table, start.item(), rule)
                                     for table, start, rule in zip(exact, data.starts[:, -1], data.rules)])
            changed = used & expected.ne(data.target) & baseline.eq(data.target)
            unused = ~used & baseline.eq(data.target)
            patched[:, -1, op] = 1 / ENTITIES
            ablated = router(patched, data.starts, data.demonstrated, MAX_DEPTH).argmax(-1).eq(data.target)
            stats[op] += (changed.sum().item(), (prediction.eq(expected) & changed).sum().item(),
                          unused.sum().item(), (prediction.eq(data.target) & unused).sum().item(),
                          used.sum().item(), (baseline.eq(data.target) & used).sum().item(),
                          (ablated & used).sum().item(), (ablated & unused).sum().item())
    for op, (changed, switched, unused, preserved, used, clean, ablated_used, ablated_unused) in stats.items():
        yield {"seed": seed, "split": split, "operation": OPERATIONS[op], "changed_cases": int(changed),
               "correct_counterfactuals": int(switched), "counterfactual_fidelity": switched / changed if changed else None,
               "unused_cases": int(unused), "preserved_unused": int(preserved),
               "unused_preservation": preserved / unused if unused else None, "used_cases": int(used),
               "baseline_used_correct": int(clean), "ablation_used_correct": int(ablated_used),
               "ablation_unused_correct": int(ablated_unused)}


def symbolic_chain(table, start, rule):
    for operation in rule:
        start = table[operation, start].item()
    return start


def run(args):
    cpu_setup()
    costs = prior_costs(args.output)
    scores, causal, routes = [], [], []
    checkpoints = args.output / "controllers"
    checkpoints.mkdir(parents=True, exist_ok=True)
    tests = {split: evaluate_batches([53000, index], args.examples, split) for index, split in enumerate(SPLITS)}
    for split, batches in tests.items():
        for extended in (False, True):
            predictions = [symbolic_predict(data, extended) for data in batches]
            correct = sum(predicted.eq(data.target).sum().item() for predicted, data in zip(predictions, batches))
            condition = "symbolic_extended" if extended else "symbolic_interpreter"
            row = metric(condition, -1, 0, split, correct, args.examples, 0, 0, 0, 0, None, 0)
            scores.append({**row, "abstained": sum(predicted.eq(-1).sum().item() for predicted in predictions)})

    for seed in args.seeds:
        for condition, (kind, pretrained, _) in CONDITIONS.items():
            bank, router, optimizer = setup(condition, seed, args.output)
            params = sum(parameter.numel() for module in (bank, router) for parameter in module.parameters())
            prior, source_seconds = costs[kind, seed] if pretrained else (0, 0.0)
            if condition == "frozen_specialists":
                with torch.inference_mode():
                    bank.eval()
                    for split, batches in tests.items():
                        correct = sum(oracle_prediction(bank(data.cards[:, -1]).softmax(-1), data.starts[:, -1], data.rules)
                                      .eq(data.target).sum().item() for data in batches)
                        scores.append(metric("oracle_routed", seed, 0, split, correct, args.examples, 0, prior, 0,
                                             source_seconds, bank_work(kind, KINDS[kind][1]) + 2 * ENTITIES**2 * MAX_DEPTH,
                                             params))
            seconds = 0.0
            for step in range(args.steps + 1):
                if step:
                    start = perf_counter()
                    data = episodes(np.random.default_rng([54000, seed, step]), args.batch, "train")
                    fit_step(bank, router, optimizer, data)
                    seconds += perf_counter() - start
                if step not in (0, 25, 75, args.steps):
                    continue
                splits = SPLITS if step in (0, args.steps) else ("composition",)
                for split in splits:
                    correct = evaluate(bank, router, tests[split])
                    scores.append(metric(condition, seed, step, split, correct, args.examples,
                                         step * work(condition, args.batch, 2, True), prior, seconds, source_seconds,
                                         work(condition, 1, MAX_DEPTH, False), params))
                    if step == args.steps and split == "composition":
                        print(f"{condition} seed={seed} composition={correct / args.examples:.1%}", flush=True)
            if condition == "frozen_specialists":
                for split in ("induction", "composition"):
                    causal.extend(causal_checks(bank, router, seed, 512, split))
            routes.extend(route_audit(bank, router, tests, condition, seed, args.steps))
            save_model(nn.ModuleDict({"bank": bank, "router": router}), checkpoints / f"{condition}-{seed}.safetensors")
        write_results(args.output / "induction.parquet", scores)
        write_results(args.output / "causal.parquet", causal)
        write_results(args.output / "routes.parquet", routes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--steps", type=int, default=125)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--examples", type=int, default=128)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.examples) < 1:
        parser.error("Steps, batch and examples must be positive")
    run(args)


if __name__ == "__main__":
    main()
