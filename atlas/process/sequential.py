"""Acquire three novel families and compare compiling with ordinary neural modules."""

import argparse
from itertools import permutations
import json
from pathlib import Path
from time import perf_counter, process_time

import torch
from torch import nn

from .acquisition import ARCH, Acquisition, count_exact, encode_primitives, observed_loss, standalone_observations
from .experiment import fit
from .models import one_hot, rollout
from .tasks import CELLS, STATES, VALUES, Lab, Primitive

FAMILIES = ("compare", "accumulate", "conditional_copy")
CONDITIONS = ("frozen", "adapter", "adapter_replay", "modular")


def new_primitives():
    for target in range(CELLS - 1):
        source = target + 1
        accumulate = STATES.clone()
        accumulate[:, target] = (STATES[:, target] + STATES[:, source]) % VALUES
        yield Primitive(f"accumulate-{target}", "accumulate", accumulate)
        conditional = STATES.clone()
        overwrite = STATES[:, source] >= 2
        conditional[overwrite, target] = STATES[overwrite, source]
        yield Primitive(f"conditional-copy-{target}", "conditional_copy", conditional)


def timed(function, *args):
    wall, cpu = perf_counter(), process_time()
    value = function(*args)
    return value, {"wall_seconds": perf_counter() - wall, "cpu_seconds": process_time() - cpu}


def train_modules(evidence, updates, rng):
    """Fit one graph module per primitive, with no shared trainable weights."""
    weights = nn.Parameter(torch.randn(len(evidence), ARCH.count, generator=rng) * 0.15)
    optimizer = torch.optim.Adam([weights], lr=0.03)
    for _ in range(updates):
        optimizer.zero_grad()
        observed_loss(weights, evidence).backward()
        optimizer.step()
    return weights.detach()


def train_adapter(model, codes, evidence, current, replay, updates):
    optimizer = torch.optim.AdamW(model.adapter.parameters(), lr=0.01)
    for _ in range(updates):
        optimizer.zero_grad()
        objective = observed_loss(model.weights(codes[current]), evidence[current])
        objective = objective + observed_loss(model.weights(codes[replay]), evidence[replay])
        objective.backward()
        optimizer.step()


def program_panel(lab, candidates, current, length, args, rng):
    # Guarantee a current primitive and give every slot the same chance of receiving it.
    selected = torch.rand((args.programs, len(candidates)), generator=rng).argsort(dim=-1)
    others = candidates[selected[:, :length - 1]]
    new_op = current[torch.randint(len(current), (len(others), 1), generator=rng)]
    with_new = torch.cat((others, new_op), dim=1)
    order = torch.rand(with_new.shape, generator=rng).argsort(dim=-1)
    programs = with_new.gather(1, order)
    draw = torch.rand((len(programs), len(lab.train_inputs)), generator=rng).argsort(dim=-1)
    demos = STATES[lab.train_inputs[draw[:, :args.order_shots]]]
    # Observe structure on differently sampled examples than the test queries.
    draw = torch.rand((len(programs), len(lab.test_inputs)), generator=rng).argsort(dim=-1)
    queries = STATES[lab.test_inputs[draw[:, :args.queries]]]
    return programs, demos, queries


def answer(bank, orders, inputs):
    return rollout(ARCH.transition, bank[orders], inputs)[:, :, -1].argmax(-1)


def candidate_orders(programs):
    indices = torch.tensor(list(permutations(range(programs.shape[1]))))
    # Sorting makes the tie break independent of the hidden program order.
    return programs.sort(dim=1).values[:, indices]


def infer_orders(bank, candidates, demos, target):
    count, possibilities, length = candidates.shape
    shared = demos.repeat_interleave(possibilities, dim=0)
    predictions = answer(bank, candidates.reshape(-1, length), shared)
    predictions = predictions.reshape(count, possibilities, *target.shape[1:])
    agreements = (predictions == target[:, None]).all(-1).sum(-1)
    return candidates[torch.arange(count), agreements.argmax(-1)]


def uniquely_identified(lab, options, demos, expected):
    count, possibilities, length = options.shape
    starts = demos.repeat_interleave(possibilities, dim=0)
    predictions = lab.suffix(options.reshape(-1, length), starts, start=0)
    predictions = predictions.reshape(count, possibilities, *demos.shape[1:])
    return (predictions == expected[:, None]).all(dim=(-1, -2)).sum(1) == 1


def evaluate(lab, weights, families, known, current, panels):
    primitive = {}
    for family, indices in (*families.items(), ("familiar", known)):
        states = STATES[lab.test_inputs][None].expand(len(indices), -1, -1)
        targets = lab.step(indices, states)
        predicted = ARCH.transition(weights[indices], one_hot(states)).argmax(-1)
        primitive[family] = {
            "exact": count_exact(predicted, targets),
            "changed": count_exact(predicted, targets, (targets != states).any(-1)),
        }
    compositions = {}
    for length, (programs, demos, queries) in panels.items():
        expected = lab.suffix(programs, queries, start=0)
        without = queries
        for op in programs.T:
            output = lab.step(op, without)
            without = torch.where(torch.isin(op, current)[:, None, None], without, output)
        active = (expected != without).any(-1)
        supplied = answer(weights, programs, queries)
        result = {
            "exact": count_exact(supplied, expected),
            "active": count_exact(supplied, expected, active),
        }
        if length <= 4:
            target = lab.suffix(programs, demos, start=0)
            options = candidate_orders(programs)
            unique = uniquely_identified(lab, options, demos, target)
            inferred = infer_orders(weights, options, demos, target)
            scores = (inferred == programs).all(-1)
            result["unique_order_cases"] = int(unique.sum())
            result["order_exact_unique"] = {"correct": int((scores & unique).sum()), "total": int(unique.sum())}
            inferred_output = answer(weights, inferred, queries)
            result["inferred_exact"] = count_exact(inferred_output, expected)
            result["inferred_active"] = count_exact(inferred_output, expected, active)
        compositions[str(length)] = result
    return {"primitive": primitive, "compositions": compositions}


def cost_probe(weights, programs, inputs, repeats=20):
    """Time warmed execution, then profile matrix FLOPs in a separate pass."""
    from torch.profiler import ProfilerActivity, profile

    answer(weights, programs, inputs)
    _, times = timed(lambda: [answer(weights, programs, inputs) for _ in range(repeats)])
    with profile(activities=[ProfilerActivity.CPU], with_flops=True) as measured:
        answer(weights, programs, inputs)
    matrix_flops = sum(event.flops or 0 for event in measured.key_averages())
    return {**times, "repeats": repeats, "queries_per_repeat": len(programs) * inputs.shape[1],
            "profiled_forward_flops_per_repeat": matrix_flops}


def run(args):
    torch.set_num_threads(1)
    lab = Lab(new_primitives())
    ids = {name: torch.tensor([i for i, op in enumerate(lab.ops) if op.family == name]) for name in FAMILIES}
    known = lab.train.unique()
    results = []
    for index, seed in enumerate(args.seeds):
        print(f"seed {seed}: fitting the compiler without the three acquisition families", flush=True)
        base, base_cost = timed(fit, lab, "causal", args, seed)
        rng = torch.Generator().manual_seed(seed + 610_000)
        evidence, evidence_cost = timed(standalone_observations, lab, args.observations, rng)
        # The bank is indexed by label. A family is encoded only at the point it arrives.
        codes = torch.zeros(len(evidence), base.encoder.code.out_features)
        with torch.no_grad():
            codes[known], known_encoding = timed(encode_primitives, base, evidence[known])
        models = {"adapter": Acquisition(base, "adapter", 0),
                  "adapter_replay": Acquisition(base, "adapter", 0)}
        models["adapter_replay"].load_state_dict(models["adapter"].state_dict())
        modular = torch.zeros(len(evidence), ARCH.count)
        modular[known], modular_cost = timed(train_modules, evidence[known], args.updates, rng)
        pretraining = {"frozen": base_cost, "adapter": base_cost, "adapter_replay": base_cost,
                       "modular": modular_cost}
        staged = []
        available = known
        previous = {}
        order = FAMILIES[index % len(FAMILIES):] + FAMILIES[:index % len(FAMILIES)]
        last_weights = {}
        for family in order:
            print(f"seed {seed}: acquiring {family}", flush=True)
            new = ids[family]
            with torch.no_grad():
                codes[new], encoding = timed(encode_primitives, base, evidence[new])
            new_weights, native = timed(train_modules, evidence[new], args.updates, rng)
            modular[new] = new_weights
            costs = {"frozen": {"wall_seconds": 0.0, "cpu_seconds": 0.0}, "modular": native}
            for label, model in models.items():
                replay = available if label == "adapter_replay" else known
                _, costs[label] = timed(train_adapter, model, codes, evidence, new, replay, args.updates)
            panels = {
                length: program_panel(lab, available, new, length, args, rng)
                for length in (3, 4, 6)
            }
            previous[family] = new
            with torch.no_grad():
                compiler_weights, compilation = timed(lambda: base.weights(codes, 1))
                last_weights = {"frozen": compiler_weights, "modular": modular}
                costs["frozen"]["compile"] = compilation
                for label, model in models.items():
                    last_weights[label], costs[label]["compile"] = timed(model.weights, codes)
                metrics = {label: evaluate(lab, weights, previous, known, new, panels)
                           for label, weights in last_weights.items()}
            staged.append({"family": family, "results": metrics, "incremental_cost": costs,
                           "shared_compiler_encoding": encoding})
            available = torch.cat((available, new))
        with torch.no_grad():
            programs, _, queries = panels[6]
            inference = cost_probe(last_weights["modular"], programs, queries)
        results.append({"seed": seed, "pretraining": pretraining, "stages": staged,
                        "evidence_generation": evidence_cost, "known_compiler_encoding": known_encoding,
                        "common_recipient_inference": inference})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--updates", type=int, default=120)
    parser.add_argument("--observations", type=int, default=32)
    parser.add_argument("--programs", type=int, default=12)
    parser.add_argument("--queries", type=int, default=32)
    parser.add_argument("--order-shots", type=int, default=12)
    parser.add_argument("--seeds", type=int, nargs="+", default=[44, 45, 46])
    parser.add_argument("--out", type=Path, default=Path("runs/process/sequential.json"))
    parser.set_defaults(shots=12, train_queries=6, batch=24)
    args = parser.parse_args()
    if min(args.steps, args.updates, args.observations, args.programs, args.queries, args.order_shots) < 1:
        parser.error("all budgets must be positive")
    if args.queries > 125 or max(args.observations, args.order_shots) > 500:
        parser.error("the query pool has 125 states and the training pool has 500 states")
    rows = run(args)
    settings = {name: value for name, value in vars(args).items() if name != "out"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"settings": settings, "runs": rows}, indent=2) + "\n")
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
