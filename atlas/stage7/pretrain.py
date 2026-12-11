"""Train a plasticity policy to make ordinary host updates receptive to future deltas."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import save_file
import torch
from torch.nn import functional as F
from torch.func import functional_call

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import INVERSE, TEST_DOMAINS, sample_transitions
from ..stage5.train import SEEDS
from ..stage6.experiment import training_rows
from ..stage6.models import GROUPS, block, integrate, weight_delta, work
from ..stage6.train import CORPUS_DOMAINS, CORPUS_SEEDS, evaluate, load, save, tests_for
from .data import DIVERGENCE, NATIVE, OUTPUT, STAGE6, make_case, passed, samples


PLASTICITY = (*GROUPS, "extension")
META_BATCH = 24
INNER_STEPS = 4


def family(name):
    return "extension" if name.startswith("extension") else block(name)


def native_loss(model, state, batch, prime, mode):
    logits = functional_call(model, state, (batch.inputs, mode))[:, :prime]
    return F.cross_entropy(logits, batch.target)


def simulated_host(case, scales, episode):
    """First-order differentiated AdamW steps with a blockwise plasticity policy."""
    parameters = {name: value.detach().requires_grad_() for name, value in case.host.named_parameters()}
    first, second = {}, {}
    for index in range(1, INNER_STEPS + 1):
        mode = index % 2
        query = samples(case, mode, count=META_BATCH, stream=1000 + episode * INNER_STEPS + index)
        loss = native_loss(case.host, parameters, query, case.domain.prime, mode)
        gradient = torch.autograd.grad(loss, tuple(parameters.values()), allow_unused=True)
        updated = dict(parameters)
        for (name, parameter), difference in zip(parameters.items(), gradient):
            if difference is None:
                continue
            direction = difference.detach()
            first[name] = 0.9 * first.get(name, 0) + 0.1 * direction
            second[name] = 0.999 * second.get(name, 0) + 0.001 * direction.square()
            step = (first[name] / (1 - 0.9**index)) / ((second[name] / (1 - 0.999**index)).sqrt() + 1e-8)
            updated[name] = parameter - 0.003 * scales[family(name)] * (step + 0.01 * parameter)
        parameters = updated
    return parameters


def train_policy(args, ledger):
    began = perf_counter()
    corpus = [make_case(args.stage6, ledger, domain, seed, divergence=divergence)
              for domain in CORPUS_DOMAINS for seed in CORPUS_SEEDS for divergence in (120, 360)]
    directions = [weight_delta(case.donor, case.origin) for case in corpus]
    source_cost = sum(case.shared_flops + case.donor_flops + case.divergence_flops for case in corpus[1::2])
    logits = torch.zeros(len(PLASTICITY), requires_grad=True)
    optimizer = torch.optim.AdamW((logits,), lr=0.03)
    rng = np.random.default_rng(90400)
    flops = 0
    for iteration in range(args.meta_steps):
        index = int(rng.integers(len(corpus)))
        case, donor_update = corpus[index], directions[index]
        optimizer.zero_grad(set_to_none=True)
        scales = 2 * logits.sigmoid()
        host_state = simulated_host(case, dict(zip(PLASTICITY, scales)), iteration)
        integrated = {name: value + donor_update[name] if name in donor_update else value for name, value in host_state.items()}
        solve = samples(case, INVERSE, count=META_BATCH, stream=2000 + iteration)
        retained = [(mode, samples(case, mode, count=META_BATCH, stream=3000 + iteration)) for mode in NATIVE]
        before = sum(native_loss(case.host, host_state, query, case.domain.prime, mode) for mode, query in retained) / len(retained)
        after = sum(native_loss(case.host, integrated, query, case.domain.prime, mode) for mode, query in retained) / len(retained)
        acquisition = native_loss(case.host, integrated, solve, case.domain.prime, INVERSE)
        (before + 0.65 * after + acquisition + 0.02 * (scales - 1).square().mean()).backward()
        optimizer.step()
        flops += 3 * (INNER_STEPS + 2 * len(retained) + 1) * META_BATCH * work(True)
    factors = (2 * logits.detach().sigmoid())
    args.output.mkdir(parents=True, exist_ok=True)
    save_file({"factors": factors}, args.output / "plasticity.safetensors")
    info = {"source_pairs": len(corpus), "steps": args.meta_steps, "source_flops": source_cost,
            "meta_flops": flops, "seconds": perf_counter() - began, **dict(zip(PLASTICITY, factors.tolist()))}
    write_results(args.output / "plasticity_policy.parquet", [info])
    return dict(zip(PLASTICITY, factors.tolist())), source_cost + flops


def independent_train(args, case, policy, scales):
    """Keep Stage 6's independent-training data and optimizer matched."""
    host = load(args.stage6, case.domain, "host_0", case.seed, expanded=True)
    groups = [{"params": [parameter for name, parameter in host.named_parameters() if family(name) == key],
               "lr": 0.003 * scales[key]} for key in PLASTICITY]
    optimizer = torch.optim.AdamW(groups)
    flops = 0
    began = perf_counter()
    for step in range(1, DIVERGENCE + 1):
        mode = step % 2
        rng = np.random.default_rng([81400, case.domain.prime, case.seed, step])
        data = sample_transitions(rng, case.domain, args.batch, mode)
        optimizer.zero_grad(set_to_none=True)
        features = host.represent(data.inputs)
        logits = host.logits(features, mode)[:, :case.domain.prime]
        loss = F.cross_entropy(logits, data.target)
        if policy == "activation_anchor":
            with torch.no_grad():
                interface = case.origin.represent(data.inputs)
            loss = loss + 0.5 * F.mse_loss(features, interface)
            flops += len(data.inputs) * work(False)
        loss.backward()
        optimizer.step()
        # Charge the same upper estimate for the frozen-interface arm.
        flops += 3 * len(data.inputs) * work(True)
    return host.eval(), flops, perf_counter() - began


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stage6", type=Path, default=STAGE6)
    parser.add_argument("--meta-steps", type=int, default=160)
    parser.add_argument("--batch", type=int, default=84)
    parser.add_argument("--examples", type=int, default=192)
    args = parser.parse_args()
    if min(args.meta_steps, args.batch, args.examples) < 1:
        parser.error("Counts must be positive")
    cpu_setup()
    ledger = training_rows(args.stage6)
    plasticity, cost = train_policy(args, ledger)
    default = dict.fromkeys(PLASTICITY, 1.0)
    frozen = {**default, "input": 0.0, "attention": 0.0, "encoder": 0.0}
    rows = []
    for domain in TEST_DOMAINS:
        tests = tests_for(domain, args.examples)
        for seed in SEEDS:
            case = make_case(args.stage6, ledger, domain, seed)
            baseline = evaluate(case.host, domain, tests)
            for policy, scales in (("conventional", default), ("freeze_shared", frozen),
                                   ("activation_anchor", default), ("meta_receptive", plasticity)):
                if policy == "conventional":
                    host, native_cost, seconds = case.host, case.divergence_flops, 0.0
                else:
                    host, native_cost, seconds = independent_train(args, case, policy, scales)
                    save(args.output, domain, f"recipient_{policy}", seed, host)
                own = evaluate(host, domain, tests)
                native_transfer = integrate(host, weight_delta(case.donor, case.origin))
                scores = evaluate(native_transfer, domain, tests)
                native_floor = all(own[key][0] / own[key][1] >= baseline[key][0] / baseline[key][1] - 0.05
                                   for key in ("retain_forward", "retain_residual"))
                success = passed(scores, own) and passed(scores, baseline) and native_floor
                upstream = cost if policy == "meta_receptive" else 0
                for split, (correct, count) in scores.items():
                    rows.append({"domain": domain.name, "seed": seed, "policy": policy, "split": split, "gate": success,
                                 "native_floor": native_floor, "correct": correct, "examples": count, "after": correct / count,
                                 "before": own[split][0] / own[split][1], "matched_conventional_before": baseline[split][0] / baseline[split][1],
                                 "native_training_flops": native_cost, "scaffold_flops": case.shared_flops,
                                 "donor_flops": case.donor_flops, "meta_flops": upstream,
                                 "cold_total_flops": case.shared_flops + case.donor_flops + native_cost + upstream,
                                 "training_seconds": seconds})
            print(f"Independent recipient policies evaluated on {domain.name} seed={seed}", flush=True)
        write_results(args.output / "pretraining.parquet", rows)


if __name__ == "__main__":
    main()
