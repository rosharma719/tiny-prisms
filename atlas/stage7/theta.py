"""Amortize low-rank functional transport with a nonlinear controller."""

import argparse
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import save_model
import torch
from torch import nn
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import INVERSE, TEST_DOMAINS
from ..stage5.train import SEEDS
from ..stage6.experiment import training_rows
from ..stage6.models import GROUPS, LOGIC, QUADRATIC, block, integrate, recode, weight_delta, work
from ..stage6.train import CORPUS_DOMAINS, CORPUS_SEEDS, evaluate, save, tests_for
from .data import DONOR_STEPS, NATIVE, OUTPUT, STAGE6, centered, make_case, passed, samples
from .experiment import record
from .transport import Transport, basis_for, direction_work, residual, targets, update_from_basis


FEATURES = 4 * len(GROUPS) + 5
HIDDEN = 48
COEFFICIENTS = 2 * len(GROUPS)
PROBES = 16


class TransportPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(FEATURES, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, HIDDEN), nn.GELU(),
                                    nn.Linear(HIDDEN, COEFFICIENTS))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.register_buffer("start", torch.tensor([1.0] * len(GROUPS) + [0.0] * len(GROUPS)))
        self.register_buffer("location", torch.zeros(FEATURES))
        self.register_buffer("scale", torch.ones(FEATURES))

    def forward(self, values):
        return self.start + 1.5 * self.layers((values - self.location) / self.scale).tanh()

    @staticmethod
    def work():
        return 2 * (FEATURES * HIDDEN + HIDDEN**2 + HIDDEN * COEFFICIENTS)


def groups(parameters):
    return [torch.cat([tensor.detach().flatten() for name, tensor in parameters.items() if block(name) == name_group])
            for name_group in GROUPS]


def average_update(corpus):
    changes = [weight_delta(case.donor, case.origin) for case in corpus]
    return {name: torch.stack([delta[name] for delta in changes]).mean(0) for name in changes[0]}


@torch.no_grad()
def describe(case, blind=None):
    prime = case.domain.prime
    initial = dict(case.origin.named_parameters())
    host = {name: value for name, value in case.host.named_parameters() if name in initial}
    drift = {name: value.detach() - initial[name].detach() for name, value in host.items()}
    delta = weight_delta(case.donor, case.origin) if blind is None else blind
    basis = basis_for(case) if blind is None else [{name: value for name, value in delta.items() if block(name) == group}
                                                 for group in GROUPS] + [{} for _ in GROUPS]
    features = []
    for native, displacement, donor in zip(groups(host), groups(drift), groups(delta)):
        norm = lambda values: values.square().mean().sqrt()
        features.extend((norm(native), norm(displacement), norm(donor), F.cosine_similarity(displacement, donor, dim=0)))
    flops, examples = 12 * direction_work(delta), 0
    if blind is None:
        probes = samples(case, case.mode, count=PROBES, stream=18).inputs
        start = centered(case.origin(probes, case.mode), prime)
        end = centered(case.donor(probes, case.mode), prime)
        destination = centered(case.host(probes, case.mode), prime)
        change, discrepancy = end - start, destination - start
        features.extend((change.square().mean().sqrt(), discrepancy.square().mean().sqrt(),
                         F.cosine_similarity(change.flatten(), discrepancy.flatten(), dim=0),
                         (end - destination).square().mean().sqrt()))
        flops += PROBES * (2 * work(False) + work(True))
        examples = PROBES
    else:
        features.extend((0., 0., 0., 0.))
    features.append(prime / 11)
    return basis, torch.tensor(features, dtype=torch.float32), flops, examples


def meta_train(folder, corpus, steps, blind=None):
    began = perf_counter()
    torch.manual_seed(90200)
    random = np.random.default_rng(90200)
    described = []
    flops = 0
    for case in corpus:
        basis, feature, preparation, _ = describe(case, blind)
        supervision, formation = targets(case, NATIVE, function_goal=True, count=32)
        described.append((basis, feature, supervision))
        flops += preparation + formation
    features = torch.stack([row[1] for row in described])
    controller = TransportPredictor()
    controller.location.copy_(features.mean(0))
    controller.scale.copy_(features.std(0).clamp_min(0.05))
    optimizer = torch.optim.AdamW(controller.parameters(), lr=0.005)
    for _ in range(steps):
        index = int(random.integers(len(corpus)))
        case = corpus[index]
        basis, feature, supervision = described[index]
        optimizer.zero_grad(set_to_none=True)
        coefficients = controller(feature)
        error = residual(case, supervision, basis, coefficients)
        (error.square().sum() + 0.025 * coefficients.square().sum()).backward()
        optimizer.step()
        flops += 3 * (controller.work() + sum(len(group.inputs) for group in supervision) * work(True))
    label = "theta_nonlinear" if blind is None else "theta_donor_blind"
    path = folder / "controllers" / f"{label}.safetensors"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_model(controller.eval(), path)
    return controller.eval(), flops, perf_counter() - began


@torch.no_grad()
def compile_theta(case, controller, blind=None):
    basis, feature, flops, probes = describe(case, blind)
    coefficients = controller(feature)
    update = update_from_basis(basis, coefficients)
    return Transport(integrate(case.host, update), flops + controller.work() + 4 * direction_work(update), probes)


def run(args):
    cpu_setup()
    ledger = training_rows(args.stage6)
    corpus = [make_case(args.stage6, ledger, domain, seed, divergence=divergence) for domain in CORPUS_DOMAINS
              for seed in CORPUS_SEEDS for divergence in (120, 360)]
    mean_delta = average_update(corpus)
    source = sum(case.donor_flops + case.shared_flops + case.divergence_flops for case in corpus[1::2])
    controller, fit, seconds = meta_train(args.output, corpus, args.steps)
    blind_controller, blind_fit, blind_seconds = meta_train(args.output, corpus, args.steps, blind=mean_delta)
    torch.save(mean_delta, args.output / "controllers" / "mean_delta.pt")
    rows = []
    for domain in TEST_DOMAINS:
        extras = domain == TEST_DOMAINS[0]
        tests = tests_for(domain, args.examples, extras=extras)
        for seed in SEEDS:
            for mode in ((INVERSE, LOGIC, QUADRATIC) if extras else (INVERSE,)):
                for step in DONOR_STEPS if mode == INVERSE else (DONOR_STEPS[-1],):
                    case = make_case(args.stage6, ledger, domain, seed, mode, step)
                    before, donor = (evaluate(model, domain, tests) for model in (case.host, case.donor))
                    incompatible = replace(case, donor=recode(case.donor, domain.prime, 90300 + seed),
                                           origin=recode(case.origin, domain.prime, 90300 + seed))
                    for name, inputs, model, blind, cost in (
                        ("theta_nonlinear", case, controller, None, source + fit),
                        ("theta_shuffled", incompatible, controller, None, source + fit),
                        ("theta_donor_blind", case, blind_controller, mean_delta, source + blind_fit),
                    ):
                        began = perf_counter()
                        compiled = compile_theta(inputs, model, blind)
                        seconds_spent = perf_counter() - began
                        scores = evaluate(compiled.model, domain, tests)
                        accounting_case = case if blind is None else replace(case, donor_flops=0)
                        rows.extend(record(accounting_case, name, compiled, scores, before, donor, seconds_spent, controller=cost))
                        if name == "theta_nonlinear" and step == DONOR_STEPS[-1] and passed(scores, before, mode):
                            save(args.output, domain, f"native_{name}_{mode}_{step}", seed, compiled.model)
        print(f"Nonlinear transport evaluated on {domain.name}", flush=True)
        write_results(args.output / "theta_eval.parquet", rows)
    write_results(args.output / "theta_training.parquet", [
        {"condition": "theta_nonlinear", "pairs": len(corpus), "source_flops": source, "fit_flops": fit, "seconds": seconds},
        {"condition": "theta_donor_blind", "pairs": len(corpus), "source_flops": source, "fit_flops": blind_fit, "seconds": blind_seconds},
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--stage6", type=Path, default=STAGE6)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--examples", type=int, default=192)
    args = parser.parse_args()
    if min(args.steps, args.examples) < 1:
        parser.error("Counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
