"""Learn blockwise integration gains from weights, deltas, or calibration signals."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.torch import save_model
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from ..stage2.common import cpu_setup, write_results
from ..stage5.algebra import INVERSE, TEST_DOMAINS, sample_transitions
from ..stage5.train import SEEDS
from .experiment import allocated, record, shift_norm, training_rows, weight_delta_prefix
from .models import GROUPS, block, integrate, recode, scaled_parameters, weight_delta, work
from .train import CORPUS_DOMAINS, CORPUS_SEEDS, DIVERGENCE, OUTPUT, load, save, tests_for


VARIANTS = ("endpoint_weights", "task_delta", "delta_activation", "delta_gradient", "donor_blind")
FEATURES = 5 * len(GROUPS) + 4
CALIBRATION = 48


@dataclass(frozen=True)
class Pair:
    domain: object
    seed: int
    divergence: int
    host: nn.Module
    donor: nn.Module
    ancestor: nn.Module
    recipient_origin: nn.Module


def make_pair(folder, domain, seed, divergence):
    origin = load(folder, domain, "scaffold", seed)
    return Pair(domain, seed, divergence, load(folder, domain, f"host_{divergence}", seed, True),
                load(folder, domain, "donor_solve", seed), origin, origin)


def shuffled_pair(pair):
    permutation_seed = 82000 + pair.seed
    return Pair(pair.domain, pair.seed, pair.divergence, pair.host,
                recode(pair.donor, pair.domain.prime, permutation_seed),
                recode(pair.ancestor, pair.domain.prime, permutation_seed), pair.recipient_origin)


def flat_blocks(parameters):
    return {group: torch.cat([value.flatten() for name, value in parameters.items() if block(name) == group])
            for group in GROUPS}


def rms(values):
    return values.square().mean().sqrt()


def cosine(a, b):
    return F.cosine_similarity(a, b, dim=0)


def describe(pair, variant, mean_delta):
    endpoint = dict(pair.donor.named_parameters())
    destination = {name: value.detach() for name, value in pair.host.named_parameters() if name in endpoint}
    if variant == "endpoint_weights":
        # A difference of endpoints uses only the two current weight vectors.
        # It cannot subtract the donor's actual pretraining state after divergence.
        direction = {name: value.detach() - destination[name] for name, value in endpoint.items()}
    elif variant == "donor_blind":
        direction = mean_delta
    else:
        direction = weight_delta(pair.donor, pair.ancestor)
    magnitude = sum(value.numel() for value in direction.values())
    arithmetic = magnitude * 12
    recipient = flat_blocks(destination)
    adjustment = flat_blocks(direction)
    reference = flat_blocks(weight_delta_prefix(pair.host, pair.ancestor)) if variant not in ("endpoint_weights", "donor_blind") else None
    gradient = None
    activation = [0.0, 0.0, 0.0]
    if variant in ("delta_activation", "delta_gradient"):
        samples = sample_transitions(np.random.default_rng([82100, pair.seed, pair.domain.prime]),
                                     pair.domain, CALIBRATION, INVERSE)
        if variant == "delta_activation":
            with torch.no_grad():
                destination_state = pair.host.represent(samples.inputs)
                origin_state = pair.ancestor.represent(samples.inputs)
                donor_state = pair.donor.represent(samples.inputs)
                alteration = donor_state - origin_state
                drift = destination_state - origin_state
                activation = [rms(alteration).item(), rms(drift).item(), cosine(alteration.flatten(), drift.flatten()).item()]
            arithmetic += CALIBRATION * (work(True) + 2 * work(False))
        else:
            native = dict(pair.host.named_parameters())
            local = {name: native[name] for name in direction}
            loss = F.cross_entropy(pair.host(samples.inputs, INVERSE)[:, :pair.domain.prime], samples.target)
            gradients = torch.autograd.grad(loss, tuple(local.values()), allow_unused=True)
            gradient = flat_blocks({name: g.detach() if g is not None else torch.zeros_like(value)
                                    for (name, value), g in zip(local.items(), gradients)})
            arithmetic += CALIBRATION * 3 * work(True)
    features = []
    for group in GROUPS:
        current, delta = recipient[group], adjustment[group]
        native_drift = reference[group] if reference is not None else torch.zeros_like(current)
        grad = gradient[group] if gradient is not None else torch.zeros_like(current)
        features.extend((rms(current).item(), rms(delta).item(), cosine(current, delta).item(),
                         cosine(native_drift, delta).item(), cosine(grad, delta).item()))
    return direction, torch.tensor([*features, *activation, pair.domain.prime / 11]), arithmetic


class GainPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(FEATURES, 32), nn.Tanh(), nn.Linear(32, len(GROUPS)))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)
        self.register_buffer("mean", torch.zeros(FEATURES))
        self.register_buffer("scale", torch.ones(FEATURES))

    def forward(self, x):
        return 1 + 1.5 * self.layers((x - self.mean) / self.scale).tanh()

    @staticmethod
    def work():
        return 2 * 32 * (FEATURES + len(GROUPS))


def mean_direction(corpus):
    directions = [weight_delta(pair.donor, pair.ancestor) for pair in corpus]
    return {name: torch.stack([delta[name] for delta in directions]).mean(0) for name in directions[0]}


def meta_train(args, corpus, variant, mean_delta):
    started = perf_counter()
    described = [describe(pair, variant, mean_delta) for pair in corpus]
    features = torch.stack([item[1] for item in described])
    feature_flops = sum(item[2] for item in described)
    torch.manual_seed(82200)
    model = GainPredictor()
    model.mean.copy_(features.mean(0))
    model.scale.copy_(features.std(0).clamp_min(0.03))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    rng = np.random.default_rng(82200)
    train_flops = 0
    for step in range(args.steps):
        choice = int(rng.integers(len(corpus)))
        pair = corpus[choice]
        direction, feature, _ = described[choice]
        solve = sample_transitions(rng, pair.domain, args.batch, INVERSE)
        native_mode = step % 2
        ret = sample_transitions(rng, pair.domain, args.batch, native_mode)
        optimizer.zero_grad(set_to_none=True)
        gains = model(feature)
        parameters = scaled_parameters(pair.host, direction, gains)
        guess = functional_call(pair.host, parameters, (solve.inputs, INVERSE))
        rehearsal = functional_call(pair.host, parameters, (ret.inputs, native_mode))
        loss = (F.cross_entropy(guess[:, :pair.domain.prime], solve.target)
                + 0.5 * F.cross_entropy(rehearsal[:, :pair.domain.prime], ret.target))
        loss.backward()
        optimizer.step()
        train_flops += 3 * (model.work() + (len(solve.inputs) + len(ret.inputs)) * work(True))
    output = args.output / "controllers"
    output.mkdir(parents=True, exist_ok=True)
    save_model(model.eval(), output / f"{variant}.safetensors")
    return model, feature_flops, train_flops, perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--steps", type=int, default=320)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--examples", type=int, default=192)
    args = parser.parse_args()
    if min(args.steps, args.batch, args.examples) < 1:
        parser.error("Counts must be positive")
    cpu_setup()
    ledger = training_rows(args.output)
    corpus = [make_pair(args.output, domain, seed, divergence) for domain in CORPUS_DOMAINS for seed in CORPUS_SEEDS
              for divergence in DIVERGENCE[1:]]
    average = mean_direction(corpus)
    source_cost = 0
    for domain in CORPUS_DOMAINS:
        for seed in CORPUS_SEEDS:
            donor = allocated(ledger, domain, seed, "donor_solve")
            final = allocated(ledger, domain, seed, "host", DIVERGENCE[-1])
            source_cost += donor["scaffold_flops"] + donor["flops"] + final["flops"]

    output, fits, gain_rows = [], [], []
    for variant in VARIANTS:
        model, feature_flops, train_flops, seconds = meta_train(args, corpus, variant, average)
        fits.append({"condition": variant, "pairs": len(corpus), "steps": args.steps, "source_flops": source_cost,
                     "feature_flops": feature_flops, "training_flops": train_flops, "seconds": seconds})
        controller_cost = source_cost + feature_flops + train_flops
        for domain in TEST_DOMAINS:
            tests = tests_for(domain, args.examples)
            for seed in SEEDS:
                source = allocated(ledger, domain, seed, "donor_solve")
                for divergence in DIVERGENCE:
                    pair = make_pair(args.output, domain, seed, divergence)
                    native = allocated(ledger, domain, seed, "host", divergence)["flops"]
                    scenarios = ((variant, pair), ("shuffled_donor", shuffled_pair(pair))) if variant == "task_delta" else ((variant, pair),)
                    for condition, data in scenarios:
                        start = perf_counter()
                        direction, feature, preparation = describe(data, variant, average)
                        with torch.no_grad():
                            gains = model(feature)
                            merged = integrate(pair.host, direction, gains)
                        integration = preparation + model.work() + sum(value.numel() for value in direction.values()) * 2
                        records = record(merged, domain, seed, tests, condition, 0, divergence,
                                         source["scaffold_flops"], native,
                                         source["flops"] if variant != "donor_blind" else 0, integration,
                                         seconds=perf_counter() - start, donor_seed=None if variant == "donor_blind" else seed,
                                         drift=shift_norm(pair.host, pair.recipient_origin))
                        calib = CALIBRATION if variant in ("delta_activation", "delta_gradient") else 0
                        output.extend({**row, "controller_flops": controller_cost, "calibration_examples": calib,
                                       "calibration_labels": CALIBRATION if variant == "delta_gradient" else 0,
                                       "cold_total_flops": row["total_flops"] + controller_cost} for row in records)
                        gain_rows.append({"domain": domain.name, "seed": seed, "divergence": divergence,
                                          "condition": condition, **dict(zip(GROUPS, gains.tolist()))})
                        if condition == "task_delta" and divergence == DIVERGENCE[-1]:
                            save(args.output, domain, "controller_task_delta", seed, merged)
        print(f"{variant}: trained on {len(corpus)} host/specialist pairs", flush=True)
        write_results(args.output / "controller_eval.parquet", output)
        write_results(args.output / "controller_training.parquet", fits)
        write_results(args.output / "controller_gains.parquet", gain_rows)


if __name__ == "__main__":
    main()
