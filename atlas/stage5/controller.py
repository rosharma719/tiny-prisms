"""Fit a weight-only hypernetwork on paired host and specialist checkpoints."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import pyarrow.parquet as pq
from safetensors.torch import load_model, save_model
import torch
from torch import nn
from torch.nn import functional as F

from ..stage2.common import cpu_setup, write_results
from .algebra import INVERSE, SOURCE_DOMAINS, VOCABULARY, WIDTH, transition_grid
from .models import AlgebraHost, AlgebraSpecialist, matrix_flops
from .train import OUTPUT, SOURCE_SEEDS, load_source


SKETCH = 96
HIDDEN = 128
UPDATE_SIZE = VOCABULARY * (WIDTH + 1)


def head_parameters(host):
    readout = host.readouts[INVERSE]
    return torch.cat((readout.weight, readout.bias[:, None]), dim=1).flatten()


@torch.no_grad()
def write_delta(host, delta):
    update = delta.reshape(VOCABULARY, WIDTH + 1)
    readout = host.readouts[INVERSE]
    readout.weight.add_(update[:, :-1])
    readout.bias.add_(update[:, -1])


@torch.no_grad()
def ridge_update(host, specialist, domain):
    """Fit a target update by querying the donor, for corpus creation and an oracle control."""
    data = transition_grid(domain, INVERSE)
    features = host.represent(data.inputs)
    labels = specialist(data.inputs)[:, :domain.prime].argmax(-1)
    desired = 16 * F.one_hot(labels, VOCABULARY).float()
    design = torch.cat((features, torch.ones_like(features[:, :1])), dim=1)
    penalty = torch.eye(WIDTH + 1) * 0.15
    penalty[-1, -1] = 0
    fit = torch.linalg.solve(design.T @ design + penalty, design.T @ desired).T
    return fit.flatten() - head_parameters(host)


def vector(network):
    return torch.cat([parameter.detach().flatten() for parameter in network.parameters()])


class WeightSketch:
    """Deterministic projections of native weight vectors, without model queries."""

    def __init__(self):
        rng = torch.Generator().manual_seed(76000)
        sizes = (vector(AlgebraHost()).numel(), vector(AlgebraSpecialist()).numel())
        self.host, self.donor = (torch.randn((size, SKETCH), generator=rng) / size**0.5 for size in sizes)

    def feature(self, host, donor, prime):
        host_code = vector(host) @ self.host
        donor_code = vector(donor) @ self.donor if donor is not None else torch.zeros(SKETCH)
        return torch.cat((host_code, donor_code, torch.tensor([prime / VOCABULARY])))

    def work(self, donor=True):
        return 2 * (self.host.numel() + (self.donor.numel() if donor else 0))


class Controller(nn.Module):
    def __init__(self):
        super().__init__()
        features = 2 * SKETCH + 1
        self.net = nn.Sequential(nn.Linear(features, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, HIDDEN), nn.GELU(),
                                 nn.Linear(HIDDEN, UPDATE_SIZE))
        for name, shape in (("input_mean", features), ("input_scale", features),
                            ("output_mean", UPDATE_SIZE), ("output_scale", UPDATE_SIZE)):
            self.register_buffer(name, torch.zeros(shape) if "mean" in name else torch.ones(shape))

    def set_scaling(self, features, updates):
        self.input_mean.copy_(features.mean(0))
        self.input_scale.copy_(features.std(0).clamp_min(0.03))
        self.output_mean.copy_(updates.mean(0))
        self.output_scale.copy_(updates.std(0).clamp_min(0.03))

    def normalized(self, features):
        return self.net((features - self.input_mean) / self.input_scale)

    def forward(self, features):
        return self.normalized(features) * self.output_scale + self.output_mean

    @staticmethod
    def work():
        return 2 * ((2 * SKETCH + 1) * HIDDEN + HIDDEN**2 + HIDDEN * UPDATE_SIZE)


@torch.no_grad()
def permute_donor(donor, prime, seed):
    """Change the donor's symbol code by conjugating its interface weights."""
    rng = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(prime, generator=rng)
    while torch.equal(permutation, torch.arange(prime)):
        permutation = torch.randperm(prime, generator=rng)
    symbols = torch.cat((permutation, torch.arange(prime, VOCABULARY)))
    scrambled = deepcopy(donor)
    columns = torch.cat([index * VOCABULARY + symbols for index in range(3)])
    scrambled.retrieval[0].weight[:, columns] = donor.retrieval[0].weight
    scrambled.readout.weight[symbols] = donor.readout.weight
    scrambled.readout.bias[symbols] = donor.readout.bias
    return scrambled


def controller_path(folder, condition):
    return folder / f"controller-{condition}.safetensors"


def load_controller(folder, condition):
    controller = Controller()
    load_model(controller, controller_path(folder, condition))
    return controller.eval()


def source_costs(folder):
    rows = pq.read_table(folder / "sources.parquet").to_pylist()
    return {(row["domain"], row["kind"], row["seed"]): row["estimated_flops"]
            for row in rows if row["snapshot"] == "final"}


@torch.no_grad()
def build_corpus(folder, sketch):
    features, updates, stats = [], [], []
    for domain in SOURCE_DOMAINS:
        cases = transition_grid(domain, INVERSE)
        donors = {(seed, snapshot): load_source(folder, domain, "specialist", seed, snapshot)
                  for seed in SOURCE_SEEDS for snapshot in ("early", "final")}
        for host_seed in SOURCE_SEEDS:
            for host_snapshot in ("early", "final"):
                host = load_source(folder, domain, "host", host_seed, host_snapshot)
                for (donor_seed, donor_snapshot), donor in donors.items():
                    delta = ridge_update(host, donor, domain)
                    merged = deepcopy(host)
                    write_delta(merged, delta)
                    prediction = merged(cases.inputs, INVERSE)[:, :domain.prime].argmax(-1)
                    accuracy = prediction.eq(cases.target).float().mean().item()
                    features.append(sketch.feature(host, donor, domain.prime))
                    updates.append(delta)
                    # Host/donor inference and linear algebra to generate the training target.
                    width = WIDTH + 1
                    target_work = len(cases.target) * (matrix_flops("host") + matrix_flops("specialist") +
                                                      2 * (width**2 + width * VOCABULARY)) + 2 * width**3
                    stats.append({"domain": domain.name, "host_seed": host_seed, "host_snapshot": host_snapshot,
                                  "donor_seed": donor_seed, "donor_snapshot": donor_snapshot,
                                  "ridge_atomic_accuracy": accuracy, "target_flops": target_work})
    return torch.stack(features), torch.stack(updates), stats


def train(folder, steps, batch):
    cpu_setup()
    sketch = WeightSketch()
    began = perf_counter()
    features, updates, stats = build_corpus(folder, sketch)
    elapsed = perf_counter() - began
    write_results(folder / "transfer_corpus.parquet", stats)
    costs = source_costs(folder)
    upstream = sum(costs[d.name, kind, seed] for d in SOURCE_DOMAINS for kind in ("host", "specialist") for seed in SOURCE_SEEDS)
    targets = sum(row["target_flops"] for row in stats)
    results = []
    for condition in ("matched", "donor_blind"):
        torch.manual_seed(76100)
        controller = Controller()
        codes = features.clone()
        if condition == "donor_blind":
            codes[:, SKETCH:2 * SKETCH] = 0
        controller.set_scaling(codes, updates)
        expected = (updates - controller.output_mean) / controller.output_scale
        optimizer = torch.optim.AdamW(controller.parameters(), lr=0.003)
        started = perf_counter()
        for _ in range(steps):
            selection = torch.randint(len(codes), (batch,))
            optimizer.zero_grad(set_to_none=True)
            F.mse_loss(controller.normalized(codes[selection]), expected[selection]).backward()
            optimizer.step()
        training = 3 * batch * steps * controller.work()
        save_model(controller.eval(), controller_path(folder, condition))
        results.append({"condition": condition, "examples": len(codes), "steps": steps, "source_training_flops": upstream,
                        "target_building_flops": targets, "sketch_training_flops": len(codes) * sketch.work(condition == "matched"),
                        "controller_training_flops": training, "seconds": perf_counter() - started,
                        "corpus_seconds": elapsed})
    write_results(folder / "controller_training.parquet", results)
    passed = sum(row["ridge_atomic_accuracy"] >= 0.95 for row in stats)
    print(f"Fitted two controllers on {len(stats)} checkpoint pairs ({passed} ridge targets at or above 95% atomic accuracy)",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    if min(args.steps, args.batch) < 1:
        parser.error("Training counts must be positive")
    train(args.output, args.steps, args.batch)


if __name__ == "__main__":
    main()
