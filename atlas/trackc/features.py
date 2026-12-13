"""Track C checkpoint features for the affine algebra-proof environment (Stage 9 task C).

Feature families from the Track C addendum in the learning dynamics preregistration.
  geometry     per-tensor Frobenius norm, spectral norm, stable rank and entropy effective rank
  gradient     loss and per-tensor gradient norms on a fixed probe batch
  activation   statistics of the guard hidden layer and payload over the full equation grid
  mechanistic  linear decodability, on held-out (b, y) pairs, of the solution x = (y - b) / a and of the
               intermediate quantity y - b; Fourier concentration of the first guard layer over F11
               (additive characters for b and y, multiplicative characters for a)
Behavioural and configuration features come from training traces, not from this module.
"""

import numpy as np
import torch
from torch.nn import functional as F

from ..stage9.model import Reasoner
from ..stage9.tasks import PRIME, algebra_grid
from ..stage9.train import train_data, train_loss

PROBE_SEED = 97_531
FOLDS = 5
RIDGE = 1e-2
GENERATOR = 2  # a primitive root modulo 11


def _grid():
    inputs, solution = algebra_grid()
    a, b, y = inputs.unbind(-1)
    return inputs, {"x": solution, "y_minus_b": (y - b) % PRIME}


GRID, TARGETS = _grid()
# Folds hold out whole (b, y) pairs. Both targets are then decodable only from structure that
# generalises to unseen pairs, not from a lookup over memorised input combinations.
_PAIR = GRID[:, 1] * PRIME + GRID[:, 2]
_ORDER = torch.randperm(PRIME * PRIME, generator=torch.Generator().manual_seed(PROBE_SEED))
FOLD = _ORDER.argsort()[_PAIR] % FOLDS
DISCRETE_LOG = [pow(GENERATOR, k, PRIME) for k in range(PRIME - 1)]


def spectrum(matrix):
    values = torch.linalg.svdvals(matrix.float())
    p = values / values.sum().clamp_min(1e-12)
    return {"fro": matrix.norm().item(), "spectral": values[0].item(),
            "stable_rank": (matrix.norm() ** 2 / values[0].clamp_min(1e-12) ** 2).item(),
            "effective_rank": torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item()}


def geometry(model):
    out = {}
    for name, value in model.named_parameters():
        if value.ndim == 2:
            out.update({f"geometry/{name}/{k}": v for k, v in spectrum(value.detach()).items()})
        else:
            out[f"geometry/{name}/fro"] = value.detach().norm().item()
    return out


def gradient(model):
    model.train()
    model.zero_grad(set_to_none=True)
    loss = train_loss(model, train_data("C", PROBE_SEED, PROBE_SEED, 64), "C")
    loss.backward()
    out = {"gradient/loss": loss.item()}
    total = 0.0
    for name, value in model.named_parameters():
        norm = 0.0 if value.grad is None else value.grad.norm().item()
        out[f"gradient/{name}"] = norm
        total += norm ** 2
    out["gradient/total"] = total ** 0.5
    model.zero_grad(set_to_none=True)
    return out


@torch.no_grad()
def representations(model):
    model.eval()
    digits = F.one_hot(GRID, PRIME).float().flatten(-2)
    hidden = model.guard(digits)
    payload = model.encode(hidden).sigmoid()
    return hidden, payload


def effective_rank(features):
    centred = features - features.mean(0)
    values = torch.linalg.svdvals(centred) ** 2
    p = values / values.sum().clamp_min(1e-12)
    return torch.exp(-(p * p.clamp_min(1e-12).log()).sum()).item()


def activation(hidden, payload):
    return {"activation/hidden_mean": hidden.mean().item(), "activation/hidden_active": (hidden > 0).float().mean().item(),
            "activation/hidden_effective_rank": effective_rank(hidden),
            "activation/payload_mean": payload.mean().item(),
            "activation/payload_saturated": ((payload < 0.05) | (payload > 0.95)).float().mean().item(),
            "activation/payload_effective_rank": effective_rank(payload)}


def probe(features, labels):
    """Cross-validated accuracy of a ridge one-vs-rest linear readout."""
    x = (features - features.mean(0)) / features.std(0).clamp_min(1e-6)
    x = torch.cat([x, torch.ones(len(x), 1)], 1).double()
    y = F.one_hot(labels, PRIME).double()
    correct = 0
    for fold in range(FOLDS):
        train, test = FOLD != fold, FOLD == fold
        gram = x[train].T @ x[train] + RIDGE * len(x) * torch.eye(x.shape[1], dtype=torch.double)
        weights = torch.linalg.solve(gram, x[train].T @ y[train])
        correct += (x[test] @ weights).argmax(1).eq(labels[test]).sum().item()
    return correct / len(x)


def fourier(weight):
    """Share of non-constant Fourier power in each unit's top frequency, power-weighted over units."""
    blocks = {"a": weight[:, :PRIME][:, DISCRETE_LOG], "b": weight[:, PRIME:2 * PRIME], "y": weight[:, 2 * PRIME:]}
    out = {}
    for name, block in blocks.items():
        power = torch.fft.rfft(block.double(), dim=1).abs()[:, 1:] ** 2
        unit = power.sum(1)
        out[f"mechanistic/fourier_top1_{name}"] = ((power.max(1).values / unit.clamp_min(1e-12)) * unit).sum().item() / \
            unit.sum().clamp_min(1e-12).item()
    return out


def mechanistic(model, hidden, payload):
    out = {f"mechanistic/probe_{source}_{target}": probe(features, labels)
           for source, features in (("hidden", hidden), ("payload", payload)) for target, labels in TARGETS.items()}
    out.update(fourier(model.guard[0].weight.detach()))
    return out


def extract(state, width):
    model = Reasoner(width)
    model.load_state_dict(state)
    hidden, payload = representations(model)
    return {**geometry(model), **gradient(model), **activation(hidden, payload), **mechanistic(model, hidden, payload)}
