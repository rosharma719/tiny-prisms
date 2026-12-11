"""Retention-weighted and local-Jacobian transport on native host parameters."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch.nn import functional as F
from torch.func import functional_call

from ..stage6.models import GROUPS, block, integrate, weight_delta, work
from .alignment import activation_alignment, weight_alignment
from .data import CALIBRATION, centered, samples


@dataclass
class Transport:
    model: torch.nn.Module
    flops: int
    unlabeled: int = 0
    retention_labels: int = 0
    initial_error: float | None = None
    final_error: float | None = None


class Target(NamedTuple):
    mode: int
    inputs: torch.Tensor
    baseline: torch.Tensor
    desired: torch.Tensor
    weight: float


def endpoint_delta(case):
    current = dict(case.host.named_parameters())
    return {name: value.detach() - current[name].detach() for name, value in case.donor.named_parameters()}


def direction_work(delta):
    return sum(value.numel() for value in delta.values())


def fisher_delta(case, retained):
    delta = weight_delta(case.donor, case.origin)
    host = dict(case.host.named_parameters())
    trainable = {name: host[name] for name in delta}
    fisher = {name: torch.zeros_like(value) for name, value in trainable.items()}
    examples = 0
    for mode in retained:
        calibration = samples(case, mode, count=CALIBRATION // len(retained), stream=12)
        for query, target in zip(calibration.inputs, calibration.target):
            logits = case.host(query[None], mode)[:, :case.domain.prime]
            loss = F.cross_entropy(logits, target[None])
            gradients = torch.autograd.grad(loss, tuple(trainable.values()), allow_unused=True)
            for name, gradient in zip(fisher, gradients):
                if gradient is not None:
                    fisher[name].add_(gradient.detach().square())
            examples += 1
    # Shrink directions with substantial empirical sensitivity on retained tasks.
    # A shared scale across the native prefix preserves relative sensitivity across blocks.
    scale = sum(value.sum().item() for value in fisher.values()) / direction_work(delta)
    adjusted = {name: value / (1 + 4 * fisher[name] / max(scale, 1e-10)) for name, value in delta.items()}
    return adjusted, 3 * examples * work(True) + 5 * direction_work(delta), examples


def basis_for(case):
    # Separate task and endpoint directions per block, so the solver can retain
    # selected current coordinates instead of replacing the full shared prefix.
    task = weight_delta(case.donor, case.origin)
    endpoints = endpoint_delta(case)
    return [{name: value for name, value in direction.items() if block(name) == group}
            for direction in (task, endpoints) for group in GROUPS]


def update_from_basis(basis, coefficients):
    update = {}
    for direction, coefficient in zip(basis, coefficients):
        for name, step in direction.items():
            term = coefficient * step
            update[name] = update[name] + term if name in update else term
    return update


def prediction(case, mode, inputs, update):
    parameters = {name: value.detach() + update[name] if name in update else value.detach()
                  for name, value in case.host.named_parameters()}
    return centered(functional_call(case.host, parameters, (inputs, mode)), case.domain.prime)


@torch.no_grad()
def targets(case, retained, function_goal=False, count=CALIBRATION):
    batches, flops = [], 0
    for mode in (case.mode, *retained):
        inputs = samples(case, mode, count=count if mode == case.mode else count // len(retained), stream=13).inputs
        base = prediction(case, mode, inputs, {})
        flops += len(inputs) * work(True)
        if mode == case.mode:
            endpoint = centered(case.donor(inputs, mode), case.domain.prime)
            if function_goal:
                goal = endpoint - base
                flops += len(inputs) * work(False)
            else:
                goal = endpoint - centered(case.origin(inputs, mode), case.domain.prime)
                flops += len(inputs) * 2 * work(False)
            weight = 1.0
        else:
            goal = torch.zeros_like(base)
            weight = 1.5 / len(retained)
        batches.append(Target(mode, inputs, base, goal, (weight / goal.numel())**0.5))
    return batches, flops


def residual(case, batches, basis, coefficients):
    update = update_from_basis(basis, coefficients)
    return torch.cat([(target.weight * (prediction(case, target.mode, target.inputs, update)
                                        - target.baseline - target.desired)).flatten() for target in batches])


@torch.no_grad()
def jacobian_update(case, retained, function_goal=False, prefix_anchor=False):
    basis = basis_for(case)
    batches, flops = targets(case, retained, function_goal)
    count = sum(len(batch.inputs) for batch in batches)
    # Central directional differences of the local host Jacobian avoid differentiating
    # through a fused attention kernel. Fit a small Tikhonov-regularized system twice.
    eps, regularizer = 0.02, 0.025
    center = torch.tensor([0.] * len(GROUPS) + [float(prefix_anchor)] * len(GROUPS))
    coefficients = center.clone()
    eye = torch.eye(len(basis))
    passes = 0
    initial_error = residual(case, batches, basis, coefficients).norm().item()
    passes += 1
    bounds = 0.4 if prefix_anchor else 1.5
    for _ in range(2):
        error = residual(case, batches, basis, coefficients)
        passes += 1
        local = torch.stack([(residual(case, batches, basis, coefficients + eps * column)
                              - residual(case, batches, basis, coefficients - eps * column)) / (2 * eps)
                             for column in eye], dim=1)
        passes += 2 * len(basis)
        displacement = torch.linalg.solve(local.T @ local + regularizer * eye,
                                          -local.T @ error - regularizer * (coefficients - center))
        best = error.square().sum() + regularizer * (coefficients - center).square().sum()
        chosen = coefficients
        for fraction in (1.0, 0.5, 0.25):
            candidate = center + (coefficients - center + fraction * displacement).clamp(-bounds, bounds)
            candidate_error = residual(case, batches, basis, candidate)
            passes += 1
            loss = candidate_error.square().sum() + regularizer * (candidate - center).square().sum()
            if loss < best:
                best, chosen = loss, candidate
        coefficients = chosen
        flops += 2 * local.shape[0] * len(basis)**2 + 2 * len(basis)**3
    final_error = residual(case, batches, basis, coefficients).norm().item()
    passes += 1
    flops += passes * count * work(True)
    return update_from_basis(basis, coefficients), flops, count, initial_error, final_error


METHODS = ("plain_delta", "prefix_replace", "weight_permutation", "activation_alignment", "fisher",
           "jacobian_delta", "jacobian_endpoint", "jacobian_prefix_repair")


def compile_host(case, method, retained):
    unlabeled, labels = 0, 0
    initial_error, final_error = None, None
    if method == "plain_delta":
        delta, flops = weight_delta(case.donor, case.origin), 0
    elif method == "prefix_replace":
        delta, flops = endpoint_delta(case), 0
    elif method == "weight_permutation":
        delta, flops = weight_alignment(case)
    elif method == "activation_alignment":
        delta, flops, unlabeled = activation_alignment(case, retained)
    elif method == "fisher":
        delta, flops, labels = fisher_delta(case, retained)
    elif method in ("jacobian_delta", "jacobian_endpoint", "jacobian_prefix_repair"):
        delta, flops, unlabeled, initial_error, final_error = jacobian_update(
            case, retained, function_goal=method != "jacobian_delta", prefix_anchor=method == "jacobian_prefix_repair"
        )
    else:
        raise ValueError(f"Unknown transport {method}")
    return Transport(integrate(case.host, delta), flops + 2 * direction_work(delta), unlabeled, labels,
                     initial_error, final_error)
