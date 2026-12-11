"""Stage 5 equations plus ordered deduction and quadratic arithmetic chains."""

import numpy as np
import torch

from ..stage5.algebra import EquationBatch, Transitions, transition_grid
from .models import LOGIC, QUADRATIC


EXTRA_TASKS = {LOGIC: "logic_chain", QUADRATIC: "quadratic_chain"}


def apply(mode, a, b, x, prime):
    if mode == LOGIC:
        return np.where(x == a, b, x)
    if mode == QUADRATIC:
        return (x * x + b) % prime
    raise ValueError(f"Unsupported extra task {mode}")


def sample_extra(rng, domain, count, mode):
    p = domain.prime
    a, b, x = rng.integers(p, size=(3, count))
    if mode == LOGIC:
        # Balance examples that fire a rule with examples that retain the previous value.
        x = np.where(rng.random(count) < 0.5, a, (a + rng.integers(1, p, count)) % p)
    else:
        a = np.ones_like(a)
    labels = apply(mode, a, b, x, p)
    values = np.stack((domain.encode(a), domain.encode(b), domain.encode(x), np.full_like(a, mode)), axis=-1)
    return Transitions(torch.from_numpy(values), torch.from_numpy(domain.encode(labels)))


def grid(domain, mode):
    if mode not in EXTRA_TASKS:
        return transition_grid(domain, mode).inputs
    p = domain.prime
    possible = np.arange(p)
    a, b, x = np.meshgrid(possible if mode == LOGIC else np.array([1]), possible, possible, indexing="ij")
    values = np.stack((domain.encode(a.ravel()), domain.encode(b.ravel()), domain.encode(x.ravel()),
                       np.full(a.size, mode)), axis=-1)
    return torch.from_numpy(values)


def chain(rng, domain, count, mode, length=5):
    p = domain.prime
    target = initial = rng.integers(p, size=count)
    a, b = rng.integers(p, size=(2, count, length))
    if mode == QUADRATIC:
        a.fill(1)
    for column in range(length):
        if mode == LOGIC:
            a[:, column] = np.where(rng.random(count) < 0.55, target, (target + rng.integers(1, p, count)) % p)
        target = apply(mode, a[:, column], b[:, column], target, p)
    return EquationBatch(torch.from_numpy(domain.encode(a)), torch.from_numpy(domain.encode(b)), (mode,) * length,
                         torch.from_numpy(domain.encode(initial)), torch.from_numpy(domain.encode(target)))
