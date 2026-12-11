"""Exact modular affine equations and held-out expression structures."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


FORWARD, RESIDUAL, INVERSE = range(3)
VOCABULARY = 11
WIDTH = 32


@dataclass(frozen=True)
class Domain:
    name: str
    prime: int
    code: tuple[int, ...]

    def __post_init__(self):
        if self.prime not in (5, 7, 11) or sorted(self.code) != list(range(self.prime)):
            raise ValueError("Expected a permutation of the symbols of a supported prime field")

    def encode(self, value):
        return np.asarray(self.code)[value]


def codebook(prime, seed):
    return tuple(np.random.default_rng(seed).permutation(prime).tolist())


SOURCE_DOMAINS = tuple(Domain(f"F{prime}-source-{index}", prime, codebook(prime, [73000, prime, index]))
                       for prime in (5, 7) for index in range(6))
TEST_DOMAINS = (
    Domain("F7-identity", 7, tuple(range(7))),
    Domain("F7-heldout-code", 7, codebook(7, 73107)),
    Domain("F11-heldout-field", 11, tuple(range(11))),
)
assert not ({(d.prime, d.code) for d in SOURCE_DOMAINS} & {(d.prime, d.code) for d in TEST_DOMAINS})


def apply(mode, a, b, x, prime):
    if mode == FORWARD:
        return (a * x + b) % prime
    if mode == RESIDUAL:
        return (a * x - b) % prime
    if mode == INVERSE:
        reciprocal = np.array([0] + [pow(value, -1, prime) for value in range(1, prime)])
        return (reciprocal[a] * (x - b)) % prime
    raise ValueError(f"Unknown algebra operation {mode}")


@dataclass(frozen=True)
class Transitions:
    inputs: Tensor  # (coefficient a, coefficient b, current value, mode)
    target: Tensor


def pack(domain, a, b, x, mode):
    target = apply(mode, a, b, x, domain.prime)
    inputs = np.stack((domain.encode(a), domain.encode(b), domain.encode(x), np.full_like(a, mode)), axis=-1)
    return Transitions(torch.from_numpy(inputs), torch.from_numpy(domain.encode(target)))


def sample_transitions(rng, domain, count, mode):
    prime = domain.prime
    additive = rng.random(count) < 0.5
    a = np.where(additive, 1, rng.integers(2, prime, count))
    b = np.where(additive, rng.integers(prime, size=count), 0)
    return pack(domain, a, b, rng.integers(prime, size=count), mode)


def transition_grid(domain, mode):
    prime = domain.prime
    a, b, x = np.meshgrid(np.arange(1, prime), np.arange(prime), np.arange(prime), indexing="ij")
    keep = (a == 1) | (b == 0)
    return pack(domain, a[keep], b[keep], x[keep], mode)


@dataclass(frozen=True)
class EquationBatch:
    a: Tensor
    b: Tensor
    modes: tuple[int, ...]
    initial: Tensor
    target: Tensor


SPLITS = ("solve_short", "solve_deep", "solve_alternating", "solve_substitute", "retain_forward", "retain_residual")
PRIMARY = "solve_deep"


def episode(rng, domain, count, split):
    prime = domain.prime
    length = {"solve_short": 2, "solve_deep": 5, "solve_alternating": 6,
              "solve_substitute": 4, "retain_forward": 4, "retain_residual": 3}[split]
    a = rng.integers(1, prime, (count, length))
    b = rng.integers(prime, size=(count, length))
    if split == "solve_alternating":
        a[:, ::2] = 1
        b[:, ::2] = rng.integers(1, prime, size=(count, length // 2))
        a[:, 1::2] = rng.integers(2, prime, size=(count, length // 2))
        b[:, 1::2] = 0
    start = rng.integers(prime, size=count)
    value = start.copy()
    if split.startswith("solve"):
        for column in range(length):
            value = apply(FORWARD, a[:, column], b[:, column], value, prime)
        initial, target = value, start.copy()
        a, b = a[:, ::-1], b[:, ::-1]
        modes = (INVERSE,) * length
        if split == "solve_substitute":
            other_a = rng.integers(1, prime, (count, 3))
            other_b = rng.integers(prime, size=(count, 3))
            for column in range(other_a.shape[1]):
                target = apply(FORWARD, other_a[:, column], other_b[:, column], target, prime)
            a = np.concatenate((a, other_a), axis=1)
            b = np.concatenate((b, other_b), axis=1)
            modes += (FORWARD,) * 3
    else:
        mode = FORWARD if split == "retain_forward" else RESIDUAL
        for column in range(length):
            value = apply(mode, a[:, column], b[:, column], value, prime)
        initial, target, modes = start, value, (mode,) * length
    # The public expression schedule decomposes each affine stage into its two typed moves.
    schedule_a, schedule_b = [], []
    for column, mode in enumerate(modes):
        identity, zero = np.ones(count, dtype=int), np.zeros(count, dtype=int)
        scale, shift = (a[:, column], zero), (identity, b[:, column])
        first, second = (shift, scale) if mode == INVERSE else (scale, shift)
        schedule_a.extend((first[0], second[0]))
        schedule_b.extend((first[1], second[1]))
    return EquationBatch(torch.from_numpy(domain.encode(np.stack(schedule_a, axis=1))),
                         torch.from_numpy(domain.encode(np.stack(schedule_b, axis=1))),
                         tuple(mode for mode in modes for _ in range(2)),
                         torch.from_numpy(domain.encode(initial)), torch.from_numpy(domain.encode(target)))
