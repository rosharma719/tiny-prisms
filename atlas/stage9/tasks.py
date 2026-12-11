"""Finite-field guards and proof graphs with matched counterfactual pairs."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from ..stage5.algebra import INVERSE, TEST_DOMAINS, apply


PRIME = TEST_DOMAINS[-1].prime
NODES = 12
ROUNDS = 6


@dataclass(frozen=True)
class Proof:
    equations: Tensor
    edges: Tensor
    present: Tensor
    source: Tensor
    goal: Tensor
    proof: Tensor
    witness: Tensor
    depth: int


def route(edges, present, start, guards, depth):
    """Exact forward chaining, with a separate logical state for each witness."""
    count, _, values = guards.shape
    rows = np.arange(count)
    left, right = edges[..., 0], edges[..., 1]
    state = np.zeros((count, NODES, values), dtype=bool)
    state[rows, start] = True
    for _ in range(depth):
        step = state[rows[:, None], left] & present[..., None] & guards
        reached = state.copy()
        np.logical_or.at(reached, (rows[:, None], right), step)
        state = reached
    return state


def wires(depth):
    layers = [[0], *[[2 * stage + 1, 2 * stage + 2] for stage in range(depth - 1)], [2 * depth - 1]]
    edges, track = [], []
    for left, right in zip(layers, layers[1:]):
        track.append(len(edges))
        edges.extend((i, j) for i in left for j in right)
    return np.asarray(edges), np.asarray(track)


def paired_proofs(rng, pairs, depth, intervention):
    """Pair each true claim with a false claim differing in one evidence item."""
    template, track = wires(depth)
    wanted = pairs
    parts = [[] for _ in range(7)]
    for _ in range(80):
        if wanted == 0:
            break
        rows = np.arange(wanted)
        renumber = rng.random((wanted, NODES)).argsort(axis=1)
        edges = renumber[:, template]
        start, goal = renumber[:, 0], renumber[:, 2 * depth - 1]
        present = rng.random((wanted, len(template))) < 0.7
        present[:, track] = True
        witness = rng.integers(PRIME, size=wanted)
        solved = rng.integers(PRIME, size=present.shape)
        solved[:, track] = witness[:, None]
        a = rng.integers(1, PRIME, size=present.shape)
        b = rng.integers(PRIME, size=present.shape)
        equations = np.stack((a, b, (a * solved + b) % PRIME), axis=-1)
        flags = solved[..., None] == np.arange(PRIME)
        positive = route(edges, present, start, flags, depth)
        # Keep most of the proof intact. Only a selected middle/late edge changes.
        selected = track[rng.integers(1, depth, size=wanted)]
        neg_solved, neg_present = solved.copy(), present.copy()
        if intervention == "algebra":
            neg_solved[rows, selected] = (witness + rng.integers(1, PRIME, size=wanted)) % PRIME
        elif intervention == "logic":
            neg_present[rows, selected] = False
        else:
            raise ValueError(f"Unknown intervention {intervention}")
        neg_equations = np.stack((a, b, (a * neg_solved + b) % PRIME), axis=-1)
        negative = route(edges, neg_present, start, neg_solved[..., None] == np.arange(PRIME), depth)
        union = route(edges, neg_present, start, np.ones((*present.shape, 1), dtype=bool), depth)
        keep = ~negative[rows, goal].any(axis=-1) & union[rows, goal, 0]
        # Avoid a spurious ordering cue from the planted path's location in the edge list.
        shuffle = rng.random(present.shape).argsort(axis=1)
        for storage, yes, no, is_edge_data in zip(
            parts,
            (equations, edges, present, start, goal, positive, witness),
            (neg_equations, edges, neg_present, start, goal, negative, witness),
            (True, True, True, False, False, False, False),
        ):
            if is_edge_data:
                yes, no = yes[rows[:, None], shuffle], no[rows[:, None], shuffle]
            storage.append(np.stack((yes[keep], no[keep]), axis=1).reshape(-1, *yes.shape[1:]))
        wanted -= int(keep.sum())
    if wanted:
        raise RuntimeError(f"Unable to construct {pairs} {intervention} proof pairs at depth {depth}")
    return Proof(*(torch.from_numpy(np.concatenate(column)) for column in parts), depth)


def algebra(rng, count):
    b, y = rng.integers(PRIME, size=(2, count))
    a = rng.integers(1, PRIME, size=count)
    target = apply(INVERSE, a, b, y, PRIME)
    return torch.from_numpy(np.stack((a, b, y), axis=-1)), torch.from_numpy(target)


def algebra_grid():
    a, b, y = np.meshgrid(np.arange(1, PRIME), np.arange(PRIME), np.arange(PRIME), indexing="ij")
    return torch.from_numpy(np.stack((a.ravel(), b.ravel(), y.ravel()), axis=-1)), torch.from_numpy(
        apply(INVERSE, a.ravel(), b.ravel(), y.ravel(), PRIME)
    )


def verified_facts(batch):
    """The B task gets the truth of each local premise, without doing algebra."""
    a, b, y = batch.equations.unbind(dim=-1)
    enabled = (a * batch.witness[:, None] + b) % PRIME == y
    selected = batch.proof.gather(2, batch.witness[:, None, None].expand(-1, NODES, 1)).squeeze(-1)
    return enabled, selected


def take(batch, selected):
    return Proof(batch.equations[selected], batch.edges[selected], batch.present[selected], batch.source[selected],
                 batch.goal[selected], batch.proof[selected], batch.witness[selected], batch.depth)
