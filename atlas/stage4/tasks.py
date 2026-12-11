"""Relational scenes with raw evidence, partition labels and exact audits."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


FORMATS = ("graph", "objects", "orbits", "analogy")
META_FAMILIES = ("direct", "reverse", "two_hop", "shared_successor")
RAW_CHANNELS = 4
FEATURES = 19


def compose(left, right):
    return (left.astype(np.int16) @ right.astype(np.int16)) > 0


def close_relation(edges):
    """Build a relation by repeated composition and union over a finite domain."""
    relation = edges | edges.swapaxes(-2, -1) | np.eye(edges.shape[-1], dtype=bool)
    while True:
        expanded = relation | compose(relation, relation)
        if np.array_equal(expanded, relation):
            return relation
        relation = expanded


def grouped_edges(rng, n, cycle=False):
    nodes = rng.permutation(n)
    boundary = n // 2 + (2 if cycle else 1)
    groups = (nodes[:boundary], nodes[boundary:])
    edges = np.zeros((n, n), dtype=bool)
    for group in groups:
        edges[group[:-1], group[1:]] = True
        if cycle:
            edges[group[-1], group[0]] = True
    return edges, groups


def encode_edges(rng, edges, representation):
    n = len(edges)
    empty = np.zeros_like(edges)
    if representation == "graph":
        return edges | edges.T, empty
    if representation == "orbits":
        return edges, empty
    if representation == "objects":
        pairs = np.argwhere(edges)
        context = rng.permutation(n)[:len(pairs)]
        incidence = empty.copy()
        incidence[pairs[:, 0], context] = True
        incidence[pairs[:, 1], context] = True
        return incidence, empty
    raise ValueError(f"Unknown representation {representation}")


def attributes(rng, n):
    tags = rng.permutation(32)[:n]
    right = tags[rng.permutation(n)]
    colors = rng.integers(4, size=n)
    return tags, right, colors


def encode(raw, left_tag, right_tag, colors):
    n = len(left_tag)
    bits = np.arange(5)
    left = (left_tag[:, None] >> bits) & 1
    right = (right_tag[:, None] >> bits) & 1
    color = (colors[:, None] >> np.arange(2)) & 1
    broadcast = lambda values, axis: np.broadcast_to(np.expand_dims(values, axis), (n, n, values.shape[-1]))
    return np.concatenate((raw.transpose(1, 2, 0), np.eye(n)[..., None], broadcast(left, 1), broadcast(right, 0),
                           broadcast(color, 1), broadcast(color, 0)), axis=-1, dtype=np.float32)


@dataclass(frozen=True)
class Examples:
    inputs: Tensor
    labels: Tensor
    raw: np.ndarray

    def prefix(self, count):
        return Examples(self.inputs[:count], self.labels[:count], self.raw[:count])


def stack(rows):
    inputs, targets, raw = zip(*rows)
    return Examples(torch.from_numpy(np.stack(inputs)), torch.from_numpy(np.stack(targets)), np.stack(raw))


def primitive_batch(rng, count, n=8):
    """Equality on attributes, one-to-one correspondence, and permutation composition."""
    def scene():
        tags, right, colors = attributes(rng, n)
        raw = np.stack([np.eye(n, dtype=bool)[rng.permutation(n)] for _ in range(RAW_CHANNELS)])
        labels = np.stack((colors[:, None] == colors[None], tags[:, None] == right[None], compose(raw[0], raw[1])), axis=-1)
        return encode(raw, tags, right, colors), labels, raw

    return stack([scene() for _ in range(count)])


def meta_examples(rng, count, n, family):
    """Local relations. No equivalence, transitive closure, or quotient labels."""
    rows = []
    for _ in range(count):
        raw = rng.random((RAW_CHANNELS, n, n)) < 0.26
        for layer in raw:
            np.fill_diagonal(layer, False)
        if family == "direct":
            label = raw[0] & ~raw[1]
        elif family == "reverse":
            label = raw[0].T & raw[1]
        elif family == "two_hop":
            label = compose(raw[0], raw[1]) & ~raw[2]
        elif family == "shared_successor":
            label = compose(raw[0], raw[1].T) & ~raw[2]
        else:
            raise ValueError(f"Unknown meta-learning family {family}")
        rows.append((encode(raw, *attributes(rng, n)), label, raw))
    return stack(rows)


def concept_examples(rng, count, n, representation, slot, concept="equivalence"):
    """Build independent scenes for one latent meaning of the two evidence slots."""
    rows = []
    for _ in range(count):
        edges, groups = grouped_edges(rng, n, cycle=representation == "orbits")
        other, _ = grouped_edges(rng, n, cycle=representation == "orbits")
        raw = np.zeros((RAW_CHANNELS, n, n), dtype=bool)
        tags, right, colors = attributes(rng, n)
        correspondence = tags[:, None] == right[None, :]
        if representation == "analogy":
            # The learned model sees the tags, never the precomputed correspondence.
            raw[slot + 2] = compose(correspondence.T, edges)
            raw[3 - slot] = compose(correspondence.T, other)
        else:
            raw[slot], raw[slot + 2] = encode_edges(rng, edges, representation)
            raw[1 - slot], raw[3 - slot] = encode_edges(rng, other, representation)
        relation = close_relation(edges)
        if concept == "quotient":
            if representation != "graph":
                raise ValueError("Quotient acquisition uses two graph slots and a separate directed bridge channel")
            bridge = rng.choice(2)
            raw[3, rng.choice(groups[bridge]), rng.choice(groups[1 - bridge])] = True
            relation = compose(compose(relation, raw[3]), relation)
        elif concept != "equivalence":
            raise ValueError(f"Unknown concept {concept}")
        audit = np.concatenate((raw, correspondence[None]), axis=0)
        rows.append((encode(raw, tags, right, colors), relation, audit))
    return stack(rows)


def candidate_edges(raw, slot, lift):
    observed = raw[..., slot, :, :]
    if lift == "direct":
        return observed
    if lift == "shared_context":
        return compose(observed, observed.swapaxes(-2, -1))
    if lift == "tagged_path":
        return compose(raw[..., RAW_CHANNELS, :, :], raw[..., slot + 2, :, :])
    raise ValueError(f"Unknown evidence lift {lift}")


LIFTS = ("direct", "shared_context", "tagged_path")


def symbolic_rule(raw, slot, lift, mode):
    base = candidate_edges(raw, slot, lift)
    if mode == "direct":
        return base
    symmetric = base | base.swapaxes(-2, -1) | np.eye(base.shape[-1], dtype=bool)
    if mode == "bounded":
        return symmetric | compose(symmetric, symmetric)
    closed = close_relation(base)
    if mode == "fixed_point":
        return closed
    if mode == "quotient":
        return compose(compose(closed, raw[..., 3, :, :]), closed)
    raise ValueError(f"Unknown symbolic rule {mode}")


def rule_candidates(support, modes):
    outputs = support.labels.numpy()
    return [(slot, lift, mode) for mode in modes for slot in (0, 1) for lift in LIFTS
            if np.array_equal(symbolic_rule(support.raw, slot, lift, mode), outputs)]


def acquisition_trial(seed, representation, slot, concept, shots, query, size):
    """Select supports that identify the intended rule within the declared symbolic language."""
    rng = np.random.default_rng(seed)
    mode = "quotient" if concept == "quotient" else "fixed_point"
    for _ in range(100):
        support = concept_examples(rng, shots, 8, representation, slot, concept)
        candidates = rule_candidates(support.prefix(1), ("direct", "bounded", mode))
        if candidates and all(candidate[0] == slot and candidate[2] == mode for candidate in candidates):
            # Equivalent lifts can survive. Reject supports if they disagree on fresh witnesses.
            witness = concept_examples(rng, 12, size, representation, slot, concept)
            if all(np.array_equal(symbolic_rule(witness.raw, *candidate), witness.labels.numpy()) for candidate in candidates):
                return support, concept_examples(rng, query, size, representation, slot, concept)
    raise RuntimeError(f"Could not construct an identifiable {representation} {concept} demonstration")
