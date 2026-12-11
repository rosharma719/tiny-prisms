"""Procedural entity and grid tasks with exact primitive transitions."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from torch import Tensor

from reasoning_tasks.grammar import Transform, spatial_cell


SIDE = 3
ENTITIES = SIDE**2
OPERATIONS = ("binding", "correspondence", "comparison", "constraint", "transformation")
BIND, MATCH, COMPARE, CONSTRAIN, TRANSFORM = range(len(OPERATIONS))
NOVEL = len(OPERATIONS)
DEMONSTRATIONS = 4
MAX_DEPTH = 4
HELD_OUT = ((BIND, COMPARE), (MATCH, CONSTRAIN), (TRANSFORM, BIND))
SPLITS = ("induction", "composition", "depth", "constructible", "novel")
ECONOMICS = ("analogy", "deduction", "spatial")
FIELDS = {}
offset = 0
for name, width in (("position", 9), ("binding", 9), ("left_tag", 5), ("right_tag", 5),
                    ("scores", 2), ("choices", 18), ("requirements", 6), ("assignment", 6),
                    ("symmetry", 3), ("shift", 2)):
    FIELDS[name] = slice(offset, offset + width)
    offset += width
FEATURES = offset


def grammar(depth):
    return tuple(rule for length in range(1, depth + 1) for rule in product(range(len(OPERATIONS)), repeat=length))


def permitted(rule):
    return all(pair not in HELD_OUT for pair in zip(rule, rule[1:]))


def patterns(split):
    train = tuple(rule for rule in grammar(2) if permitted(rule))
    if split in ("train", "induction"):
        return train
    if split == "composition":
        return HELD_OUT
    if split == "depth":
        return tuple(rule for rule in grammar(3) if len(rule) == 3 and permitted(rule))
    if split == "constructible":
        # Treat the reserved binding–comparison pair as a macro in a longer rule.
        return ((BIND, COMPARE, TRANSFORM, CONSTRAIN), (MATCH, TRANSFORM, BIND, COMPARE))
    if split == "novel":
        return ((NOVEL,),)
    families = {"analogy": (BIND, MATCH), "deduction": (COMPARE, CONSTRAIN), "spatial": (MATCH, TRANSFORM)}
    return tuple(rule for rule in train if len(rule) == 2 and set(rule) == set(families[split]))


def one_hot(values, count):
    return np.eye(count, dtype=np.float32)[values]


def permutation(rng, count, size=ENTITIES):
    return rng.random((count, size)).argsort(axis=-1)


def spatial_maps():
    by_operation = []
    for operation in (Transform.ROTATE, Transform.REFLECT):
        result = [spatial_cell(operation, row, column, SIDE, SIDE)
                  for row, column in product(range(SIDE), repeat=2)]
        by_operation.append(np.array([row * SIDE + column for row, column in result]))
    rotate, reflect = by_operation
    return np.stack((rotate, reflect, rotate[rotate]))


SPATIAL_MAPS = spatial_maps()


def scenes(rng, count):
    """Return card features and six exact transitions. Only five exist in the training library."""
    positions = np.broadcast_to(np.eye(ENTITIES, dtype=np.float32), (count, ENTITIES, ENTITIES))
    binding = permutation(rng, count)
    reshuffle = permutation(rng, count)
    left_tag = permutation(rng, count, 32)[:, :ENTITIES]
    right_tag = np.take_along_axis(left_tag, reshuffle, axis=1)
    correspondence = reshuffle.argsort(axis=1)
    bits = np.arange(5)
    scores = rng.random((count, ENTITIES, 2))
    first = rng.integers(ENTITIES, size=(count, ENTITIES))
    second = (first + rng.integers(1, ENTITIES, size=first.shape)) % ENTITIES
    comparison = np.where(scores[..., 0] > scores[..., 1], first, second)

    assignments = permutation(rng, count)
    permitted_x = rng.integers(SIDE, size=(count, ENTITIES))
    parity = rng.integers(SIDE, size=(count, ENTITIES))
    valid_assignment = SIDE * permitted_x + (parity - permitted_x) % SIDE
    constraint = np.take_along_axis(assignments.argsort(axis=1), valid_assignment, axis=1)

    symmetry = rng.integers(len(SPATIAL_MAPS), size=count)
    shift = rng.integers(1, SIDE, size=count)
    entity = np.arange(ENTITIES)
    novel = (entity // SIDE * SIDE)[None, :] + (entity[None, :] + shift[:, None]) % SIDE
    cards = np.concatenate((
        positions, one_hot(binding, ENTITIES), (left_tag[..., None] >> bits) & 1, (right_tag[..., None] >> bits) & 1,
        scores, one_hot(first, ENTITIES), one_hot(second, ENTITIES), one_hot(permitted_x, SIDE), one_hot(parity, SIDE),
        one_hot(assignments // SIDE, SIDE), one_hot(assignments % SIDE, SIDE),
        np.broadcast_to(one_hot(symmetry, 3)[:, None], (count, ENTITIES, 3)),
        np.broadcast_to(one_hot(shift - 1, 2)[:, None], (count, ENTITIES, 2)),
    ), axis=-1, dtype=np.float32)
    return cards, np.stack((binding, correspondence, comparison, constraint, SPATIAL_MAPS[symmetry], novel), axis=1)


@dataclass(frozen=True)
class Episode:
    cards: Tensor
    starts: Tensor
    demonstrated: Tensor
    target: Tensor
    exact: Tensor  # Evaluator-only transition tables and program IDs.
    rules: tuple[tuple[int, ...], ...]


def solutions(transitions, starts, rules):
    """Enumerate the exact integer outputs of every candidate rule on each scene."""
    outcomes = np.broadcast_to(starts[..., None], (*starts.shape, len(rules))).copy()
    rows = np.arange(starts.shape[0])[:, None, None]
    demos = np.arange(starts.shape[1])[None, :, None]
    for hop in range(max(map(len, rules))):
        active = np.array([len(rule) > hop for rule in rules])
        operations = [rule[hop] if len(rule) > hop else BIND for rule in rules]
        outcomes[..., active] = transitions[rows, demos, np.asarray(operations)[active], outcomes[..., active]]
    return outcomes


def episodes(rng, count, split):
    cases = DEMONSTRATIONS + 1
    available = patterns(split)
    features, initial, tables, final, selected = [], [], [], [], []
    remaining = count
    for _ in range(100):
        cards, exact = scenes(rng, remaining * cases)
        cards = cards.reshape(remaining, cases, ENTITIES, FEATURES)
        exact = exact.reshape(remaining, cases, NOVEL + 1, ENTITIES)
        starts = rng.integers(ENTITIES, size=(remaining, cases))
        rule_ids = rng.integers(len(available), size=remaining)
        result = solutions(exact, starts, available)[np.arange(remaining), :, rule_ids]
        keep = np.ones(remaining, dtype=bool)
        if split == "novel":
            # Certify that the demonstration set has no explanation in the old grammar.
            known = solutions(exact, starts, grammar(MAX_DEPTH))
            keep = ~np.any(np.all(known[:, :-1] == result[:, :-1, None], axis=1), axis=1)
        features.append(cards[keep])
        initial.append(starts[keep])
        tables.append(exact[keep])
        final.append(result[keep])
        selected.extend(available[index] for index in rule_ids[keep])
        remaining -= int(keep.sum())
        if remaining == 0:
            cards, starts, exact, result = (torch.from_numpy(np.concatenate(part))
                                            for part in (features, initial, tables, final))
            return Episode(cards, starts, result[:, :-1], result[:, -1], exact, tuple(selected))
    raise RuntimeError(f"Could not sample enough {split} episodes")
