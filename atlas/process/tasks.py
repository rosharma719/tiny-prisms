"""A bounded array-program lab with exact traces and state interventions."""

from dataclasses import dataclass
from itertools import product

import torch

CELLS = 4
VALUES = 5
STEPS = 3
PLACE = torch.tensor([VALUES**i for i in range(CELLS)])
STATES = (torch.arange(VALUES**CELLS)[:, None] // PLACE) % VALUES


@dataclass(frozen=True)
class Primitive:
    name: str
    family: str
    transition: torch.Tensor


def primitives():
    for source, target in product(range(CELLS), repeat=2):
        if source != target:
            output = STATES.clone()
            output[:, target] = STATES[:, source]
            yield Primitive(f"copy-{source}-{target}", "copy", output)
    for shift in (1, 2, 3):
        yield Primitive(f"rotate-{shift}", "permute", STATES.roll(shift, dims=-1))
    yield Primitive("reverse", "permute", STATES.flip(-1))
    for cell in range(CELLS):
        output = STATES.clone()
        output[:, cell] = (output[:, cell] + 1) % VALUES
        yield Primitive(f"increment-{cell}", "value", output)
    for target in range(CELLS - 1):
        output = STATES.clone()
        output[:, target : target + 2] = output[:, target : target + 2].sort().values
        yield Primitive(f"compare-{target}", "compare", output)


class Lab:
    def __init__(self, extra_primitives=()):
        self.ops = (*primitives(), *extra_primitives)
        self.transitions = torch.stack([op.transition for op in self.ops])
        families = {
            family: [i for i, op in enumerate(self.ops) if op.family == family]
            for family in ("copy", "permute", "value", "compare")
        }
        copy, permute, value, compare = families.values()
        known = sorted(copy + permute + value)
        # Permute → value → copy is withheld as an ordered family pattern.
        composition = set(product(permute, value, copy))
        # A copy src→dst makes a subsequent read of src or dst observationally equivalent.
        self.pairs = torch.tensor([
            ((first, read_source, finish), (first, read_target, finish))
            for first, read_source, read_target in self._copy_pairs(copy)
            for finish in value
        ])
        paired = {tuple(program) for program in self.pairs.flatten(0, 1).tolist()}
        train, familiar = [], []
        for program in product(known, repeat=STEPS):
            if program in composition or program in paired:
                continue
            first, middle, last = program
            split = familiar if (13 * first + 7 * middle + 3 * last) % 31 == 0 else train
            split.append(program)
        heldout_behavior = set(self.signatures(sorted(composition)))
        self.train = torch.tensor([
            program for program, signature in zip(train, self.signatures(train), strict=True)
            if signature not in heldout_behavior
        ])
        self.panels = {
            "familiar_primitives": torch.tensor(familiar),
            "heldout_composition": torch.tensor(sorted(composition)),
            "heldout_compare": torch.tensor(list(product(known, compare, known))),
            "identical_traces": self.pairs.flatten(0, 1),
        }
        order = torch.randperm(len(STATES), generator=torch.Generator().manual_seed(957))
        self.train_inputs, self.test_inputs = order[:-125], order[-125:]

    def _copy_pairs(self, copies):
        lookup = {self.ops[i].name: i for i in copies}
        for source, target, output in product(range(CELLS), repeat=3):
            if len({source, target, output}) == 3:
                yield (
                    lookup[f"copy-{source}-{target}"],
                    lookup[f"copy-{source}-{output}"],
                    lookup[f"copy-{target}-{output}"],
                )

    def step(self, op, state):
        return self.transitions[op[:, None], (state * PLACE).sum(-1)]

    def signatures(self, programs):
        """Identify extensional aliases exactly on the full finite input domain."""
        table = (self.transitions * PLACE).sum(-1)
        all_inputs = torch.arange(len(STATES))
        for batch in torch.tensor(programs).split(256):
            state = all_inputs.expand(len(batch), -1)
            for op in batch.T:
                state = table[op[:, None], state]
            yield from (row.tobytes() for row in state.to(torch.int16).numpy())

    def sample(self, programs, shots, queries, rng, *, evaluation=False, paired=False):
        """Use disjoint support and query inputs and apply one-cell state replacements."""
        count = len(programs)
        episodes = count // 2 if paired else count
        pool = self.train_inputs
        sampled = torch.rand((episodes, len(pool)), generator=rng).argsort(dim=-1)
        support = pool[sampled[:, :shots]]
        if evaluation:
            query = self.test_inputs[
                torch.rand((episodes, len(self.test_inputs)), generator=rng).argsort(dim=-1)[:, :queries]
            ]
        else:
            query = pool[sampled[:, shots : shots + queries]]
        if paired:
            support = support.repeat_interleave(2, dim=0)
            query = query.repeat_interleave(2, dim=0)
        initial = STATES[torch.cat((support, query), dim=-1)]
        state = initial
        trace = [state]
        interventions, effects = [], []
        for t, op in enumerate(programs.T):
            positions = torch.randint(CELLS, (episodes, shots + queries, 1), generator=rng)
            deltas = torch.randint(1, VALUES, positions.shape, generator=rng)
            if paired:
                positions = positions.repeat_interleave(2, dim=0)
                deltas = deltas.repeat_interleave(2, dim=0)
                if t == 1:
                    # Break the invariant by changing the target of the preceding copy.
                    for first in programs[:, 0].unique():
                        target = int(self.ops[first].name.rsplit("-", 1)[1])
                        positions[programs[:, 0] == first] = target
            replaced = state.scatter(-1, positions, (state.gather(-1, positions) + deltas) % VALUES)
            interventions.append(replaced)
            effects.append(self.step(op, replaced))
            state = self.step(op, state)
            trace.append(state)
        trace = torch.stack(trace, dim=2)
        interventions = torch.stack(interventions, dim=2)
        effects = torch.stack(effects, dim=2)
        support_observations = torch.stack(
            (trace[:, :shots, :-1], trace[:, :shots, 1:],
             interventions[:, :shots], effects[:, :shots]),
            dim=3,
        )
        return support_observations, trace[:, shots:], interventions[:, shots:], effects[:, shots:]

    def suffix(self, programs, state, start):
        for op in programs[:, start:].T:
            state = self.step(op, state)
        return state
