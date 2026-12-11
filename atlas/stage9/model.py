"""A shared graph reasoner, scaled only by the number of learned channels."""

import torch
from torch import nn
from torch.nn import functional as F

from .tasks import NODES, PRIME, ROUNDS


class Reasoner(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width
        self.hidden = max(64, 4 * width)
        self.guard = nn.Sequential(nn.Linear(3 * PRIME, self.hidden), nn.GELU(),
                                   nn.Linear(self.hidden, self.hidden), nn.GELU())
        self.encode = nn.Linear(self.hidden, width)
        self.algebra = nn.Linear(width, PRIME)
        self.deduction = nn.Linear(width, 1)
        self.proof = nn.Linear(width, PRIME)
        self.propagation = nn.Linear(width, width, bias=False)
        nn.init.eye_(self.propagation.weight)

    def encode_guards(self, equations):
        digits = F.one_hot(equations, PRIME).float().flatten(-2)
        return self.encode(self.guard(digits))

    def solve(self, equations):
        return self.algebra(self.encode_guards(equations))

    def propagate(self, batch, payload):
        source, destination = batch.edges.unbind(-1)
        source = source[..., None].expand(-1, -1, self.width)
        destination = destination[..., None].expand_as(source)
        state = F.one_hot(batch.source, NODES).float()[..., None].expand(-1, -1, self.width)
        for _ in range(ROUNDS):
            messages = state.gather(1, source) * payload
            aggregate = torch.zeros_like(state).scatter_reduce(1, destination, messages, reduce="amax", include_self=True)
            state = torch.maximum(state, self.propagation(aggregate).clamp(0, 1))
        return state

    def prove(self, batch):
        payload = self.encode_guards(batch.equations).sigmoid() * batch.present[..., None]
        return self.proof(self.propagate(batch, payload))

    def deduce(self, batch, enabled):
        payload = (enabled & batch.present).float()[..., None]
        return self.deduction(self.propagate(batch, payload)).squeeze(-1)


class WitnessReasoner(Reasoner):
    """Use a fixed source of local witness probabilities, learned or exact."""

    def __init__(self, width):
        super().__init__(width)
        self.witness_input = nn.Linear(PRIME, width)

    def prove_from_witnesses(self, batch, witnesses):
        payload = self.witness_input(witnesses).sigmoid() * batch.present[..., None]
        return self.proof(self.propagate(batch, payload))


def matmul_flops(model, task, batch=1, edges=0):
    h, w = model.hidden, model.width
    encode = 2 * (3 * PRIME * h + h * h + h * w)
    if task == "A":
        return batch * (encode + 2 * w * PRIME)
    shared = 2 * NODES * ROUNDS * w * w
    if task == "B":
        return batch * (shared + 2 * NODES * w)
    if task == "witness":
        return batch * (2 * edges * PRIME * w + shared + 2 * NODES * w * PRIME)
    return batch * (edges * encode + shared + 2 * NODES * w * PRIME)
