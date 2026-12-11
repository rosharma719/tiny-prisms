"""A small MLP solver and a larger transformer with an internal solver readout."""

import torch
from torch import nn
from torch.nn import functional as F

from .algebra import INVERSE, VOCABULARY, WIDTH, EquationBatch, transition_grid


class AlgebraSpecialist(nn.Module):
    def __init__(self):
        super().__init__()
        self.retrieval = nn.Sequential(nn.Linear(3 * VOCABULARY, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH), nn.GELU())
        self.readout = nn.Linear(WIDTH, VOCABULARY)

    def represent(self, inputs):
        values = F.one_hot(inputs[..., :3], VOCABULARY).float().flatten(-2)
        return self.retrieval(values)

    def forward(self, inputs):
        return self.readout(self.represent(inputs))


class AlgebraHost(nn.Module):
    def __init__(self):
        super().__init__()
        self.symbol = nn.Embedding(VOCABULARY, WIDTH)
        self.role = nn.Parameter(torch.randn(4, WIDTH) * 0.1)
        self.mode = nn.Embedding(3, WIDTH)
        self.encoder = nn.TransformerEncoderLayer(WIDTH, nhead=2, dim_feedforward=2 * WIDTH,
                                                  dropout=0, batch_first=True)
        self.readouts = nn.ModuleList(nn.Linear(WIDTH, VOCABULARY) for _ in range(3))

    def represent(self, inputs):
        symbols = self.symbol(inputs[:, :3])
        mode = self.mode(inputs[:, 3:]).reshape(len(inputs), 1, WIDTH)
        tokens = torch.cat((symbols, mode), dim=1) + self.role
        return self.encoder(tokens)[:, 2]

    def logits(self, representation, mode):
        return self.readouts[mode](representation)

    def forward(self, inputs, mode):
        return self.logits(self.represent(inputs), mode)


def tables_for(host, expert, domain, modes):
    """Cache the model's atomic predictions for evaluation on nested expressions."""
    prime = domain.prime
    tables = {}
    for mode in set(modes):
        inputs = transition_grid(domain, mode).inputs
        if mode == INVERSE and expert is not None:
            logits = expert(inputs)[:, :prime]
        elif host is not None:
            logits = host(inputs, mode)[:, :prime]
        else:
            raise ValueError("The specialist has no forward or residual executor")
        transition = torch.zeros((prime,) * 4)
        a, b, x, _ = inputs.T
        transition[a, b, x] = logits.softmax(-1)
        tables[mode] = transition
    return tables


def evaluate_equation(tables, batch: EquationBatch, prime):
    state = F.one_hot(batch.initial, prime).float()
    for index, mode in enumerate(batch.modes):
        transitions = tables[mode][batch.a[:, index], batch.b[:, index]]
        state = torch.bmm(state.unsqueeze(1), transitions).squeeze(1)
    return state


def matrix_flops(kind):
    if kind == "specialist":
        return 2 * (3 * VOCABULARY * WIDTH + WIDTH**2 + WIDTH * VOCABULARY)
    tokens = 4
    return 2 * (8 * tokens * WIDTH**2 + 2 * tokens**2 * WIDTH + WIDTH * VOCABULARY)
