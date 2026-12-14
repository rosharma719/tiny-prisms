"""A set encoder, graph executor, and hypernetwork for standalone array specialists."""

from dataclasses import dataclass
from math import prod

import torch
from torch import nn
from torch.nn import functional as F

from .tasks import CELLS, STEPS, VALUES

LATENT = 32
FEATURES = CELLS * VALUES
HIDDEN = 24


def one_hot(state):
    return F.one_hot(state, VALUES).float()


def next_state(logits):
    soft = logits.softmax(-1)
    hard = one_hot(logits.argmax(-1))
    return hard + (soft - soft.detach()) if torch.is_grad_enabled() else hard


def graph_inputs(states, messages):
    # Cell identity matters even when every cell has the same value.
    positions = torch.eye(CELLS, dtype=states.dtype, device=states.device)
    return torch.cat((states, messages, positions.expand(*states.shape[:-1], CELLS)), dim=-1)


class ProcessEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(4 * FEATURES, LATENT), nn.GELU())
        self.attention = nn.MultiheadAttention(LATENT, num_heads=4, batch_first=True)
        self.normalize = nn.LayerNorm(LATENT)
        self.compose = nn.GRU(LATENT, LATENT, batch_first=True, bidirectional=True)
        self.code = nn.Linear(3 * LATENT, LATENT)

    def forward(self, observations, evidence):
        batch, shots = observations.shape[:2]
        states = one_hot(observations)
        if evidence == "trace":
            states[:, :, :, 2:] = 0
        if evidence == "io":
            endpoints = torch.zeros_like(states)
            endpoints[:, :, 0, 0] = states[:, :, 0, 0]
            endpoints[:, :, -1, 1] = states[:, :, -1, 1]
            states = endpoints
        states = states.transpose(1, 2).reshape(batch * STEPS, shots, -1)
        tokens = self.project(states)
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        steps = self.normalize(tokens + attended).mean(dim=1).reshape(batch, STEPS, LATENT)
        composed, _ = self.compose(steps)
        return self.code(torch.cat((steps, composed), dim=-1))


class GraphExecutor(nn.Module):
    """Update cell nodes by mixing their messages, conditioned on the current code."""

    def __init__(self):
        super().__init__()
        self.edge = nn.Linear(LATENT, CELLS * CELLS)
        self.update = nn.Sequential(nn.Linear(2 * VALUES + CELLS + LATENT, HIDDEN), nn.GELU(),
                                    nn.Linear(HIDDEN, VALUES))

    def forward(self, code, states):
        edges = self.edge(code).unflatten(-1, (CELLS, CELLS)).softmax(-1)
        messages = torch.einsum("bij,bqjv->bqiv", edges, states)
        context = code[:, None, None, :].expand(*states.shape[:-1], LATENT)
        return self.update(torch.cat((graph_inputs(states, messages), context), dim=-1)) + states


@dataclass(frozen=True)
class Architecture:
    name: str
    shapes: tuple

    @property
    def count(self):
        return sum(prod(shape) for shape in self.shapes)

    def transition(self, weights, states):
        """Apply one batch of parameters to a batch of independent specialists."""
        tensors = tuple(chunk.unflatten(-1, shape) for chunk, shape in zip(
            weights.split([prod(shape) for shape in self.shapes], dim=-1), self.shapes, strict=True
        ))
        if self.name == "mlp":
            first, bias, last, output = tensors
            hidden = F.gelu(torch.einsum("bqi,bih->bqh", states.flatten(-2), first) + bias[:, None])
            logits = torch.einsum("bqh,bho->bqo", hidden, last) + output[:, None]
            return logits.unflatten(-1, (CELLS, VALUES)) + states

        edges, first, bias, last, output = tensors
        messages = torch.einsum("bij,bqjv->bqiv", edges.softmax(-1), states)
        inputs = graph_inputs(states, messages)
        hidden = F.gelu(torch.einsum("bqci,bih->bqch", inputs, first) + bias[:, None, None])
        return torch.einsum("bqch,bhv->bqcv", hidden, last) + output[:, None, None] + states


ARCHITECTURES = (
    Architecture("mlp", ((FEATURES, HIDDEN), (HIDDEN,), (HIDDEN, FEATURES), (FEATURES,))),
    Architecture("graph", ((CELLS, CELLS), (2 * VALUES + CELLS, HIDDEN), (HIDDEN,),
                           (HIDDEN, VALUES), (VALUES,))),
)


def rollout(transition, parameters, initial, start=0):
    state = one_hot(initial)
    predictions = []
    for weights in parameters[:, start:].unbind(dim=1):
        logits = transition(weights, state)
        predictions.append(logits)
        state = next_state(logits)
    return torch.stack(predictions, dim=2)


def local_transitions(transition, parameters, states):
    batch, queries, steps, cells = states.shape
    flat_state = states.transpose(1, 2).reshape(batch * steps, queries, cells)
    flat_params = parameters.flatten(0, 1)
    return transition(flat_params, one_hot(flat_state)).unflatten(0, (batch, steps)).transpose(1, 2)


class Specialist(nn.Module):
    """A compiled module. The buffers contain all parameters needed for execution."""

    def __init__(self, architecture, weights):
        super().__init__()
        self.architecture = architecture
        self.register_buffer("weights", weights.detach().clone())

    def forward(self, states, start=0):
        return rollout(self.architecture.transition, self.weights.unsqueeze(0),
                       states.unsqueeze(0), start)[0]


class ProcessAutoencoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ProcessEncoder()
        self.executor = GraphExecutor()
        self.hypernetwork = nn.Sequential(
            nn.Linear(LATENT + len(ARCHITECTURES), 64), nn.GELU(),
            nn.Linear(64, max(arch.count for arch in ARCHITECTURES)),
        )
        self.register_buffer("architecture_ids", torch.eye(len(ARCHITECTURES)))

    def weights(self, code, index):
        architecture = ARCHITECTURES[index]
        descriptor = self.architecture_ids[index].expand(*code.shape[:-1], -1)
        return self.hypernetwork(torch.cat((code, descriptor), dim=-1))[..., :architecture.count]

    def compile(self, code, index):
        return Specialist(ARCHITECTURES[index], self.weights(code, index))
