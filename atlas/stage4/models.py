"""Relational attention, small adaptation heads, and learned weight-space updates."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call

from ..stage3.models import Expert
from ..stage3.tasks import FEATURES as CARD_FEATURES, FIELDS as CARD_FIELDS, MATCH
from .tasks import FEATURES


WIDTH = 24
LAYERS = 2
HEAD_WIDTH = 16
ADAPTATION_STEPS = 8
LEARNING_RATE = 0.6


class RelationAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.query = nn.Linear(width, width)
        self.left_key = nn.Linear(width, width)
        self.right_key = nn.Linear(width, width)
        self.left_value = nn.Linear(width, width)
        self.right_value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.feed = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.final_norm = nn.LayerNorm(width)

    def forward(self, pairs):
        query = self.query(pairs).unsqueeze(-2)
        left_key = self.left_key(pairs).unsqueeze(2)
        right_key = self.right_key(pairs).transpose(1, 2).unsqueeze(1)
        scores = ((left_key + right_key) * query).sum(-1) * (pairs.shape[-1] ** -0.5)
        left_value = self.left_value(pairs).unsqueeze(2)
        right_value = self.right_value(pairs).transpose(1, 2).unsqueeze(1)
        values = (scores.softmax(-1).unsqueeze(-1) * (left_value * right_value)).sum(-2)
        updated = self.norm(pairs + self.output(values))
        return self.final_norm(updated + self.feed(updated))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(FEATURES, WIDTH)
        self.layers = nn.Sequential(*(RelationAttention(WIDTH) for _ in range(LAYERS)))

    def forward(self, data):
        return self.layers(self.input(data))


class ConceptHead(nn.Sequential):
    def __init__(self, width=WIDTH):
        super().__init__(nn.Linear(width, HEAD_WIDTH), nn.GELU(), nn.Linear(HEAD_WIDTH, 1))

    def forward(self, features):
        return super().forward(features).squeeze(-1)


class CorrespondenceLift(nn.Module):
    """Expose the Stage 3 correspondence expert on the unchanged tag representation."""

    def __init__(self, library_width):
        super().__init__()
        self.expert = Expert(MATCH, library_width).requires_grad_(False)

    def forward(self, inputs):
        batch, n, _, _ = inputs.shape
        cards = torch.zeros((batch, n, CARD_FEATURES), dtype=inputs.dtype, device=inputs.device)
        cards[..., CARD_FIELDS["left_tag"]] = inputs[:, :, 0, 5:10]
        cards[..., CARD_FIELDS["right_tag"]] = inputs[:, 0, :, 10:15]
        return self.expert(cards).tanh().unsqueeze(-1)


def balanced_loss(logits, labels):
    """Give positive and negative off-diagonal pairs equal weight per batch."""
    keep = ~torch.eye(labels.shape[1], dtype=torch.bool, device=labels.device)
    loss = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
    positive = labels & keep
    negative = ~labels & keep
    return 0.5 * ((loss * positive).sum() / positive.sum().clamp_min(1)
                  + (loss * negative).sum() / negative.sum().clamp_min(1))


def encode_features(encoder, data, lift=None):
    encoded = encoder(data)
    return encoded if lift is None else torch.cat((encoded, lift(data)), dim=-1)


def weights(head):
    return dict(head.named_parameters())


def logits_with(head, parameters, features):
    return functional_call(head, parameters, features)


def adapt(head, initial, features, labels, steps=ADAPTATION_STEPS, log_rates=None):
    """First-order updates. Learned per-weight multipliers are fitted in the meta phase."""
    parameters = initial
    for _ in range(steps):
        loss = balanced_loss(logits_with(head, parameters, features), labels)
        gradients = torch.autograd.grad(loss, tuple(parameters.values()))
        parameters = {
            name: p - (LEARNING_RATE if log_rates is None else log_rates[name.replace(".", "_")].exp().clamp(0.02, 4)) * g
            for (name, p), g in zip(parameters.items(), gradients)
        }
    return parameters


def metarates(head):
    value = torch.tensor(LEARNING_RATE).log().item()
    return nn.ParameterDict({name.replace(".", "_"): nn.Parameter(torch.full_like(p, value))
                             for name, p in head.named_parameters()})


def encoder_work(n):
    """Approximate matrix and attention FLOPs for one forward pass."""
    return 2 * n**2 * FEATURES * WIDTH + LAYERS * (20 * n**2 * WIDTH**2 + 4 * n**3 * WIDTH)


def head_work(n, width=WIDTH):
    return 2 * n**2 * HEAD_WIDTH * (width + 1)
