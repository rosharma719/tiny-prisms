"""Associative recall with exact targets and variable sequence lengths."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


VOCABULARY = 16
TOKEN_WIDTH = 2 * VOCABULARY + 1


def binding_batch(rng: np.random.Generator, batch_size: int, tokens: int):
    """Return key/value tokens followed by a query token and its associated value."""
    pairs = tokens - 1
    keys = rng.random((batch_size, VOCABULARY)).argsort(axis=1)[:, :pairs]
    values = rng.random((batch_size, VOCABULARY)).argsort(axis=1)[:, :pairs]
    positions = rng.integers(pairs, size=batch_size)
    rows = np.arange(batch_size)
    sequence = np.empty((batch_size, tokens, 2), dtype=np.int64)
    sequence[:, :-1, 0] = keys
    sequence[:, :-1, 1] = values
    sequence[:, -1, 0] = keys[rows, positions]
    sequence[:, -1, 1] = VOCABULARY
    return torch.from_numpy(sequence), torch.from_numpy(values[rows, positions])


def binding_signatures(inputs: torch.Tensor) -> np.ndarray:
    """Encode each set of bindings and query as an exact, order-independent key."""
    sequence = inputs.numpy()
    pairs = sequence[:, :-1]
    packed = np.sort(pairs[..., 0] * VOCABULARY + pairs[..., 1], axis=1)
    packed = np.concatenate((packed, sequence[:, -1:, 0]), axis=1).astype(np.uint8)
    return packed.view(np.dtype(f"V{inputs.shape[1]}")).ravel()


def training_batch(rng, batch_size, tokens, held_out):
    inputs, targets = [], []
    remaining = batch_size
    for _ in range(100):
        candidates, labels = binding_batch(rng, remaining, tokens)
        keep = ~np.isin(binding_signatures(candidates), held_out)
        if keep.any():
            inputs.append(candidates[keep])
            targets.append(labels[keep])
            remaining -= int(keep.sum())
        if remaining == 0:
            return torch.cat(inputs), torch.cat(targets)
    raise RuntimeError("Could not sample enough binding examples outside the evaluation set")


def features(sequence):
    keys = F.one_hot(sequence[..., 0], num_classes=VOCABULARY)
    values = F.one_hot(sequence[..., 1], num_classes=VOCABULARY + 1)
    return torch.cat((keys, values), dim=-1).float()


class SetMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pair = nn.Sequential(nn.Linear(TOKEN_WIDTH + VOCABULARY, width), nn.ReLU(),
                                  nn.Linear(width, width), nn.ReLU())
        self.output = nn.Linear(width, VOCABULARY)

    def represent(self, tokens):
        pairs = tokens[:, :-1]
        query = tokens[:, -1:, :VOCABULARY].expand(-1, pairs.shape[1], -1)
        encoded = self.pair(torch.cat((pairs, query), dim=-1))
        return encoded.amax(dim=1)

    def forward(self, sequence):
        return self.output(self.represent(features(sequence)))


class BindingGRU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.recurrent = nn.GRU(TOKEN_WIDTH, width, batch_first=True)
        self.output = nn.Linear(width, VOCABULARY)

    def forward(self, sequence):
        encoded, _ = self.recurrent(features(sequence))
        return self.output(encoded[:, -1])


class BindingTransformer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input = nn.Linear(TOKEN_WIDTH, width)
        self.attention = nn.TransformerEncoderLayer(width, nhead=2, dim_feedforward=2 * width,
                                                    dropout=0, batch_first=True)
        self.output = nn.Linear(width, VOCABULARY)

    def represent(self, tokens):
        return self.attention(self.input(tokens))[:, -1]

    def forward(self, sequence):
        return self.output(self.represent(features(sequence)))


MODELS = {"set_mlp": SetMLP, "gru": BindingGRU, "transformer": BindingTransformer}
