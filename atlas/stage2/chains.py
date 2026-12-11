"""Procedural lookup and substitution chains with exact intermediate answers."""

from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..binding import VOCABULARY, BindingTransformer


LOOKUP, SUBSTITUTE = 0, 1
TRAIN_PATTERNS = ((LOOKUP, LOOKUP), (LOOKUP, SUBSTITUTE), (SUBSTITUTE, SUBSTITUTE))
HELD_OUT_PATTERN = ((SUBSTITUTE, LOOKUP),)


@dataclass(frozen=True)
class ChainBatch:
    start: Tensor
    tables: Tensor
    operations: Tensor
    answers: Tensor


def chain_batch(rng, count, pairs, patterns):
    operations = np.asarray(patterns)[rng.integers(len(patterns), size=count)]
    start = rng.integers(VOCABULARY, size=count)
    query = start
    rows = np.arange(count)
    tables, answers = [], []
    for operation in operations.T:
        ranking = rng.random((count, VOCABULARY))
        ranking[rows, query] = -1
        keys = ranking.argsort(axis=1)[:, :pairs]
        values = rng.random((count, VOCABULARY)).argsort(axis=1)[:, :pairs]
        query = values[:, 0]
        permutation = rng.random((count, pairs)).argsort(axis=1)
        table = np.stack((keys[rows[:, None], permutation], values[rows[:, None], permutation]), axis=-1)
        # Lookup records are (key, value). Substitution records are (replacement, variable).
        tables.append(np.where(operation[:, None, None] == SUBSTITUTE, table[..., ::-1], table))
        answers.append(query)
    return ChainBatch(torch.from_numpy(start), torch.from_numpy(np.stack(tables, axis=1)),
                      torch.from_numpy(operations), torch.from_numpy(np.stack(answers, axis=1)))


def query_features(distribution):
    return torch.cat((distribution, torch.zeros_like(distribution), torch.ones_like(distribution[:, :1])), dim=-1)


class ChainHost(nn.Module):
    def __init__(self, width, expert=None):
        super().__init__()
        self.host = BindingTransformer(width)
        self.orientation = nn.Embedding(2, 1)
        nn.init.zeros_(self.orientation.weight)
        self.expert = expert
        if expert is not None:
            self.expert_query = nn.Linear(VOCABULARY, VOCABULARY)
            self.expert_output = nn.Linear(VOCABULARY, VOCABULARY)
            for adapter in (self.expert_query, self.expert_output):
                nn.init.eye_(adapter.weight)
                nn.init.zeros_(adapter.bias)

    def forward(self, start, tables, operations):
        batch, hops, pairs, _ = tables.shape
        query = F.one_hot(start, VOCABULARY).float()
        # Every condition receives the same raw records, both possible orientations,
        # and the operation id. The gate learns which orientation to use.
        tokens = F.one_hot(tables, VOCABULARY).float()
        both = torch.stack((tokens, tokens.flip(-2)), dim=2).flatten(-2)
        both = torch.cat((both, torch.zeros_like(both[..., :1])), dim=-1)
        for hop in range(hops):
            records = both[:, hop].reshape(batch * 2, pairs, -1)
            duplicated = query.repeat_interleave(2, dim=0)
            host_tokens = torch.cat((records, query_features(duplicated).unsqueeze(1)), dim=1)
            logits = self.host.output(self.host.represent(host_tokens))
            if self.expert is not None:
                expert_query = query_features(self.expert_query(duplicated)).unsqueeze(1)
                expert_tokens = torch.cat((records, expert_query), dim=1)
                expert_logits = self.expert.output(self.expert.represent(expert_tokens))
                logits = logits + self.expert_output(expert_logits)
            proposals = logits.reshape(batch, 2, VOCABULARY).softmax(dim=-1)
            reverse_weight = (8 * self.orientation(operations[:, hop])).sigmoid()
            query = torch.lerp(proposals[:, 0], proposals[:, 1], reverse_weight)
        return query
