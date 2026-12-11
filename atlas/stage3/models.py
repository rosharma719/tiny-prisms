"""Dense and modular transition models with the same demonstration-based router."""

import torch
from torch import nn
from torch.nn import functional as F

from .tasks import ENTITIES, FEATURES, FIELDS, MAX_DEPTH, OPERATIONS


EXPERT_VIEWS = (
    (("binding",), ("position",)),
    (("left_tag",), ("right_tag",)),
    (("scores", "choices"), ("position",)),
    (("requirements",), ("assignment",)),
    (("position", "symmetry"), ("position",)),
)


def columns(fields):
    return [index for field in fields for index in range(FIELDS[field].start, FIELDS[field].stop)]


class Expert(nn.Module):
    def __init__(self, operation, width):
        super().__init__()
        query, candidate = (columns(fields) for fields in EXPERT_VIEWS[operation])
        self.register_buffer("query_fields", torch.tensor(query), persistent=False)
        self.register_buffer("candidate_fields", torch.tensor(candidate), persistent=False)
        self.query = nn.Linear(len(query), width)
        self.candidate = nn.Linear(len(candidate), width)
        self.relation = nn.Linear(width, width)
        self.score = nn.Linear(width, 1)

    def forward(self, cards):
        q = self.query(cards.index_select(-1, self.query_fields)).unsqueeze(-2)
        c = self.candidate(cards.index_select(-1, self.candidate_fields)).unsqueeze(-3)
        return self.score(F.relu(self.relation(F.relu(q + c)))).squeeze(-1)


class Library(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.experts = nn.ModuleList(Expert(operation, width) for operation in range(len(OPERATIONS)))

    def forward(self, cards):
        return torch.stack([expert(cards) for expert in self.experts], dim=-3)


class DenseTransformer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.input = nn.Linear(FEATURES, width)
        self.encoder = nn.TransformerEncoderLayer(width, 2, dim_feedforward=2 * width, batch_first=True, dropout=0)
        self.query = nn.Linear(width, width * len(OPERATIONS))
        self.candidate = nn.Linear(width, width)

    def forward(self, cards):
        leading = cards.shape[:-2]
        encoded = self.encoder(self.input(cards.flatten(0, -3)))
        query = self.query(encoded).unflatten(-1, (len(OPERATIONS), -1)).transpose(1, 2)
        candidate = self.candidate(encoded).transpose(-1, -2).unsqueeze(1)
        logits = (query @ candidate) * (query.shape[-1] ** -0.5)
        return logits.reshape(*leading, len(OPERATIONS), ENTITIES, ENTITIES)


class FieldMatchedTransformer(nn.Module):
    """One shared set of weights, with the specialist library's feature views."""

    def __init__(self, width):
        super().__init__()
        fields = [[columns(view) for view in expert] for expert in EXPERT_VIEWS]
        query_width = max(len(query) for query, _ in fields)
        candidate_width = max(len(candidate) for _, candidate in fields)
        padding = FEATURES
        self.register_buffer("query_fields", torch.tensor([query + [padding] * (query_width - len(query))
                                                            for query, _ in fields]), persistent=False)
        self.register_buffer("candidate_fields", torch.tensor([candidate + [padding] * (candidate_width - len(candidate))
                                                                for _, candidate in fields]), persistent=False)
        self.query = nn.Linear(query_width, width)
        self.candidate = nn.Linear(candidate_width, width)
        self.operation = nn.Embedding(len(OPERATIONS), width)
        self.encoder = nn.TransformerEncoderLayer(width, 2, dim_feedforward=2 * width, batch_first=True, dropout=0)
        self.relation = nn.Linear(width, width)
        self.score = nn.Linear(width, 1)

    def forward(self, cards):
        padded = F.pad(cards, (0, 1))
        query = self.query(padded[..., self.query_fields].transpose(-3, -2))
        candidate = self.candidate(padded[..., self.candidate_fields].transpose(-3, -2))
        tokens = query + candidate + self.operation.weight[:, None, :]
        context = self.encoder(tokens.reshape(-1, ENTITIES, tokens.shape[-1])).reshape_as(tokens)
        q = (query + context).unsqueeze(-2)
        c = (candidate + context).unsqueeze(-3)
        return self.score(F.relu(self.relation(F.relu(q + c)))).squeeze(-1)


class DemonstrationRouter(nn.Module):
    """Score candidate compositions by their likelihood on the demonstrations."""

    def __init__(self):
        super().__init__()
        self.slot_logits = nn.Parameter(torch.zeros(len(OPERATIONS)))
        self.length_logits = nn.Parameter(torch.zeros(MAX_DEPTH))
        self.log_temperature = nn.Parameter(torch.zeros(()))

    def forward(self, transitions, starts, demonstrated, depth, return_routes=False):
        initial = F.one_hot(starts, ENTITIES).float().unsqueeze(2)
        prior = self.slot_logits.log_softmax(0)
        depth_prior = self.length_logits[:depth].log_softmax(0)
        hypotheses = initial
        program_prior = torch.zeros(1)
        evidence, predictions = [], []
        for hop in range(depth):
            hypotheses = torch.einsum("bepm,beomn->bepon", hypotheses, transitions).flatten(2, 3)
            program_prior = (program_prior[:, None] + prior).flatten()
            index = demonstrated[:, :, None, None].expand(-1, -1, hypotheses.shape[2], 1)
            demo_output = hypotheses[:, :-1].gather(-1, index).squeeze(-1)
            likelihood = demo_output.clamp_min(1e-8).log().sum(dim=1)
            evidence.append(self.log_temperature.exp().clamp(0.1, 10) * likelihood + program_prior + depth_prior[hop])
            predictions.append(hypotheses[:, -1])
        posterior = torch.cat(evidence, dim=-1).softmax(-1)
        output = (posterior.unsqueeze(-1) * torch.cat(predictions, dim=1)).sum(dim=1)
        return (output, posterior) if return_routes else output


def bank_work(kind, width):
    """Estimated forward multiply-add FLOPs for the complete card transition bank."""
    cards, slots = ENTITIES, len(OPERATIONS)
    if kind == "dense":
        return 2 * (cards * (FEATURES * width + (9 + slots) * width**2)
                    + cards**2 * width * (2 + slots))
    if kind == "field_matched":
        features = sum(max(len(columns(view[position])) for view in EXPERT_VIEWS) for position in (0, 1))
        return 2 * slots * (cards * (features * width + 8 * width**2) + cards**2 * (width**2 + 3 * width))
    features = sum(len(columns(view)) for views in EXPERT_VIEWS for view in views)
    return 2 * (cards * width * features + slots * cards**2 * (width**2 + width))


def routing_work(depth):
    return 2 * ENTITIES**2 * sum(len(OPERATIONS)**hop for hop in range(1, depth + 1))
