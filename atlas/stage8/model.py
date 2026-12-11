"""Train width prefixes and pack the resulting residual into a dense host."""

from copy import deepcopy
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from ..stage5.algebra import VOCABULARY, WIDTH
from ..stage6.models import CompatibleHost, work


FULL_WIDTH = 2304
RATIOS = (2, 4, 8)


def layout(backbone_parameters, full_width=FULL_WIDTH):
    per_unit = 2 * WIDTH + 1
    total = backbone_parameters + per_unit * full_width
    boundaries = {ratio: round((total / ratio - backbone_parameters) / per_unit) for ratio in RATIOS}
    ends = tuple(sorted(boundaries.values())) + (full_width,)
    if ends[0] <= 0 or len(set(ends)) != len(ends) or ends[-2] >= full_width:
        raise ValueError("The full width must allow three distinct positive training widths")
    chunks = tuple(right - left for left, right in zip((0, *ends[:-1]), ends))
    return boundaries, chunks


def selected_logits(host, hidden, inputs):
    """Use the existing operation readouts on a mixed batch in one call."""
    mode = inputs[:, 3]
    weights = torch.stack([layer.weight for layer in host.readouts]).index_select(0, mode)
    bias = torch.stack([layer.bias for layer in host.readouts]).index_select(0, mode)
    return torch.bmm(weights, hidden.unsqueeze(-1)).squeeze(-1) + bias


class GrowthChunk(nn.Module):
    def __init__(self, width, seed):
        super().__init__()
        random = torch.Generator().manual_seed(seed)
        limit = 1 / sqrt(WIDTH)
        self.up = nn.Parameter(torch.empty(width, WIDTH).uniform_(-limit, limit, generator=random))
        self.bias = nn.Parameter(torch.empty(width).uniform_(-limit, limit, generator=random))
        self.down = nn.Parameter(torch.zeros(WIDTH, width))


class DenseHost(nn.Module):
    """The exported model has a single dense feed-forward growth branch."""

    def __init__(self, backbone=None, width=FULL_WIDTH):
        super().__init__()
        self.backbone = CompatibleHost(expanded=True) if backbone is None else backbone
        self.up = nn.Linear(WIDTH, width)
        self.down = nn.Linear(width, WIDTH, bias=False)

    def represent(self, inputs):
        state = self.backbone.represent(inputs)
        return state + self.down(F.gelu(self.up(state))) / sqrt(self.up.out_features)

    def forward(self, inputs, mode):
        return self.backbone.logits(self.represent(inputs), mode)


class NestedHost(nn.Module):
    """Physically omit inactive chunks from each forward and optimizer step."""

    def __init__(self, backbone, seed, ratio=None):
        super().__init__()
        self.backbone = backbone
        self.seed = seed
        self.widths, self.chunk_sizes = layout(sum(p.numel() for p in backbone.parameters()))
        self.chunks = nn.ModuleList()
        self.grow(FULL_WIDTH if ratio is None else self.widths[ratio])

    def grow(self, width):
        covered = sum(chunk.bias.numel() for chunk in self.chunks)
        if width < covered or width not in (*self.widths.values(), FULL_WIDTH):
            raise ValueError(f"Cannot expand to width {width} from {covered}")
        added = []
        while covered < width:
            index = len(self.chunks)
            chunk = GrowthChunk(self.chunk_sizes[index], 91000 + 100 * self.seed + index)
            self.chunks.append(chunk)
            added.extend(chunk.parameters())
            covered += self.chunk_sizes[index]
        return added

    def active(self, width):
        offset = 0
        chosen = []
        for chunk in self.chunks:
            chosen.append(chunk)
            offset += chunk.bias.numel()
            if offset == width:
                return chosen
        raise ValueError(f"Width {width} is not an available prefix")

    def represent(self, inputs, width):
        state = self.backbone.represent(inputs)
        chosen = self.active(width)
        up = torch.cat([chunk.up for chunk in chosen])
        bias = torch.cat([chunk.bias for chunk in chosen])
        down = torch.cat([chunk.down for chunk in chosen], dim=1)
        return state + F.linear(F.gelu(F.linear(state, up, bias)), down) / sqrt(FULL_WIDTH)

    def forward(self, inputs, mode):
        width = sum(chunk.bias.numel() for chunk in self.chunks)
        return self.backbone.logits(self.represent(inputs, width), mode)

    def active_parameters(self, width):
        return sum(p.numel() for p in self.backbone.parameters()) + width * (2 * WIDTH + 1)

    @torch.no_grad()
    def export(self):
        dense = DenseHost(deepcopy(self.backbone))
        width = sum(chunk.bias.numel() for chunk in self.chunks)
        dense.up.weight.zero_()
        dense.up.bias.zero_()
        dense.down.weight.zero_()
        dense.up.weight[:width].copy_(torch.cat([chunk.up for chunk in self.chunks]))
        dense.up.bias[:width].copy_(torch.cat([chunk.bias for chunk in self.chunks]))
        dense.down.weight[:, :width].copy_(torch.cat([chunk.down for chunk in self.chunks], dim=1))
        return dense.eval()


def forward_flops(width):
    return work(True) + 4 * WIDTH * width


def representation_flops(width):
    return forward_flops(width) - 2 * WIDTH * VOCABULARY
