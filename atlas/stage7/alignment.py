"""Exact hidden permutations and calibration-based coordinate alignment."""

import torch
from torch.nn import functional as F

from ..stage5.algebra import WIDTH
from ..stage6.models import weight_delta, work
from .data import CALIBRATION, samples


def assignment(scores):
    """Return the source column at each destination row using Hungarian matching."""
    # The matrices here are at most 64x64. Use augmenting paths without a new dependency.
    cost = (-scores.detach().double()).tolist()
    n = len(cost)
    u, v, p, way = ([0] * (n + 1) for _ in range(4))
    for row in range(1, n + 1):
        p[0] = row
        col = 0
        minimum = [float("inf")] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[col] = True
            active = p[col]
            delta, following = float("inf"), 0
            for candidate in range(1, n + 1):
                if used[candidate]:
                    continue
                distance = cost[active - 1][candidate - 1] - u[active] - v[candidate]
                if distance < minimum[candidate]:
                    minimum[candidate], way[candidate] = distance, col
                if minimum[candidate] < delta:
                    delta, following = minimum[candidate], candidate
            for index in range(n + 1):
                if used[index]:
                    u[p[index]] += delta
                    v[index] -= delta
                else:
                    minimum[index] -= delta
            col = following
            if p[col] == 0:
                break
        while col:
            previous = way[col]
            p[col] = p[previous]
            col = previous
    result = torch.empty(n, dtype=torch.long)
    for col in range(1, n + 1):
        result[p[col] - 1] = col - 1
    return result


def similarity(destination, source):
    return F.normalize(destination, dim=1) @ F.normalize(source, dim=1).T


def permute(parameters, hidden, heads):
    result = dict(parameters)
    units = (heads[:, None] * (WIDTH // len(heads)) + torch.arange(WIDTH // len(heads))).flatten()
    stacked = (torch.arange(3)[:, None] * WIDTH + units).flatten()
    for name in ("encoder.linear1.weight", "encoder.linear1.bias"):
        result[name] = parameters[name][hidden]
    result["encoder.linear2.weight"] = parameters["encoder.linear2.weight"][:, hidden]
    for name in ("encoder.self_attn.in_proj_weight", "encoder.self_attn.in_proj_bias"):
        result[name] = parameters[name][stacked]
    name = "encoder.self_attn.out_proj.weight"
    result[name] = parameters[name][:, units]
    return result


def weight_signatures(model):
    layer = model.encoder
    attention = layer.self_attn
    heads = attention.num_heads
    feed = torch.cat((layer.linear1.weight, layer.linear1.bias[:, None], layer.linear2.weight.T), dim=1)
    qkv = attention.in_proj_weight.reshape(3, heads, -1).transpose(0, 1).flatten(1)
    bias = attention.in_proj_bias.reshape(3, heads, -1).transpose(0, 1).flatten(1)
    output = attention.out_proj.weight.T.reshape(heads, -1)
    return feed, torch.cat((qkv, bias, output), dim=1)


@torch.no_grad()
def activations(model, inputs):
    layer = model.encoder
    attention = layer.self_attn
    symbols = model.symbol(inputs[:, :3])
    instructions = model.mode(inputs[:, 3:]).reshape(len(inputs), 1, WIDTH)
    tokens = torch.cat((symbols, instructions), dim=1) + model.role
    heads = attention.num_heads
    width = WIDTH // heads
    q, k, v = (part.reshape(len(inputs), 4, heads, width).transpose(1, 2)
               for part in F.linear(tokens, attention.in_proj_weight, attention.in_proj_bias).chunk(3, dim=-1))
    attended = ((q @ k.transpose(-2, -1)) / width**0.5).softmax(-1) @ v
    contributions = torch.einsum("bhnd,ohd->bhno", attended, attention.out_proj.weight.reshape(WIDTH, heads, width))
    hidden = layer.norm1(tokens + contributions.sum(1) + attention.out_proj.bias)
    feed = layer.activation(layer.linear1(hidden))
    prefix = layer.norm2(hidden + layer.linear2(feed))
    return feed.flatten(0, 1).T, contributions.transpose(0, 1).flatten(1), prefix.flatten(0, 1)


@torch.no_grad()
def weight_alignment(case):
    source, destination = weight_signatures(case.origin), weight_signatures(case.host)
    permutations = [assignment(similarity(b, a)) for a, b in zip(source, destination)]
    delta = permute(weight_delta(case.donor, case.origin), *permutations)
    work_estimate = sum(2 * a.shape[0] * b.numel() + a.shape[0]**3 for a, b in zip(source, destination))
    return delta, work_estimate


@torch.no_grad()
def activation_alignment(case, retained):
    inputs = torch.cat([samples(case, mode, count=CALIBRATION // 2, stream=11).inputs
                        for mode in (case.mode, *retained)])
    source, destination = activations(case.origin, inputs), activations(case.host, inputs)
    permutations = [assignment(similarity(b, a)) for a, b in zip(source[:2], destination[:2])]
    delta = permute(weight_delta(case.donor, case.origin), *permutations)
    # Translate the target readout's delta through a continuous map in residual space.
    # Interior LayerNorm parameters remain in their native coordinates.
    recipient = case.host.represent(inputs)
    upstream = source[2].reshape(len(inputs), 4, WIDTH)[:, 2]
    left, right = recipient - recipient.mean(0), upstream - upstream.mean(0)
    u, _, vh = torch.linalg.svd(left.T @ right, full_matrices=False)
    mapping = u @ vh
    projection = delta[f"readouts.{case.mode}.weight"]
    new_weight = projection @ mapping.T
    delta[f"readouts.{case.mode}.weight"] = new_weight
    delta[f"readouts.{case.mode}.bias"] += projection @ upstream.mean(0) - new_weight @ recipient.mean(0)
    cost = len(inputs) * (2 * work(True) + work(False)) + 8 * WIDTH**3
    cost += sum(2 * a.shape[0] * b.numel() + a.shape[0]**3 for a, b in zip(source[:2], destination[:2]))
    return delta, cost, len(inputs)
