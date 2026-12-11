"""A one-block donor nested in the native parameterization of a two-block host."""

from copy import deepcopy

import torch
from torch import nn

from ..stage5.algebra import INVERSE, RESIDUAL, VOCABULARY, WIDTH
from ..stage5.models import AlgebraHost, matrix_flops


LOGIC, QUADRATIC = 3, 4
GROUPS = ("input", "attention", "encoder", "solver", "native_heads", "other_heads")


class CompatibleHost(AlgebraHost):
    def __init__(self, expanded=False):
        super().__init__()
        self.mode = nn.Embedding(5, WIDTH)
        self.readouts.extend(nn.Linear(WIDTH, VOCABULARY) for _ in (LOGIC, QUADRATIC))
        self.extension = None
        if expanded:
            self.extension = nn.TransformerEncoderLayer(WIDTH, nhead=2, dim_feedforward=2 * WIDTH,
                                                        dropout=0, batch_first=True)
            self.extension_output = nn.Linear(WIDTH, WIDTH, bias=False)
            nn.init.zeros_(self.extension_output.weight)

    def represent(self, inputs):
        symbols = self.symbol(inputs[:, :3])
        mode = self.mode(inputs[:, 3:]).reshape(len(inputs), 1, WIDTH)
        tokens = self.encoder(torch.cat((symbols, mode), dim=1) + self.role)
        if self.extension is not None:
            tokens = tokens + self.extension_output(self.extension(tokens) - tokens)
        return tokens[:, 2]


@torch.no_grad()
def scaffold(pretrained, seed):
    torch.manual_seed(81000 + seed)
    result = CompatibleHost()
    for name, value in pretrained.state_dict().items():
        if name == "mode.weight":
            result.mode.weight[:3].copy_(value)
        else:
            result.state_dict()[name].copy_(value)
    # Residual evaluation already executes the translation part of inverse steps.
    result.mode.weight[INVERSE].copy_(result.mode.weight[RESIDUAL])
    result.readouts[INVERSE].load_state_dict(result.readouts[RESIDUAL].state_dict())
    return result.eval()


def expand(prefix, seed):
    torch.manual_seed(81100 + seed)
    recipient = CompatibleHost(expanded=True)
    missing, unexpected = recipient.load_state_dict(prefix.state_dict(), strict=False)
    if unexpected or not all(name.startswith("extension") for name in missing):
        raise ValueError("The donor is not an exact prefix of the host")
    return recipient.eval()


def block(name):
    if name.startswith("encoder.self_attn."):
        return "attention"
    if name.startswith("encoder."):
        return "encoder"
    if name.startswith(f"readouts.{INVERSE}."):
        return "solver"
    if name.startswith(("readouts.0.", "readouts.1.")):
        return "native_heads"
    if name.startswith("readouts."):
        return "other_heads"
    return "input"


def weight_delta(donor, origin):
    original = dict(origin.named_parameters())
    return {name: value.detach() - original[name].detach() for name, value in donor.named_parameters()}


def scaled_parameters(host, delta, gains=None):
    scales = dict(zip(GROUPS, gains)) if gains is not None else None
    return {name: parameter.detach() + (delta[name] if scales is None else scales[block(name)] * delta[name])
            if name in delta else parameter.detach() for name, parameter in host.named_parameters()}


@torch.no_grad()
def integrate(host, delta, gains=None):
    combined = deepcopy(host)
    combined.load_state_dict(scaled_parameters(host, delta, gains))
    return combined.eval()


@torch.no_grad()
def recode(network, prime, seed):
    """An equally capable donor in an incompatible symbol system."""
    rng = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(prime, generator=rng)
    while torch.equal(permutation, torch.arange(prime)):
        permutation = torch.randperm(prime, generator=rng)
    symbols = torch.cat((permutation, torch.arange(prime, VOCABULARY)))
    result = deepcopy(network)
    result.symbol.weight[symbols] = network.symbol.weight
    for old, new in zip(network.readouts, result.readouts):
        new.weight[symbols] = old.weight
        new.bias[symbols] = old.bias
    return result.eval()


def work(expanded):
    first = matrix_flops("host")
    extension = 2 * (9 * 4 * WIDTH**2 + 2 * 4**2 * WIDTH)
    return first + extension if expanded else first
