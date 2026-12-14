"""Map the array teacher's packed parameters to standard PyTorch linear layers."""

from math import prod

import torch
from torch import nn

from .models import ARCHITECTURES, FEATURES, HIDDEN, rollout
from .tasks import STEPS

MLP = ARCHITECTURES[0]


def pack_mlp(state):
    """Pack tensors in the order expected by the batched MLP transition."""
    packed = []
    for index in range(STEPS):
        prefix = f"steps.{index}"
        packed.append(torch.cat((
            state[f"{prefix}.input.weight"].T.flatten(),
            state[f"{prefix}.input.bias"].flatten(),
            state[f"{prefix}.output.weight"].T.flatten(),
            state[f"{prefix}.output.bias"].flatten(),
        )))
    return torch.stack(packed)


class ArrayMLP(nn.Module):
    """The ordinary tensor layout of the MLP used by the array experiments."""

    def __init__(self):
        super().__init__()
        self.steps = nn.ModuleList(
            nn.ModuleDict({"input": nn.Linear(FEATURES, HIDDEN), "output": nn.Linear(HIDDEN, FEATURES)})
            for _ in range(STEPS)
        )

    @torch.no_grad()
    def set_packed(self, weights):
        for block, packed in zip(self.steps, weights, strict=True):
            first, bias, last, output = [
                value.view(shape)
                for value, shape in zip(packed.split([prod(shape) for shape in MLP.shapes]),
                                        MLP.shapes, strict=True)
            ]
            block["input"].weight.copy_(first.T)
            block["input"].bias.copy_(bias)
            block["output"].weight.copy_(last.T)
            block["output"].bias.copy_(output)

    def forward(self, states, start=0):
        weights = pack_mlp(dict(self.named_parameters())).unsqueeze(0)
        return rollout(MLP.transition, weights, states.unsqueeze(0), start)[0]
