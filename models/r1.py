import torch
from torch import nn


def network(kind, seed):
    if kind not in ("R1", "Unit"):
        raise ValueError(kind)
    torch.manual_seed(seed)
    layers = []
    for i, d in enumerate([1, 1, 2 if kind == "R1" else 1, 1]):
        layers.extend(
            [
                nn.Conv2d(32 if i else 4, 32, 3, padding=d, dilation=d, bias=False),
                nn.GroupNorm(8, 32),
                nn.ReLU(inplace=True),
            ]
        )
    head = nn.Sequential(*layers, nn.Conv2d(32, 2, 1))
    assert sum(x.numel() for x in head.parameters()) == 29122
    return head
