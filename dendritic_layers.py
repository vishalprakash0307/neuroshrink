import torch
import torch.nn as nn
import torch.nn.functional as F

class DendriticConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, sparsity=0.5):
        super().__init__()

        self.groups = max(1, int(in_channels * sparsity))

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            groups=self.groups,
            bias=False
        )

        self.mask = nn.Parameter(torch.ones_like(self.conv.weight))

    def forward(self, x):
        weight = self.conv.weight * self.mask
        return F.conv2d(
            x,
            weight,
            None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            groups=self.groups
        )
