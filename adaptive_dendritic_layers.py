import torch
import torch.nn as nn
import torch.nn.functional as F

class AdaptiveDendriticConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, base_sparsity=0.5):
        super().__init__()

        self.groups = max(1, int(in_channels * base_sparsity))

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
        activation_strength = x.abs().mean()
        adaptive_factor = torch.clamp(activation_strength, 0.3, 1.0)
        weight = self.conv.weight * self.mask * adaptive_factor

        return F.conv2d(
            x,
            weight,
            None,
            stride=self.conv.stride,
            padding=self.conv.padding,
            groups=self.groups
        )
