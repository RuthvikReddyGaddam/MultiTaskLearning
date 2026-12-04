import torch
import torch.nn as nn
import torch.nn.functional as F
from models.encoders.image_encoder import ConvBlock


class GradientConv(nn.Module):
    def __init__(self):
        super().__init__()
        kernels = [
            [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
            [[0, 1, 0], [0, -1, 0], [0, 0, 0]],
            [[0, 0, 1], [0, -1, 0], [0, 0, 0]],
            [[0, 0, 0], [1, -1, 0], [0, 0, 0]],
            [[0, 0, 0], [0, -1, 1], [0, 0, 0]],
            [[0, 0, 0], [0, -1, 0], [1, 0, 0]],
            [[0, 0, 0], [0, -1, 0], [0, 1, 0]],
            [[0, 0, 0], [0, -1, 0], [0, 0, 1]],
        ]
        kernels = torch.tensor(kernels, dtype=torch.float32).unsqueeze(1)
        self.register_buffer("kernels", kernels)

    def forward(self, x):
        B, C, H, W = x.shape
        x_reshaped = x.view(B * C, 1, H, W)
        grad = F.conv2d(x_reshaped, self.kernels, padding=1)
        grad = grad.view(B, C * 8, H, W)
        return grad


class PointGrad1(nn.Module):
    def __init__(self, in_channels=3, out_channels=64):
        super().__init__()

        self.gradConv = GradientConv()

        # Original C channels + 8 gradient channels per input channel
        self.conv_in_channels = 9 * in_channels

        num_groups = max(1, out_channels // 8)
        while out_channels % num_groups != 0:
            num_groups -= 1
        self.convBlock = nn.Sequential(
            nn.Conv2d(
                in_channels=self.conv_in_channels,
                out_channels=out_channels,
                kernel_size=1
            ),
            nn.GroupNorm(num_groups, out_channels),
            nn.LeakyReLU()
        )

        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

    def forward(self, x):
        x_grad = self.gradConv(x)

        # [B, C, H, W] + [B, 8C, H, W]
        # -> [B, 9C, H, W]
        x = torch.cat([x, x_grad], dim=1)

        x_skip = self.convBlock(x)
        x = self.maxpool(x_skip)
        return x_skip, x


class GeometricEncoder(nn.Module):
    FEATURE_NAMES = ("skip_l3", "skip_l2", "skip_l1", "bottleneck")

    def __init__(self, in_channels=3, out_channels=(64, 128, 128, 256)):
        super().__init__()
        blocks = {}
        blocks[self.FEATURE_NAMES[0]] = PointGrad1(
            in_channels=in_channels,
            out_channels=out_channels[0]
        )
        for index, name in enumerate(self.FEATURE_NAMES[1:], start=1):
            blocks[name] = PointGrad1(
                in_channels=out_channels[index - 1],
                out_channels=out_channels[index]
            )
        self.geometric_encoder_blocks = nn.ModuleDict(blocks)

    def forward(self, x):
        geometric_features = {}
        for name, block in self.geometric_encoder_blocks.items():
            x_skip, x = block(x)
            geometric_features[name] = x_skip
        return geometric_features


__all__ = ["GradientConv", "PointGrad1", "GeometricEncoder"]

