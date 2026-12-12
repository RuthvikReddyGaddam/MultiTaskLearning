# models/encoders/resnet_sde_image_encoder.py
"""
ResNet-style 1/16 Downsampling SDENet Image Encoder for `multitask_v2`.

Preserves the SDENet input structural-difference block (`SDEBlock(..., input=True)`)
at full resolution, then applies 4 ResNet-style residual 2x downsampling stages:
  - skip_l3:    1/2  resolution (128x128 for 256x256 input)
  - skip_l2:    1/4  resolution ( 64x64  for 256x256 input)
  - skip_l1:    1/8  resolution ( 32x32  for 256x256 input)
  - bottleneck: 1/16 resolution ( 16x16  for 256x256 input)

Uses GroupNorm (zero BatchNorm) so mixed-task uniform batches train cleanly in FP32.
"""

from typing import Dict, Tuple
import torch
import torch.nn as nn

from models.encoders.image_encoder import ConvBlock
from models.encoders.sde_block.SDEBlock import SDEBlock


class ResNetSDEStage(nn.Module):
    """2x spatial downsampling followed by a residual 3x3 ConvBlock pair."""

    def __init__(self, in_channels: int, out_channels: int, downsample_mode: str = "pool"):
        super().__init__()
        if downsample_mode == "stride":
            self.downsample = ConvBlock(in_channels, out_channels, kernel_size=3, stride=2, padding=1)
            proj_in = out_channels
        else:
            self.downsample = nn.MaxPool2d(kernel_size=2, stride=2)
            proj_in = in_channels

        self.conv1 = ConvBlock(proj_in, out_channels, kernel_size=3, stride=1, padding=1)
        self.conv2 = ConvBlock(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.skip_proj = (
            nn.Identity()
            if proj_in == out_channels
            else nn.Conv2d(proj_in, out_channels, kernel_size=1, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.downsample(x)
        out = self.conv2(self.conv1(base))
        return out + self.skip_proj(base)


class ResSDENetImageEncoder(nn.Module):
    """
    SDENet Image Encoder with ResNet-style 4-stage downsampling to 1/16 resolution.
    """

    FEATURE_NAMES = ("skip_l3", "skip_l2", "skip_l1", "bottleneck")

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: Tuple[int, ...] = (64, 128, 128, 256),
        r: int = 3,
        bottleneck_kernel: int = 3,
        sde_block: str = "Full",
        sd_conv_type: str = "gray",
        **kwargs,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = tuple(out_channels)
        self.r = int(r)
        self.bottleneck_kernel = int(kwargs.get("bottleneck_kernel", bottleneck_kernel))
        self.sde_block_type = str(kwargs.get("image_sde_block", kwargs.get("sde_block", sde_block)))
        self.sd_conv_type = str(
            kwargs.get("image_sd_conv_type", kwargs.get("sd_conv_type", kwargs.get("conv_type", sd_conv_type)))
        )

        self.sde_block = SDEBlock(
            in_channels=self.in_channels,
            dec_in_channels=self.in_channels,
            r=self.r,
            sde_block=self.sde_block_type,
            conv_type=self.sd_conv_type,
            input=True,
        )
        sde_out_channels = self.sde_block.calculate_C_sd()

        # ResNet-style 1/2 -> 1/4 -> 1/8 -> 1/16 hierarchy
        self.stages = nn.ModuleDict({
            "skip_l3": ResNetSDEStage(sde_out_channels, self.out_channels[0], downsample_mode="stride"),
            "skip_l2": ResNetSDEStage(self.out_channels[0], self.out_channels[1], downsample_mode="pool"),
            "skip_l1": ResNetSDEStage(self.out_channels[1], self.out_channels[2], downsample_mode="pool"),
            "bottleneck": nn.Sequential(
                nn.MaxPool2d(kernel_size=2, stride=2),
                ConvBlock(
                    in_channels=self.out_channels[2],
                    out_channels=self.out_channels[3],
                    kernel_size=self.bottleneck_kernel,
                    stride=1,
                    padding=self.bottleneck_kernel // 2,
                ),
            ),
        })

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.sde_block(x, x)
        features: Dict[str, torch.Tensor] = {}
        for name in self.FEATURE_NAMES:
            x = self.stages[name](x)
            features[name] = x
        return features


__all__ = ["ResNetSDEStage", "ResSDENetImageEncoder"]
