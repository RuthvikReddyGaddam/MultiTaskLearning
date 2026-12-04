from typing import Optional, List
import torch
import torch.nn as nn

from models.encoders.sde_block.SDEBlock import SDEBlock
from models.encoders.image_encoder import ConvBlock
from models.MSDAFusionDecoder.FusionBlock import MSDAFusion


class UpBlock(nn.Module):
    def __init__(
        self,
        skip_channels: int,
        decoder_channels: int,
        out_channels: int,
        r: int,
        k_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()

        self.sde_block = SDEBlock(
            in_channels=skip_channels,
            dec_in_channels=decoder_channels,
            r=r,
            k_size=k_size,
            padding=padding,
            stride=stride,
            input=False,
        )

        self.sde_block_out_channels = (
            self.sde_block.calculate_C_sd()
        )

        self.conv_block = nn.Sequential(
            ConvBlock(
                in_channels=self.sde_block_out_channels,
                out_channels=out_channels,
                kernel_size=k_size,
                stride=stride,
                padding=padding,
            ),
            ConvBlock(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=k_size,
                stride=stride,
                padding=padding,
            ),
        )

    def forward(
        self,
        image: torch.Tensor,
        x: torch.Tensor,
        indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        # Fuse previous decoder feature with image skip
        x = self.sde_block(
            image,
            x,
            indices=indices,
        )

        # Refine fused image/decoder representation
        x = self.conv_block(x)

        # Shape:
        # [B, out_channels, H, W]

        return x


class DecoderBlock(nn.Module):
    def __init__(
        self,
        skip_channels: int,
        decoder_channels: int,
        out_channels: int,
        r: int,

        # MSDA
        embed_dim: int = 128,
        num_levels: int = 3,
        num_heads: int = 4,
        num_points: int = 4,

        # Conv
        k_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()

        # =====================================================
        # 1. Image decoder fusion
        # =====================================================

        self.upblock = UpBlock(
            skip_channels=skip_channels,
            decoder_channels=decoder_channels,
            out_channels=out_channels,
            r=r,
            k_size=k_size,
            stride=stride,
            padding=padding,
        )

        # =====================================================
        # 2. Edge + Geometry deformable fusion
        # =====================================================
        #
        # IMPORTANT:
        #
        # UpBlock returns:
        #
        # [B, out_channels, H, W]
        #
        # therefore image_channels MUST be out_channels,
        # not skip_channels.
        #
        # Edge and geometry features are assumed to have
        # already been projected to embed_dim outside
        # this decoder block.
        # =====================================================

        self.fusion_block = MSDAFusion(
            image_channels=out_channels,
            embed_dim=embed_dim,
            num_levels=num_levels,
            num_heads=num_heads,
            num_points=num_points,
        )

    def forward(
        self,
        x: torch.Tensor,
        image: torch.Tensor,
        edge_features: list[torch.Tensor],
        geometry_features: list[torch.Tensor],
        indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        # =====================================================
        # Step 1:
        # Upsample previous decoder feature and fuse with
        # current image encoder skip feature
        # =====================================================

        x = self.upblock(
            image=image,
            x=x,
            indices=indices,
        )

        # x:
        # [B, out_channels, H, W]

        # =====================================================
        # Step 2:
        # Use this image-fused feature as the MSDA query.
        #
        # edge_features and geometry_features should already
        # contain embed_dim channels.
        # =====================================================

        x = self.fusion_block(
            image=x,
            edge_features=edge_features,
            geometry_features=geometry_features,
        )

        # x:
        # [B, out_channels, H, W]

        return x