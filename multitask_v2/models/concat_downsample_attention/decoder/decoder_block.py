from typing import Optional
import torch
import torch.nn as nn

from models.encoders.sde_block.SDEBlock import SDEBlock
from models.encoders.image_encoder import ConvBlock
from models.concat_downsample_attention.decoder.fusion_block import FusionBlock


class UpBlock(nn.Module):
    """
    Lightweight UpBlock combining SDE skip fusion and a single refinement convolution.
    """
    def __init__(
        self,
        skip_channels: int,
        decoder_channels: int,
        out_channels: int,
        sde_block: str = "Full",
        r: int = 16,
        k_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()

        self.sde_block = SDEBlock(
            in_channels=skip_channels,
            dec_in_channels=decoder_channels,
            sde_block=sde_block,
            r=r,
            k_size=k_size,
            padding=padding,
            stride=stride,
            input=False,
        )

        self.sde_block_out_channels = (
            self.sde_block.calculate_C_sd()
        )

        self.conv_block = ConvBlock(
            in_channels=self.sde_block_out_channels,
            out_channels=out_channels,
            kernel_size=k_size,
            stride=stride,
            padding=padding,
        )

    def forward(
        self,
        image: torch.Tensor,
        x: torch.Tensor,
        indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            image:
                CNN skip feature map.
            x:
                Decoder feature map from the previous/deeper stage.
            indices:
                Optional MaxPool2d unpooling indices matching image skip channels.

        Returns:
            Upsampled and fused decoder feature map.
        """
        x = self.sde_block(image, x, indices=indices)
        x = self.conv_block(x)
        return x


class DecoderBlock(nn.Module):
    """
    Design 1: SDE -> Fusion -> Refine Convolution ('fuse-first, smooth-after').

    Execution Order:
      1. SDEBlock: interpolates deeper decoder feature x to match CNN skip resolution
         and fuses them via SE / full structural difference operator.
      2. FusionBlock: joint multimodal attention across pooled geometric tokens and
         SDE fused feature tokens (Approach B: delta-token residual update).
      3. ConvBlock: single 3x3 convolution mapping sde_block_out_channels to out_channels,
         spatially smoothing attention interpolation artifacts and jointly blending modalities.
    """
    def __init__(
        self,
        skip_channels: int,
        decoder_channels: int,
        out_channels: int,
        geometry_channels: int,
        r: int,
        embed_dim: int,
        num_heads: int,
        pooled_height: int,
        pooled_width: int,
        dropout: float,
        sde_block: str = "Full",
        k_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()

        # Step 1: SDE skip-fusion block
        self.sde_block = SDEBlock(
            in_channels=skip_channels,
            dec_in_channels=decoder_channels,
            sde_block=sde_block,
            r=r,
            k_size=k_size,
            padding=padding,
            stride=stride,
            input=False,
        )
        self.sde_block_out_channels = self.sde_block.calculate_C_sd()

        # Step 2: Cross-modal attention fusion (operates on SDE fused feature)
        self.fusion_block = FusionBlock(
            image_in_channels=self.sde_block_out_channels,
            geometry_in_channels=geometry_channels,
            embed_dim=embed_dim,
            num_heads=num_heads,
            pooled_height=pooled_height,
            pooled_width=pooled_width,
            dropout=dropout,
        )

        # Step 3: Single post-fusion 3x3 refinement convolution
        self.conv_block = ConvBlock(
            in_channels=self.sde_block_out_channels,
            out_channels=out_channels,
            kernel_size=k_size,
            stride=stride,
            padding=padding,
        )

    def forward(
        self,
        x: torch.Tensor,
        image: torch.Tensor,
        geometry: torch.Tensor,
        indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x:
                Decoder feature map from previous stage [B, decoder_channels, H_prev, W_prev]
            image:
                CNN skip feature map [B, skip_channels, H, W]
            geometry:
                Geometric feature map [B, geometry_channels, H, W]
            indices:
                Optional MaxPool2d unpooling indices matching image skip channels.

        Returns:
            Refined decoder feature map [B, out_channels, H, W]
        """
        # Step 1: SDE skip-fusion
        x = self.sde_block(image, x, indices=indices)

        # Step 2: Multimodal attention fusion with geometry
        x = self.fusion_block(
            image_feature=x,
            geometry_feature=geometry,
        )

        # Step 3: Anti-aliasing and channel projection convolution
        x = self.conv_block(x)

        return x
