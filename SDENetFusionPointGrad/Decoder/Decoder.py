from typing import Dict, Tuple, Any, Optional

import torch
import torch.nn as nn

from SDENetFusionPointGrad.Decoder.FusionBlock import FusionBlock
from SDENetFusionPointGrad.Decoder.DecoderBlock import DecoderBlock


class Decoder(nn.Module):
    """
    Decoder order:

        bottleneck
            ↓
        skip_l1
            ↓
        skip_l2
            ↓
        skip_l3
            ↓
        prediction head
    """

    FEATURE_NAMES = (
        "skip_l1",
        "skip_l2",
        "skip_l3",
    )

    def __init__(
        self,
        num_heads: int = 4,
        channels: Tuple[int, ...] = (
            256,
            128,
            128,
            64,
        ),
        skip_channels: Tuple[int, ...] = (
            128,
            128,
            64,
        ),
        edge_channels: Tuple[int, ...] = (
            128,
            128,
            64,
        ),
        geometric_channels: Tuple[int, ...] = (
            128,
            128,
            64,
        ),
        embed_dim: int = 128,
        r: Tuple[int, ...] = (
            16,
            16,
            16,
        ),
        pooled_sizes: Tuple[Tuple[int, int], ...] = (
            (8, 8),    # Bottleneck
            (8, 8),    # skip_l1
            (8, 8),    # skip_l2
            (8, 8),    # skip_l3
        ),
        num_multimodal_layers: int = 1,
        num_image_layers: int = 1,
        dropout: float = 0.0,
        sde_block: Any = ("Full", "Full", "Full"),
        **kwargs,
    ):
        super().__init__()


        # ------------------------------------------------------
        # Bottleneck fusion
        # ------------------------------------------------------
        bottleneck_pool_height, bottleneck_pool_width = (
            pooled_sizes[0]
        )

        self.bottleneck_fusion = FusionBlock(
            image_in_channels=channels[0],
            edge_in_channels=channels[0],
            geometric_in_channels=channels[0],
            embed_dim=embed_dim,
            num_heads=num_heads,
            pooled_height=bottleneck_pool_height,
            pooled_width=bottleneck_pool_width,
            num_multimodal_layers=num_multimodal_layers,
            num_image_layers=num_image_layers,
            dropout=dropout,
            
        )

        # ------------------------------------------------------
        # Decoder stages
        # ------------------------------------------------------
        decoder_blocks = {}

        for index, feature_name in enumerate(
            self.FEATURE_NAMES
        ):
            pooled_height, pooled_width = (
                pooled_sizes[index + 1]
            )

            stage_sde_block = sde_block[index] if isinstance(sde_block, (list, tuple)) else sde_block
            decoder_blocks[feature_name] = DecoderBlock(
                skip_channels=skip_channels[index],
                decoder_channels=channels[index],
                out_channels=channels[index + 1],
                edge_channels=edge_channels[index],
                geometric_channels=geometric_channels[index],
                r=r[index],
                embed_dim=embed_dim,
                num_heads=num_heads,
                pooled_height=pooled_height,
                pooled_width=pooled_width,
                num_multimodal_layers=(
                    num_multimodal_layers
                ),
                num_image_layers=num_image_layers,
                dropout=dropout,
                sde_block=stage_sde_block,
                k_size=3,
                stride=1,
                padding=1,
            )

        self.decoder_blocks = nn.ModuleDict(
            decoder_blocks
        )


    def forward(
        self,
        image_features: Dict[str, torch.Tensor],
        edge_features: Dict[str, torch.Tensor],
        geometric_features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        # ------------------------------------------------------
        # 1. Bottleneck fusion
        # ------------------------------------------------------
        x = self.bottleneck_fusion(
            image_feature=image_features["bottleneck"],
            edge_feature=edge_features["bottleneck"],
            geometric_feature=geometric_features["bottleneck"]
        )

        # ------------------------------------------------------
        # 2. Decoder stages
        # ------------------------------------------------------
        for feature_name in self.FEATURE_NAMES:
            x = self.decoder_blocks[feature_name](
                x=x,
                image=image_features[feature_name],
                edge=edge_features[feature_name],
                geometric=geometric_features[feature_name],
            )

        return x

