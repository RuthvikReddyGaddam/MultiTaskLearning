from typing import Dict, Tuple, List, Optional

import torch
import torch.nn as nn

from models.MSDAFusionDecoder.FusionBlock import MSDAFusion
from models.MSDAFusionDecoder.DecoderBlock import DecoderBlock


class PyramidProjection(nn.Module):
    """
    Projects each encoder pyramid level to the common MSDA
    embedding dimension.

    Projection happens ONCE per forward pass and the projected
    features are reused by all decoder blocks.
    """

    def __init__(
        self,
        channels: Tuple[int, ...],
        embed_dim: int,
    ):
        super().__init__()

        self.projections = nn.ModuleList([
            (
                nn.Identity()
                if channel == embed_dim
                else nn.Conv2d(
                    in_channels=channel,
                    out_channels=embed_dim,
                    kernel_size=1,
                )
            )
            for channel in channels
        ])

    def forward(
        self,
        features: List[torch.Tensor],
    ) -> List[torch.Tensor]:

        assert len(features) == len(self.projections)

        return [
            projection(feature)
            for projection, feature
            in zip(self.projections, features)
        ]


class Decoder(nn.Module):
    """
    Decoder architecture:

        Image bottleneck
              |
              |------ Edge pyramid
              |------ Geometry pyramid
              v
        Bottleneck MSDA Fusion
              |
              v
          DecoderBlock 1
          image skip_l1
              |
              |------ Edge pyramid
              |------ Geometry pyramid
              v
          DecoderBlock 2
          image skip_l2
              |
              |------ Edge pyramid
              |------ Geometry pyramid
              v
          DecoderBlock 3
          image skip_l3
              |
              v
        Prediction Head


    All edge/geometric encoder features are projected ONCE
    to `embed_dim` and reused by every MSDA fusion block.
    """

    FEATURE_NAMES = (
        "skip_l1",
        "skip_l2",
        "skip_l3",
    )

    # Full pyramid including bottleneck.
    PYRAMID_NAMES = (
        "bottleneck",
        "skip_l1",
        "skip_l2",
        "skip_l3",
    )

    def __init__(
        self,

        # ---------------------------------------------
        # Decoder channels
        # ---------------------------------------------
        channels: Tuple[int, ...] = (
            256,   # bottleneck
            128,   # decoder stage 1 output
            128,   # decoder stage 2 output
            64,    # decoder stage 3 output
        ),

        # Image encoder skip channels
        skip_channels: Tuple[int, ...] = (
            128,
            128,
            64,
        ),

        # ---------------------------------------------
        # Edge encoder pyramid channels
        #
        # Order:
        # bottleneck, skip_l1, skip_l2, skip_l3
        # ---------------------------------------------
        edge_channels: Tuple[int, ...] = (
            256,
            128,
            128,
            64,
        ),

        # ---------------------------------------------
        # Geometry encoder pyramid channels
        # ---------------------------------------------
        geometric_channels: Tuple[int, ...] = (
            256,
            128,
            128,
            64,
        ),

        # ---------------------------------------------
        # MSDA configuration
        # ---------------------------------------------
        embed_dim: int = 128,
        num_heads: int = 4,
        num_points: int = 4,

        # ---------------------------------------------
        # SDE decoder configuration
        # ---------------------------------------------
        r: Tuple[int, ...] = (
            16,
            16,
            16,
        ),
    ):
        super().__init__()

        # =====================================================
        # Sanity checks
        # =====================================================

        assert len(channels) == len(self.FEATURE_NAMES) + 1, (
            "channels must contain bottleneck channels followed "
            "by one output channel count per decoder stage."
        )

        assert len(skip_channels) == len(self.FEATURE_NAMES)

        assert len(r) == len(self.FEATURE_NAMES)

        assert len(edge_channels) == len(self.PYRAMID_NAMES)

        assert len(geometric_channels) == len(
            self.PYRAMID_NAMES
        )

        self.embed_dim = embed_dim

        # Number of MSDA feature levels.
        #
        # Here:
        #
        # bottleneck
        # skip_l1
        # skip_l2
        # skip_l3
        #
        # = 4 levels

        self.num_levels = len(
            self.PYRAMID_NAMES
        )

        # =====================================================
        # 1. EDGE PYRAMID PROJECTION
        # =====================================================
        #
        # Example:
        #
        # 256 -> 128
        # 128 -> 128
        # 128 -> 128
        #  64 -> 128
        #
        # This happens ONCE.
        # =====================================================

        self.edge_projection = PyramidProjection(
            channels=edge_channels,
            embed_dim=embed_dim,
        )

        # =====================================================
        # 2. GEOMETRY PYRAMID PROJECTION
        # =====================================================

        self.geometry_projection = PyramidProjection(
            channels=geometric_channels,
            embed_dim=embed_dim,
        )

        # =====================================================
        # 3. BOTTLENECK MSDA FUSION
        # =====================================================
        #
        # Query:
        #
        # image bottleneck
        #
        # Values:
        #
        # complete edge pyramid
        # complete geometry pyramid
        #
        # =====================================================

        self.bottleneck_fusion = MSDAFusion(
            image_channels=channels[0],
            embed_dim=embed_dim,
            num_levels=self.num_levels,
            num_heads=num_heads,
            num_points=num_points,
        )

        # =====================================================
        # 4. DECODER STAGES
        # =====================================================

        decoder_blocks = {}

        for index, feature_name in enumerate(
            self.FEATURE_NAMES
        ):

            decoder_blocks[
                feature_name
            ] = DecoderBlock(

                # Image skip feature
                skip_channels=skip_channels[index],

                # Previous decoder feature
                decoder_channels=channels[index],

                # Current decoder output
                out_channels=channels[index + 1],

                # SDE parameter
                r=r[index],

                # MSDA configuration
                embed_dim=embed_dim,
                num_levels=self.num_levels,
                num_heads=num_heads,
                num_points=num_points,

                # Conv configuration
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
        edge_features: Optional[Dict[str, torch.Tensor]] = None,
        geometric_features: Optional[Dict[str, torch.Tensor]] = None,
        geometry_features: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:

        if geometric_features is None and geometry_features is not None:
            geometric_features = geometry_features
        if edge_features is None and geometric_features is not None:
            edge_features = geometric_features
        if geometric_features is None and edge_features is not None:
            geometric_features = edge_features

        # =====================================================
        # 1. BUILD EDGE PYRAMID
        # =====================================================

        edge_pyramid = [
            edge_features[name]
            for name in self.PYRAMID_NAMES
        ]

        # Before:
        #
        # [
        #   B x 256 x H4 x W4,
        #   B x 128 x H3 x W3,
        #   B x 128 x H2 x W2,
        #   B x  64 x H1 x W1,
        # ]

        edge_pyramid = self.edge_projection(
            edge_pyramid
        )

        # After:
        #
        # [
        #   B x 128 x H4 x W4,
        #   B x 128 x H3 x W3,
        #   B x 128 x H2 x W2,
        #   B x 128 x H1 x W1,
        # ]

        # =====================================================
        # 2. BUILD GEOMETRY PYRAMID
        # =====================================================

        geometry_pyramid = [
            geometric_features[name]
            for name in self.PYRAMID_NAMES
        ]

        geometry_pyramid = (
            self.geometry_projection(
                geometry_pyramid
            )
        )

        # =====================================================
        # 3. BOTTLENECK FUSION
        # =====================================================
        #
        # image bottleneck is the spatial query.
        #
        # It retrieves information from all 4 edge scales
        # and all 4 geometry scales.
        # =====================================================

        x = self.bottleneck_fusion(
            image=image_features[
                "bottleneck"
            ],
            edge_features=edge_pyramid,
            geometry_features=geometry_pyramid,
        )

        # =====================================================
        # 4. DECODER STAGES
        # =====================================================

        pool_indices = image_features.get("pool_indices", {}) if isinstance(image_features, dict) else {}
        for feature_name in self.FEATURE_NAMES:
            indices = pool_indices.get(feature_name, None) if isinstance(pool_indices, dict) else None
            x = self.decoder_blocks[
                feature_name
            ](
                # Previous decoder output
                x=x,

                # Current IMAGE skip connection
                image=image_features[
                    feature_name
                ],

                # Same projected edge pyramid reused
                edge_features=edge_pyramid,

                # Same projected geometry pyramid reused
                geometry_features=geometry_pyramid,

                # MaxPool unpooling indices
                indices=indices,
            )

        return x