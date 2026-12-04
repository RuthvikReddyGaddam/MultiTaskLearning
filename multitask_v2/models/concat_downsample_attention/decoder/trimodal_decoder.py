from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders.sde_block.SDEBlock import SDEBlock
from models.encoders.image_encoder import ConvBlock
from models.concat_downsample_attention.decoder.fusion_block import MultimodalAttentionLayer


class TriModalFusionBlock(nn.Module):
    """
    Tri-modal Approach B FusionBlock:
    Projects (image, edge, geometry) features to embed_dim, pools each to
    (pooled_height, pooled_width), adds per-modality positional and modality
    embeddings, runs joint self-attention across [image | edge | geometry] tokens,
    projects fused image tokens back to image_in_channels, bilinearly upsamples if
    pooled, and returns a scaled residual update on image_feature.
    """

    def __init__(
        self,
        image_in_channels: int,
        edge_in_channels: int,
        geometry_in_channels: int,
        embed_dim: int = 128,
        num_heads: int = 4,
        pooled_height: int = 16,
        pooled_width: int = 16,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.pooled_height = pooled_height
        self.pooled_width = pooled_width
        self.num_spatial_tokens = pooled_height * pooled_width

        # 1x1 channel projections (bias=False) + GroupNorm to match modality token scales
        proj_groups = self._get_num_groups(embed_dim)
        self.image_projection = nn.Sequential(
            nn.Conv2d(
                image_in_channels,
                embed_dim,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(proj_groups, embed_dim),
        )
        self.edge_projection = nn.Sequential(
            nn.Conv2d(
                edge_in_channels,
                embed_dim,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(proj_groups, embed_dim),
        )
        self.geometry_projection = nn.Sequential(
            nn.Conv2d(
                geometry_in_channels,
                embed_dim,
                kernel_size=1,
                bias=False,
            ),
            nn.GroupNorm(proj_groups, embed_dim),
        )

        # Adaptive pooling
        self.image_pool = nn.AdaptiveAvgPool2d((pooled_height, pooled_width))
        self.edge_pool = nn.AdaptiveAvgPool2d((pooled_height, pooled_width))
        self.geometry_pool = nn.AdaptiveAvgPool2d((pooled_height, pooled_width))

        # Positional embeddings
        self.image_position_embedding = nn.Parameter(
            torch.zeros(1, self.num_spatial_tokens, embed_dim)
        )
        self.edge_position_embedding = nn.Parameter(
            torch.zeros(1, self.num_spatial_tokens, embed_dim)
        )
        self.geometry_position_embedding = nn.Parameter(
            torch.zeros(1, self.num_spatial_tokens, embed_dim)
        )

        # Modality embeddings
        self.image_modality_embedding = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )
        self.edge_modality_embedding = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )
        self.geometry_modality_embedding = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        # Joint multimodal self-attention
        self.multimodal_attention = MultimodalAttentionLayer(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
        )

        self.output_projection = nn.Sequential(
            nn.Conv2d(
                embed_dim,
                image_in_channels,
                kernel_size=1,
                bias=False,
            )
        )

        self.fusion_scale = nn.Parameter(torch.tensor(0.1))

        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        for param in (
            self.image_position_embedding,
            self.edge_position_embedding,
            self.geometry_position_embedding,
            self.image_modality_embedding,
            self.edge_modality_embedding,
            self.geometry_modality_embedding,
        ):
            nn.init.trunc_normal_(param, std=0.02)

    @staticmethod
    def _get_num_groups(channels: int, max_groups: int = 8) -> int:
        num_groups = min(max_groups, max(1, channels // 4))
        while num_groups > 1 and channels % num_groups != 0:
            num_groups -= 1
        return num_groups

    @staticmethod
    def feature_map_to_tokens(feature_map: torch.Tensor) -> torch.Tensor:
        """Converts [B, C, H, W] -> [B, H*W, C]."""
        if feature_map.ndim != 4:
            raise ValueError(
                "feature_map must have shape [B, C, H, W], "
                f"but received {feature_map.shape}."
            )
        return feature_map.flatten(2).transpose(1, 2)

    def tokens_to_feature_map(self, tokens: torch.Tensor) -> torch.Tensor:
        """Converts [B, pooled_height*pooled_width, embed_dim] -> [B, embed_dim, pooled_height, pooled_width]."""
        batch_size, num_tokens, channels = tokens.shape

        if not torch.jit.is_tracing():
            if num_tokens != self.num_spatial_tokens:
                raise ValueError(
                    f"Expected {self.num_spatial_tokens} image tokens, "
                    f"but received {num_tokens}."
                )
            if channels != self.embed_dim:
                raise ValueError(
                    f"Expected token dimension {self.embed_dim}, "
                    f"but received {channels}."
                )

        return (
            tokens.transpose(1, 2)
            .contiguous()
            .reshape(
                batch_size,
                self.embed_dim,
                self.pooled_height,
                self.pooled_width,
            )
        )

    def _pool_if_needed(
        self,
        feature_map: torch.Tensor,
        pool_layer: nn.AdaptiveAvgPool2d,
    ) -> torch.Tensor:
        if torch.jit.is_tracing():
            return pool_layer(feature_map)
        if feature_map.shape[-2] != self.pooled_height or feature_map.shape[-1] != self.pooled_width:
            return pool_layer(feature_map)
        return feature_map

    def forward(
        self,
        image_feature: torch.Tensor,
        edge_feature: torch.Tensor,
        geometry_feature: torch.Tensor,
    ) -> torch.Tensor:
        original_height = image_feature.shape[-2]
        original_width = image_feature.shape[-1]

        # 1. Project feature dimensions
        projected_image = self.image_projection(image_feature)
        projected_edge = self.edge_projection(edge_feature)
        projected_geometry = self.geometry_projection(geometry_feature)

        # 2. Pool spatial features when dims differ from (pooled_height, pooled_width)
        pooled_image = self._pool_if_needed(projected_image, self.image_pool)
        pooled_edge = self._pool_if_needed(projected_edge, self.edge_pool)
        pooled_geometry = self._pool_if_needed(projected_geometry, self.geometry_pool)

        # 3. Convert spatial feature maps to tokens
        image_tokens = self.feature_map_to_tokens(pooled_image)
        edge_tokens = self.feature_map_to_tokens(pooled_edge)
        geometry_tokens = self.feature_map_to_tokens(pooled_geometry)

        # 4. Add positional embeddings
        image_tokens = image_tokens + self.image_position_embedding
        edge_tokens = edge_tokens + self.edge_position_embedding
        geometry_tokens = geometry_tokens + self.geometry_position_embedding

        # 5. Add modality embeddings
        image_tokens = image_tokens + self.image_modality_embedding
        edge_tokens = edge_tokens + self.edge_modality_embedding
        geometry_tokens = geometry_tokens + self.geometry_modality_embedding

        # 6. Concatenate modalities and apply joint self-attention
        combined_tokens = torch.cat(
            [image_tokens, edge_tokens, geometry_tokens],
            dim=1,
        )
        combined_tokens = self.multimodal_attention(combined_tokens)

        image_token_count = image_tokens.shape[1]
        fused_image_tokens = combined_tokens[:, :image_token_count, :]

        # 7. Convert tokens back into feature map at pooled resolution
        fused_image_tokens = self.tokens_to_feature_map(fused_image_tokens)

        # 8. Channel projection at pooled resolution
        fused_image_tokens = self.output_projection(fused_image_tokens)

        # 9. Bilinearly upsample to original resolution if pooled
        if torch.jit.is_tracing() or not (self.pooled_height == original_height and self.pooled_width == original_width):
            fused_image_tokens = F.interpolate(
                fused_image_tokens,
                size=(original_height, original_width),
                mode="bilinear",
                align_corners=False,
            )

        return image_feature + self.fusion_scale * fused_image_tokens


class TriModalDecoderBlock(nn.Module):
    """
    Tri-modal decoder block: SDEBlock -> TriModalFusionBlock -> ConvBlock.
    """

    def __init__(
        self,
        skip_channels: int,
        decoder_channels: int,
        out_channels: int,
        edge_channels: int,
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

        self.fusion_block = TriModalFusionBlock(
            image_in_channels=self.sde_block_out_channels,
            edge_in_channels=edge_channels,
            geometry_in_channels=geometry_channels,
            embed_dim=embed_dim,
            num_heads=num_heads,
            pooled_height=pooled_height,
            pooled_width=pooled_width,
            dropout=dropout,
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
        x: torch.Tensor,
        image: torch.Tensor,
        edge: torch.Tensor,
        geometry: torch.Tensor,
        indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.sde_block(image, x, indices=indices)
        x = self.fusion_block(
            image_feature=x,
            edge_feature=edge,
            geometry_feature=geometry,
        )
        x = self.conv_block(x)
        return x


class TriModalDecoder(nn.Module):
    FEATURE_NAMES = (
        "skip_l1",
        "skip_l2",
        "skip_l3",
    )

    def __init__(
        self,
        num_heads: int = 8,
        channels: Tuple[int, ...] = (256, 128, 128, 64),
        skip_channels: Tuple[int, ...] = (128, 128, 64),
        edge_channels: Tuple[int, ...] = (256, 128, 128, 64),
        geometry_channels: Tuple[int, ...] = (256, 128, 128, 64),
        embed_dim: int = 128,
        sde_block: Tuple[str, ...] = ("SE_only", "Full", "Full"),
        r: Tuple[int, ...] = (16, 16, 8),
        dropout: float = 0.0,
        pooled_sizes: Tuple[Tuple[int, int], ...] = (
            (32, 32),  # Bottleneck
            (64, 64),  # skip_l1
            (64, 64),  # skip_l2
            (64, 64),  # skip_l3
        ),
    ):
        super().__init__()

        self.bottleneck_fusion = TriModalFusionBlock(
            image_in_channels=channels[0],
            edge_in_channels=edge_channels[0],
            geometry_in_channels=geometry_channels[0],
            embed_dim=embed_dim,
            num_heads=num_heads,
            pooled_height=pooled_sizes[0][0],
            pooled_width=pooled_sizes[0][1],
            dropout=dropout,
        )

        decoder_blocks = {}
        for index, feature_name in enumerate(self.FEATURE_NAMES):
            pooled_height, pooled_width = pooled_sizes[index + 1]
            decoder_blocks[feature_name] = TriModalDecoderBlock(
                skip_channels=skip_channels[index],
                decoder_channels=channels[index],
                out_channels=channels[index + 1],
                edge_channels=edge_channels[index + 1],
                geometry_channels=geometry_channels[index + 1],
                sde_block=sde_block[index],
                r=r[index],
                embed_dim=embed_dim,
                num_heads=num_heads,
                pooled_height=pooled_height,
                pooled_width=pooled_width,
                dropout=dropout,
                k_size=3,
                stride=1,
                padding=1,
            )

        self.decoder_blocks = nn.ModuleDict(decoder_blocks)

    def forward(
        self,
        image_features: Dict[str, torch.Tensor],
        edge_features: Dict[str, torch.Tensor],
        geometry_features: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        pool_indices = image_features.get("pool_indices", {})
        x = self.bottleneck_fusion(
            image_feature=image_features["bottleneck"],
            edge_feature=edge_features["bottleneck"],
            geometry_feature=geometry_features["bottleneck"],
        )
        for feature_name in self.FEATURE_NAMES:
            indices = pool_indices.get(feature_name, None) if isinstance(pool_indices, dict) else None
            x = self.decoder_blocks[feature_name](
                x=x,
                image=image_features[feature_name],
                edge=edge_features[feature_name],
                geometry=geometry_features[feature_name],
                indices=indices,
            )

        return x


__all__ = [
    "TriModalFusionBlock",
    "TriModalDecoderBlock",
    "TriModalDecoder",
]
