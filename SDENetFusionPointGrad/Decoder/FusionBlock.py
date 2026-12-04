import torch
import torch.nn as nn
import torch.nn.functional as F

class MultimodalAttentionLayer(nn.Module):
    """
    Transformer-style joint self-attention over:

        [image tokens | edge tokens | geometric tokens]

    All valid tokens can interact with one another.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
        feedforward_multiplier: int = 4,
    ):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim ({embed_dim}) must be divisible by "
                f"num_heads ({num_heads})."
            )

        hidden_dim = embed_dim * feedforward_multiplier

        # Pre-normalization for self-attention.
        self.norm1 = nn.LayerNorm(embed_dim)

        self.self_attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.attention_dropout = nn.Dropout(dropout)

        # Pre-normalization for feed-forward network.
        self.norm2 = nn.LayerNorm(embed_dim)

        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

        self.feed_forward_dropout = nn.Dropout(dropout)

    def forward(
        self,
        tokens: torch.Tensor
    ) -> torch.Tensor:
        # ------------------------------------------------------
        # Multi-head self-attention
        # ------------------------------------------------------
        normalized_tokens = self.norm1(tokens)

        attention_output, _ = self.self_attention(
            query=normalized_tokens,
            key=normalized_tokens,
            value=normalized_tokens,
            need_weights=False,
        )

        tokens = tokens + self.attention_dropout(attention_output)

        # ------------------------------------------------------
        # Feed-forward network
        # ------------------------------------------------------
        normalized_tokens = self.norm2(tokens)

        feed_forward_output = self.feed_forward(normalized_tokens)

        tokens = tokens + self.feed_forward_dropout(
            feed_forward_output
        )

        return tokens


class FusionBlock(nn.Module):
    def __init__(
        self,
        image_in_channels: int,
        edge_in_channels: int,
        geometric_in_channels: int = 128,
        embed_dim: int = 128,
        num_heads: int = 4,
        pooled_height: int = 16,
        pooled_width: int = 16,
        num_multimodal_layers: int = 2,
        num_image_layers: int = 1,
        dropout: float = 0.1,
        num_seeds: int = 128
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.pooled_height = pooled_height
        self.pooled_width = pooled_width
        self.num_spatial_tokens = pooled_height * pooled_width

        # ------------------------------------------------------
        # Feature projections
        # ------------------------------------------------------
        self.image_projection = nn.Sequential(
            nn.Conv2d(
                image_in_channels,
                embed_dim,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )

        self.edge_projection = nn.Sequential(
            nn.Conv2d(
                edge_in_channels,
                embed_dim,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )

        self.geometric_projection = nn.Sequential(
            nn.Conv2d(
                geometric_in_channels,
                embed_dim,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )

        # ------------------------------------------------------
        # Adaptive pooling
        # ------------------------------------------------------
        self.image_pool = nn.AdaptiveAvgPool2d(
            (pooled_height, pooled_width)
        )

        self.edge_pool = nn.AdaptiveAvgPool2d(
            (pooled_height, pooled_width)
        )

        self.geometric_pool = nn.AdaptiveAvgPool2d(
            (pooled_height, pooled_width)
        )
                
        # ------------------------------------------------------
        # Positional embeddings
        # ------------------------------------------------------
        # Image and edge tokens correspond to spatial positions.
        self.image_position_embedding = nn.Parameter(
            torch.zeros(
                1,
                self.num_spatial_tokens,
                embed_dim,
            )
        )

        self.edge_position_embedding = nn.Parameter(
            torch.zeros(
                1,
                self.num_spatial_tokens,
                embed_dim,
            )
        )

        self.geometric_position_embedding = nn.Parameter(
            torch.zeros(
                1,
                self.num_spatial_tokens,
                embed_dim,
            )
        )


        # ------------------------------------------------------
        # Modality embeddings
        # ------------------------------------------------------
        self.image_modality_embedding = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        self.edge_modality_embedding = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        self.geometric_modality_embedding = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        # ------------------------------------------------------
        # Multimodal attention
        # ------------------------------------------------------
        self.multimodal_attention_layers = nn.ModuleList(
            [
                MultimodalAttentionLayer(
                    embed_dim=embed_dim,
                    num_heads=num_heads,
                    dropout=dropout,
                )
                for _ in range(num_multimodal_layers)
            ]
        )

        self.multimodal_output_norm = nn.LayerNorm(embed_dim)

        # ------------------------------------------------------
        # Image-only self-attention
        # ------------------------------------------------------
        if num_image_layers > 0:
            image_attention_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                dropout=dropout,
                activation="relu",
                batch_first=True,
                norm_first=True,
            )

            self.image_self_attention = nn.TransformerEncoder(
                encoder_layer=image_attention_layer,
                num_layers=num_image_layers,
                norm=nn.LayerNorm(embed_dim),
            )
        else:
            self.image_self_attention = nn.Identity()

        # ------------------------------------------------------
        # Convert fused tokens back to a feature map
        # ------------------------------------------------------
        self.output_projection = nn.Sequential(
            nn.Conv2d(
                embed_dim,
                image_in_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(image_in_channels),
        )

        # Controls how strongly the attention branch affects the
        # original CNN feature map.
        self.residual_scale = nn.Parameter(
            torch.tensor(0.1)
        )

        self.output_activation = nn.ReLU(inplace=True)

        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        nn.init.trunc_normal_(
            self.image_position_embedding,
            std=0.02,
        )

        nn.init.trunc_normal_(
            self.edge_position_embedding,
            std=0.02,
        )
        
        nn.init.trunc_normal_(
            self.geometric_position_embedding,
            std=0.02,
        )

        nn.init.trunc_normal_(
            self.image_modality_embedding,
            std=0.02,
        )

        nn.init.trunc_normal_(
            self.edge_modality_embedding,
            std=0.02,
        )

        nn.init.trunc_normal_(
            self.geometric_modality_embedding,
            std=0.02,
        )

    @staticmethod
    def feature_map_to_tokens(
        feature_map: torch.Tensor,
    ) -> torch.Tensor:
        """
        Converts:

            [B, C, H, W]

        into:

            [B, H*W, C]
        """

        if feature_map.ndim != 4:
            raise ValueError(
                "feature_map must have shape [B, C, H, W], "
                f"but received {feature_map.shape}."
            )

        return feature_map.flatten(2).transpose(1, 2)

    def tokens_to_feature_map(
        self,
        tokens: torch.Tensor,
    ) -> torch.Tensor:
        """
        Converts:

            [B, pooled_height*pooled_width, embed_dim]

        into:

            [B, embed_dim, pooled_height, pooled_width]
        """

        batch_size, num_tokens, channels = tokens.shape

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
            .reshape(
                batch_size,
                self.embed_dim,
                self.pooled_height,
                self.pooled_width,
            )
        )

    

    def forward(
        self,
        image_feature: torch.Tensor,
        edge_feature: torch.Tensor,
        geometric_feature: torch.Tensor,
    ) -> torch.Tensor:
   
        batch_size = image_feature.shape[0]

        original_height = image_feature.shape[-2]
        original_width = image_feature.shape[-1]

        # ------------------------------------------------------
        # 1. Project feature dimensions
        # ------------------------------------------------------
        projected_image = self.image_projection(image_feature)
        projected_edge = self.edge_projection(edge_feature)
        projected_geometric = self.geometric_projection(geometric_feature)

        # ------------------------------------------------------
        # 2. Pool image and edge features
        # ------------------------------------------------------
        pooled_image = self.image_pool(projected_image)
        pooled_edge = self.edge_pool(projected_edge)
        pooled_geometric = self.geometric_pool(projected_geometric)

        # ------------------------------------------------------
        # 3. Convert spatial feature maps to tokens
        # ------------------------------------------------------
        image_tokens = self.feature_map_to_tokens(pooled_image)
        edge_tokens = self.feature_map_to_tokens(pooled_edge)
        geometric_tokens = self.feature_map_to_tokens(pooled_geometric)
        

        # ------------------------------------------------------
        # 4. Add positional embeddings
        # ------------------------------------------------------
        image_tokens = (
            image_tokens
            + self.image_position_embedding
        )

        edge_tokens = (
            edge_tokens
            + self.edge_position_embedding
        )
        
        geometric_tokens = (
            geometric_tokens
            + self.geometric_position_embedding
        )

        # ------------------------------------------------------
        # 5. Add modality embeddings
        # ------------------------------------------------------
        image_tokens = (
            image_tokens
            + self.image_modality_embedding
        )

        edge_tokens = (
            edge_tokens
            + self.edge_modality_embedding
        )

        geometric_tokens = (
            geometric_tokens
            + self.geometric_modality_embedding
        )

        # ------------------------------------------------------
        # 6. Concatenate modalities
        # ------------------------------------------------------
        combined_tokens = torch.cat(
            [
                image_tokens,
                edge_tokens,
                geometric_tokens,
            ],
            dim=1,
        )


        # ------------------------------------------------------
        # 7. Joint multimodal self-attention
        # ------------------------------------------------------
        for attention_layer in self.multimodal_attention_layers:
            combined_tokens = attention_layer(
                tokens=combined_tokens
            )

        combined_tokens = self.multimodal_output_norm(
            combined_tokens
        )

        # ------------------------------------------------------
        # 8. Extract updated image tokens
        # ------------------------------------------------------
        image_token_count = image_tokens.shape[1]

        fused_image_tokens = combined_tokens[
            :,
            :image_token_count,
            :,
        ]

        # ------------------------------------------------------
        # 9. Image-only self-attention
        # ------------------------------------------------------
        fused_image_tokens = self.image_self_attention(
            fused_image_tokens
        )

        # ------------------------------------------------------
        # 10. Convert tokens back into feature map
        # ------------------------------------------------------
        fused_image_map = self.tokens_to_feature_map(
            fused_image_tokens
        )

        # ------------------------------------------------------
        # 11. Upsample to original image-feature resolution
        # ------------------------------------------------------
        fused_image_map = F.interpolate(
            fused_image_map,
            size=(original_height, original_width),
            mode="bilinear",
            align_corners=False,
        )

        # ------------------------------------------------------
        # 12. Project back to original image channels
        # ------------------------------------------------------
        fused_image_map = self.output_projection(
            fused_image_map
        )

        # ------------------------------------------------------
        # 13. Residual fusion
        # ------------------------------------------------------
        output = (
            image_feature
            + self.residual_scale * fused_image_map
        )

        return self.output_activation(output)
