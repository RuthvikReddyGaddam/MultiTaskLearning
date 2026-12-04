from typing import Optional, Union, Tuple
import torch
from torch import nn

from models.SDENetPointGrad.SDENetPointGradEXP.ImageEncoder.ImageEncoder import ImageEncoder
from models.SDENetPointGrad.SDENetPointGradEXP.GeometricEncoder.GeometricEncoder import GeometricEncoder
from models.SDENetPointGrad.SDENetPointGradEXP.Decoder.Decoder import Decoder
from models.SDENetPointGrad.SDENetPointGradEXP.Decoder.PredictionHead import PredictionHead


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels=(
            64,
            128,
            128,
            256,
        ),
        decoder_channels=(
            256,
            128,
            128,
            64,
        ),
        skip_channels=(
            128,
            128,
            64,
        ),
        embed_dim: int = 128,
        num_heads: int = 4,
        sde_block=(
            "SE_only",
            "Full",
            "Full"
        ),
        r=(
            16,
            16,
            8,
        ),
        pooled_sizes=(
            (32, 32),    # Bottleneck
            (64, 64),    # skip_l1
            (64, 64),    # skip_l2
            (64, 64),    # skip_l3
        ),
        dropout: float = 0.0,
        image_sde_r: int = 3,
        geometric_in_channels: int = 3,
        geometric_encoder_channels=None,
        classification: bool = False,
        num_classes: int = 1,
        num_classification_classes: int = 5,
    ):
        super().__init__()

        if geometric_encoder_channels is None:
            geometric_encoder_channels = encoder_channels

        self.classification = classification
        self.num_classes = num_classes
        self.num_classification_classes = num_classification_classes

        # =====================================================
        # 1. IMAGE ENCODER (Depthwise SDE Block)
        # =====================================================
        self.image_encoder = ImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=image_sde_r,
        )

        # =====================================================
        # 2. GEOMETRIC ENCODER (PointGrad Convolutions)
        # =====================================================
        self.geometric_encoder = GeometricEncoder(
            in_channels=geometric_in_channels,
            out_channels=geometric_encoder_channels,
        )

        # =====================================================
        # 3. DECODER (Multimodal Attention Fusion)
        # =====================================================
        self.decoder = Decoder(
            num_heads=num_heads,
            channels=decoder_channels,
            skip_channels=skip_channels,
            geometry_channels=(
                geometric_encoder_channels[3],
                geometric_encoder_channels[2],
                geometric_encoder_channels[1],
                geometric_encoder_channels[0],
            ),
            embed_dim=embed_dim,
            sde_block=sde_block,
            r=r,
            pooled_sizes=pooled_sizes,
            dropout=dropout,
        )

        # =====================================================
        # 4. PREDICTION HEAD (Segmentation + Classification)
        # =====================================================
        self.prediction_head = PredictionHead(
            in_channels=decoder_channels[-1],
            classification=classification,
            num_classes=num_classes,
            num_classification_classes=num_classification_classes,
        )

    def forward(
        self,
        x: torch.Tensor,
    ):
        if x.ndim != 4:
            raise ValueError(
                "Input must have shape [B, C, H, W], "
                f"but received {x.shape}."
            )

        # 1. Feature extraction
        image_features = self.image_encoder(x)
        geometric_features = self.geometric_encoder(x)

        # 2. Decoder fusion
        decoder_features = self.decoder(
            image_features=image_features,
            geometry_features=geometric_features,
        )

        # 3. Prediction (seg_map or (seg_map, class_map))
        logits = self.prediction_head(
            decoder_features
        )

        return logits
