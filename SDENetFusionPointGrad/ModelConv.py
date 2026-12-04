import torch
from torch import nn

from SDENetFusionPointGrad.ImageEncoder.ImageEncoder import ImageEncoder
from SDENetFusionPointGrad.EdgeMapEncoder.EdgeMapEncoder import EdgeMapEncoder
from SDENetFusionPointGrad.GeometricEncoder.GeometricEncoder import GeometricEncoder
from SDENetFusionPointGrad.Decoder.ConvDecoder import Decoder
from SDENetFusionPointGrad.Decoder.PredictionHead import PredictionHead


class ModelConv(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels = (64, 128, 128, 256),
        num_classes: int = 1,
    ):
        super().__init__()

        self.image_encoder = ImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=3,
            bottleneck_kernel=kwargs.get("bottleneck_kernel", 1),
            sde_block=kwargs.get("image_sde_block", kwargs.get("encoder_sde_block", "Full")),
            sd_conv_type=kwargs.get("image_sd_conv_type", kwargs.get("sd_conv_type", kwargs.get("conv_type", "learned"))),
        )

        self.edge_encoder = EdgeMapEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
        )

        self.geometric_encoder = GeometricEncoder(
            in_channels=3, 
            out_channels=(64, 128, 128, 256)
        )

        # Decoder returns the final decoder feature map:
        # [B, 64, H, W]
        self.decoder = Decoder(
            channels=(256, 128, 128, 64),
            skip_channels=(128, 128, 64),
            edge_channels=(128, 128, 64),
            geometric_channels=(128, 128, 64),
            r=(16, 16, 16),
        )

        # Prediction is applied only here.
        self.prediction_head = PredictionHead(
            in_channels=64,
            classification=False,
            num_classes=num_classes,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        image_features = self.image_encoder(x)
        edge_features = self.edge_encoder(x)
        geometric_features = self.geometric_encoder(x)

        decoder_features = self.decoder(
            image_features=image_features,
            edge_features=edge_features,
            geometric_features=geometric_features,
        )

        logits = self.prediction_head(
            decoder_features
        )

        return logits
