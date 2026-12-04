import torch
from torch import nn

from SDENetFusionPointGrad.ImageEncoder.ImageEncoder import ImageEncoder
from SDENetFusionPointGrad.EdgeMapEncoder.EdgeMapEncoder import EdgeMapEncoder
from SDENetFusionPointGrad.GeometricEncoder.GeometricEncoder import GeometricEncoder
from SDENetFusionPointGrad.Decoder.Decoder import Decoder
from SDENetFusionPointGrad.Decoder.PredictionHead import PredictionHead


class Model(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels = (64, 128, 128, 256),
        num_classes: int = 1,
        num_heads: int = 4,
        **kwargs,
    ):
        super().__init__()

        edge_in_channels = kwargs.get("edge_in_channels", in_channels)
        edge_encoder_channels = kwargs.get("edge_encoder_channels", encoder_channels)
        geometric_in_channels = kwargs.get("geometric_in_channels", 3)
        geometric_encoder_channels = kwargs.get("geometric_encoder_channels", (64, 128, 128, 256))

        self.image_encoder = ImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=3,
            bottleneck_kernel=kwargs.get("bottleneck_kernel", 1),
            sde_block=kwargs.get("image_sde_block", kwargs.get("encoder_sde_block", "Full")),
            sd_conv_type=kwargs.get("image_sd_conv_type", kwargs.get("sd_conv_type", kwargs.get("conv_type", "learned"))),
        )

        self.edge_encoder = EdgeMapEncoder(
            in_channels=edge_in_channels,
            out_channels=edge_encoder_channels,
        )

        self.geometric_encoder = GeometricEncoder(
            in_channels=geometric_in_channels, 
            out_channels=geometric_encoder_channels,
        )

        decoder_channels = kwargs.get("decoder_channels", (256, 128, 128, 64))
        skip_channels = kwargs.get("skip_channels", (128, 128, 64))
        edge_channels = kwargs.get("edge_channels", (128, 128, 64))
        geometric_channels = kwargs.get("geometric_channels", (128, 128, 64))
        embed_dim = kwargs.get("embed_dim", 128)
        r = kwargs.get("r", (16, 16, 16))
        pooled_sizes = kwargs.get("pooled_sizes", ((8, 8), (8, 8), (16, 16), (32, 32)))
        dropout = kwargs.get("dropout", 0.0)

        # Decoder returns the final decoder feature map:
        # [B, 64, H, W]
        self.decoder = Decoder(
            num_heads=num_heads,
            channels=decoder_channels,
            skip_channels=skip_channels,
            edge_channels=edge_channels,
            geometric_channels=geometric_channels,
            embed_dim=embed_dim,
            r=r,
            pooled_sizes=pooled_sizes,
            num_multimodal_layers=1,
            num_image_layers=1,
            dropout=dropout,
            sde_block=kwargs.get("sde_block", ("Full", "Full", "Full")),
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
        *args,
        **kwargs,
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


if __name__ == "__main__":
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = Model(
        in_channels=3,
        num_classes=1,
        num_segments=1000,
        num_heads=4,
    ).to(device)

    model.eval()

    dummy_input = torch.randn(
        1,
        3,
        256,
        256,
        device=device,
    )

    with torch.no_grad():
        output = model(dummy_input)

    print("=" * 55)
    print("MODEL FORWARD PASS SUCCESSFUL")
    print("=" * 55)
    print("Input shape:", list(dummy_input.shape))
    print("Output shape:", list(output.shape))
    print("Expected shape:", [1, 1, 256, 256])
    from torchinfo import summary

    summary(
        model,
        input_size=(16, 3, 256, 256),
        depth=6,
    )