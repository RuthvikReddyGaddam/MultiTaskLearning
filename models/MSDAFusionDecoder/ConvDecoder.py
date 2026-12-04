import torch
import torch.nn as nn

from models.encoders.sde_block.SDEBlock import SDEBlock


class DecoderBlock(nn.Module):
    def __init__(
        self,
        skip_channels,
        decoder_channels,
        edge_channels,
        geometric_channels,
        out_channels,
        r
    ):
        super().__init__()

        self.skip_channels = skip_channels
        self.decoder_channels = decoder_channels
        self.out_channels = out_channels

        # -------------------------------------------------
        # SDE fusion between image skip + decoder feature
        # -------------------------------------------------
        self.up_block = SDEBlock(
            in_channels=skip_channels,
            dec_in_channels=decoder_channels,
            r=r,
            input=False
        )

        # Important:
        # SDEBlock output channels are not necessarily
        # equal to skip_channels.
        self.sde_out_channels = self.up_block.calculate_C_sd()

        self.sde_out_conv = nn.Sequential(
            nn.Conv2d(in_channels=self.sde_out_channels, out_channels = skip_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(skip_channels),
            nn.ReLU(),
            
            nn.Conv2d(in_channels=skip_channels, out_channels = skip_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(skip_channels),
            nn.ReLU(),

        )
        # -------------------------------------------------
        # Image + Edge + Geometric fusion
        # -------------------------------------------------
        fusion_in_channels = (
            skip_channels
            + edge_channels
            + geometric_channels
        )

        self.fusion_block = nn.Sequential(
            nn.Conv2d(
                in_channels=fusion_in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(
        self,
        skip,
        x,
        edge,
        geometric,
        indices=None,
    ):

        # Image skip + previous decoder feature
        x = self.up_block(skip, x, indices=indices)

        x = self.sde_out_conv(x)
        
        # Multi-modal fusion
        x = torch.cat(
            [x, edge, geometric],
            dim=1
        )

        x = self.fusion_block(x)

        return x

class Decoder(nn.Module):

    FEATURE_NAMES = (
        "skip_l1",
        "skip_l2",
        "skip_l3",
    )

    def __init__(
        self,
        channels=(256, 128, 128, 64),
        skip_channels=(128, 128, 64),
        edge_channels=(128, 128, 64),
        geometric_channels=(128, 128, 64),
        r=(16, 16, 16),
    ):
        super().__init__()

        self.channels = channels

        # -------------------------------------------------
        # Bottleneck fusion
        #
        # image      = 256
        # edge       = 256
        # geometric  = 256
        #
        # concat -> 768
        # -------------------------------------------------
        self.bottleneck_fusion = nn.Sequential(
            nn.Conv2d(
                in_channels=3 * channels[0],
                out_channels=channels[0],
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(channels[0]),
            nn.ReLU(inplace=True)
        )

        # -------------------------------------------------
        # Decoder blocks
        # -------------------------------------------------
        decoder_blocks = {}

        for index, feature_name in enumerate(
            self.FEATURE_NAMES
        ):

            decoder_blocks[feature_name] = DecoderBlock(
                skip_channels=skip_channels[index],

                # Previous decoder stage channels
                decoder_channels=channels[index],

                edge_channels=edge_channels[index],

                geometric_channels=geometric_channels[index],

                # Current decoder output
                out_channels=channels[index + 1],

                r=r[index]
            )

        self.decoder_blocks = nn.ModuleDict(
            decoder_blocks
        )

    def forward(
        self,
        image_features,
        edge_features,
        geometric_features
    ):

        # -------------------------------------------------
        # Bottleneck
        # -------------------------------------------------
        x = torch.cat(
            [
                image_features["bottleneck"],
                edge_features["bottleneck"],
                geometric_features["bottleneck"],
            ],
            dim=1
        )

        x = self.bottleneck_fusion(x)

        # -------------------------------------------------
        # Decoder
        # -------------------------------------------------
        pool_indices = image_features.get("pool_indices", {}) if isinstance(image_features, dict) else {}
        for feature_name in self.FEATURE_NAMES:
            indices = pool_indices.get(feature_name, None) if isinstance(pool_indices, dict) else None
            x = self.decoder_blocks[feature_name](
                skip=image_features[feature_name],
                x=x,
                edge=edge_features[feature_name],
                geometric=geometric_features[feature_name],
                indices=indices,
            )

        return x