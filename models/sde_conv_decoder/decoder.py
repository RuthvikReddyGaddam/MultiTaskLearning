from typing import Dict, Tuple, Optional, Any
import torch
import torch.nn as nn

from models.encoders.sde_block.SDEBlock import SDEBlock
from models.encoders.image_encoder import ConvBlock


class SDEUpBlock(nn.Module):
    """
    SDE Upsample Block followed by two convolutions:
      1. SDEBlock: upsamples deeper decoder feature to match skip resolution
         and fuses with skip feature map via structural difference and excitation.
      2. First ConvBlock (3x3): projects sde_out_channels -> out_channels.
      3. Second ConvBlock (3x3): refines out_channels -> out_channels.
    """
    def __init__(
        self,
        skip_channels: int,
        decoder_channels: int,
        out_channels: int,
        sde_block: Optional[Any] = None,
        r: int = 16,
        kernel_size: int = 3,
        padding: int = 1,
        stride: int = 1,
        **kwargs,
    ):
        super().__init__()

        # SDE Skip-Fusion Block (upsamples deeper feature dec_in to skip resolution)
        self.sde_block = SDEBlock(
            in_channels=skip_channels,
            dec_in_channels=decoder_channels,
            r=r,
            k_size=kernel_size,
            padding=padding,
            stride=stride,
            input=False,
            sde_block=sde_block,
        )
        self.sde_out_channels = self.sde_block.calculate_C_sd()

        # Two convolutions following the SDE upsampling block
        self.conv1 = ConvBlock(
            in_channels=self.sde_out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.conv2 = ConvBlock(
            in_channels=out_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )

    def forward(
        self,
        skip: torch.Tensor,
        x: torch.Tensor,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """
        Args:
            skip: Image encoder skip connection tensor [B, skip_channels, H, W]
            x: Deeper decoder feature map [B, decoder_channels, H/2, W/2]
        Returns:
            Upsampled and refined feature map [B, out_channels, H, W]
        """
        x = self.sde_block(U_enc=skip, U_dec=x)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class SDEDecoder(nn.Module):
    """
    Image-Only SDE Decoder:
    Progressively upsamples and fuses CNN image encoder features using SDEBlock
    followed by two convolutions at each stage, without geometric encoder or fusion blocks.
    """
    FEATURE_NAMES = (
        "skip_l1",
        "skip_l2",
        "skip_l3",
    )

    def __init__(
        self,
        decoder_channels: Tuple[int, ...] = (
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
        sde_block: Optional[Any] = None,
        r: Tuple[int, ...] = (
            16,
            16,
            8,
        ),
        **kwargs,
    ):
        super().__init__()

        stages = {}
        for index, feature_name in enumerate(self.FEATURE_NAMES):
            stages[feature_name] = SDEUpBlock(
                skip_channels=skip_channels[index],
                decoder_channels=decoder_channels[index],
                out_channels=decoder_channels[index + 1],
                sde_block=sde_block[index] if isinstance(sde_block, (list, tuple)) else sde_block,
                r=r[index],
            )
        self.stages = nn.ModuleDict(stages)

    def forward(self, image_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Args:
            image_features: Dictionary containing 'bottleneck', 'skip_l1', 'skip_l2', 'skip_l3'
        Returns:
            High-resolution decoded feature map [B, decoder_channels[-1], H, W]
        """
        x = image_features["bottleneck"]
        for feature_name in self.FEATURE_NAMES:
            skip = image_features[feature_name]
            x = self.stages[feature_name](skip=skip, x=x)
        return x

