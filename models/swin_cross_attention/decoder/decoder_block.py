from typing import Optional, Tuple
import torch
import torch.nn as nn

from models.encoders.sde_block.SDEBlock import SDEBlock
from models.encoders.image_encoder import ConvBlock
from models.swin_cross_attention.decoder.fusion_block import SwinFusion


class UpBlock(nn.Module):
    def __init__(
        self,
        skip_channels: int,
        decoder_channels: int,
        out_channels: int,
        r: int,
        k_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()

        self.sde_block = SDEBlock(
            in_channels=skip_channels,
            dec_in_channels=decoder_channels,
            r=r,
            k_size=k_size,
            padding=padding,
            stride=stride,
            input=False,
        )

        self.sde_block_out_channels = self.sde_block.calculate_C_sd()

        self.conv_block = nn.Sequential(
            ConvBlock(
                in_channels=self.sde_block_out_channels,
                out_channels=out_channels,
                kernel_size=k_size,
                stride=stride,
                padding=padding,
            ),
            ConvBlock(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=k_size,
                stride=stride,
                padding=padding,
            ),
        )

    def forward(
        self,
        image: torch.Tensor,
        x: torch.Tensor,
        indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.sde_block(image, x, indices=indices)
        x = self.conv_block(x)
        return x


class DecoderBlock(nn.Module):
    def __init__(
        self,
        skip_channels: int,
        decoder_channels: int,
        out_channels: int,
        r: int,
        geometry_channels: int = 128,
        input_resolution: Tuple[int, int] = (64, 64),
        appearance_channels: Optional[int] = None,
        dim: int = 128,
        depth: int = 2,
        num_heads: int = 4,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale=None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        use_checkpoint: bool = False,
        fused_window_process: bool = False,
        k_size: int = 3,
        stride: int = 1,
        padding: int = 1,
    ):
        super().__init__()

        self.upblock = UpBlock(
            skip_channels=skip_channels,
            decoder_channels=decoder_channels,
            out_channels=out_channels,
            r=r,
            k_size=k_size,
            stride=stride,
            padding=padding,
        )

        self.fusion_block = SwinFusion(
            dim=dim,
            image_channels=out_channels,
            geometry_channels=geometry_channels,
            input_resolution=input_resolution,
            appearance_channels=appearance_channels,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            use_checkpoint=use_checkpoint,
            fused_window_process=fused_window_process,
        )

    def forward(
        self,
        x: torch.Tensor,
        image: torch.Tensor,
        geometry_features: torch.Tensor,
        appearance_features: Optional[torch.Tensor] = None,
        indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = self.upblock(image=image, x=x, indices=indices)
        x = self.fusion_block(
            image=x,
            geometry_features=geometry_features,
            appearance_features=appearance_features,
        )
        return x
