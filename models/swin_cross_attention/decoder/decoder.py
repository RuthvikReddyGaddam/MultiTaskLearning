from typing import Dict, Tuple, Optional
import torch
import torch.nn as nn

from models.swin_cross_attention.decoder.fusion_block import SwinFusion
from models.swin_cross_attention.decoder.decoder_block import DecoderBlock


class Decoder(nn.Module):
    FEATURE_NAMES = (
        "skip_l1",
        "skip_l2",
        "skip_l3",
    )

    def __init__(
        self,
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
        geometry_channels: Tuple[int, ...] = (
            256,
            128,
            128,
            64,
        ),
        input_resolutions: Optional[Tuple[Tuple[int, int], ...]] = None,
        patch_size: int = 512,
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
        r: Tuple[int, ...] = (
            16,
            16,
            8,
        ),
        **kwargs,
    ):
        super().__init__()
        self.dim = dim

        if input_resolutions is None:
            input_resolutions = (
                (max(window_size, patch_size // 8), max(window_size, patch_size // 8)),
                (max(window_size, patch_size // 4), max(window_size, patch_size // 4)),
                (max(window_size, patch_size // 2), max(window_size, patch_size // 2)),
                (max(window_size, patch_size), max(window_size, patch_size)),
            )

        # 1. Bottleneck Swin Fusion
        self.bottleneck_fusion = SwinFusion(
            dim=dim,
            image_channels=channels[0],
            geometry_channels=geometry_channels[0],
            input_resolution=input_resolutions[0],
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

        # 2. Decoder Stages
        decoder_blocks = {}
        for index, feature_name in enumerate(self.FEATURE_NAMES):
            decoder_blocks[feature_name] = DecoderBlock(
                skip_channels=skip_channels[index],
                decoder_channels=channels[index],
                out_channels=channels[index + 1],
                r=r[index],
                geometry_channels=geometry_channels[index + 1],
                input_resolution=input_resolutions[index + 1],
                appearance_channels=appearance_channels,
                dim=dim,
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
                k_size=3,
                stride=1,
                padding=1,
            )

        self.decoder_blocks = nn.ModuleDict(decoder_blocks)

    def forward(
        self,
        image_features: Dict[str, torch.Tensor],
        geometry_features: Dict[str, torch.Tensor],
        appearance_features: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        pool_indices = image_features.get("pool_indices", {})
        app_bn = appearance_features["bottleneck"] if appearance_features is not None else None
        x = self.bottleneck_fusion(
            image=image_features["bottleneck"],
            geometry_features=geometry_features["bottleneck"],
            appearance_features=app_bn,
        )

        for feature_name in self.FEATURE_NAMES:
            app_feat = appearance_features[feature_name] if appearance_features is not None else None
            indices = pool_indices.get(feature_name, None) if isinstance(pool_indices, dict) else None
            x = self.decoder_blocks[feature_name](
                x=x,
                image=image_features[feature_name],
                geometry_features=geometry_features[feature_name],
                appearance_features=app_feat,
                indices=indices,
            )

        return x
