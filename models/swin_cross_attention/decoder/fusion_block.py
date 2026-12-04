from typing import Optional, Tuple
import torch
from torch import nn

from models.swin_cross_attention.decoder.swin import BasicLayer


class SwinFusion(nn.Module):

    def __init__(
        self,
        dim: int,
        image_channels: int,
        geometry_channels: int,
        input_resolution: Tuple[int, int],
        appearance_channels: Optional[int] = None,
        depth: int = 2,
        num_heads: int = 4,
        window_size: int = 8,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        qk_scale=None,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        norm_layer=nn.LayerNorm,
        downsample=None,
        use_checkpoint: bool = False,
        fused_window_process: bool = False,
    ):
        super().__init__()

        self.dim = dim
        self.image_channels = image_channels
        self.input_resolution = input_resolution

        # ==================================================
        # 1. Appearance cross-attention (Optional)
        # ==================================================
        if appearance_channels is not None and appearance_channels > 0:
            self.appearance_attn = BasicLayer(
                dim=dim,
                q_dim=image_channels,
                kv_dim=appearance_channels,
                input_resolution=input_resolution,
                depth=depth,
                num_heads=num_heads,
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                qk_scale=qk_scale,
                drop=drop,
                attn_drop=attn_drop,
                drop_path=drop_path,
                norm_layer=norm_layer,
                downsample=None,
                use_checkpoint=use_checkpoint,
                fused_window_process=fused_window_process,
                residual=False,
                mlp=False,
                return_attn=False,
            )
        else:
            self.appearance_attn = None

        # ==================================================
        # 2. Geometry cross-attention
        # ==================================================
        self.geometry_attn = BasicLayer(
            dim=dim,
            q_dim=image_channels,
            kv_dim=geometry_channels,
            input_resolution=input_resolution,
            depth=depth,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop=drop,
            attn_drop=attn_drop,
            drop_path=drop_path,
            norm_layer=norm_layer,
            downsample=None,
            use_checkpoint=use_checkpoint,
            fused_window_process=fused_window_process,
            residual=False,
            mlp=False,
            return_attn=False,
        )

        # ==================================================
        # 3. Shared FFN after multimodal fusion
        # ==================================================
        self.mlp_norm = nn.LayerNorm(image_channels)

        hidden_dim = int(image_channels * mlp_ratio)

        self.ffn = nn.Sequential(
            nn.Linear(image_channels, hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(hidden_dim, image_channels),
            nn.Dropout(drop),
        )

    def forward(
        self,
        image: torch.Tensor,
        geometry_features: torch.Tensor,
        appearance_features: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, C, H, W = image.shape

        # ----------------------------------------------
        # BCHW -> B(HW)C
        # ----------------------------------------------
        q = image.flatten(2).transpose(1, 2)
        geometry = geometry_features.flatten(2).transpose(1, 2)

        # ----------------------------------------------
        # Pure cross-attention updates
        # ----------------------------------------------
        geometry_update = self.geometry_attn(q, geometry, H=H, W=W)

        if self.appearance_attn is not None and appearance_features is not None:
            appearance = appearance_features.flatten(2).transpose(1, 2)
            appearance_update = self.appearance_attn(q, appearance, H=H, W=W)
            fused = q + appearance_update + geometry_update
        else:
            fused = q + geometry_update

        # ----------------------------------------------
        # Shared transformer FFN
        # ----------------------------------------------
        fused = fused + self.ffn(self.mlp_norm(fused))

        # ----------------------------------------------
        # B(HW)C -> BCHW
        # ----------------------------------------------
        return fused.transpose(1, 2).reshape(B, C, H, W)
