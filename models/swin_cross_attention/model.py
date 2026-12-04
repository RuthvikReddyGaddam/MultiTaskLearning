# models/swin_cross_attention/model.py
"""
Swin Cross-Attention Model:
Combines SDE Image Encoder, PointGrad Geometric Encoder, Swin Cross-Attention Decoder,
and Dynamic Prediction Heads (supporting Binary, 3-Class J, 4-Class J, Flow, and Phenotypes).
"""

from typing import Optional, Tuple, Dict, Any
import torch
import torch.nn as nn

from models.encoders.image_encoder import ImageEncoder
from models.encoders.geometric_encoder import GeometricEncoder
from models.swin_cross_attention.decoder.decoder import Decoder as SwinDecoder
from models.heads.prediction_head import PredictionHead, FlowHead

class Model(nn.Module):
    """
    Model with Swin Cross-Attention Multimodal Decoder and Dynamic Prediction Heads.
    Integrates SDE image feature extraction, PointGrad geometric encoder,
    Swin Cross-Attention multimodal fusion decoder, and dynamic prediction heads:
      - 4-class J-regularized segmentation ('4class_j')
      - 3-class J-regularized segmentation ('3class_j')
      - 2D gradient flow regression ('flow')
      - Binary segmentation ('binary')
      - 5-class Phenotype classification
    """

    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels: Tuple[int, ...] = (64, 128, 128, 256),
        decoder_channels: Tuple[int, ...] = (256, 128, 128, 64),
        skip_channels: Tuple[int, ...] = (128, 128, 64),
        geometric_in_channels: int = 3,
        geometric_encoder_channels: Optional[Tuple[int, ...]] = None,
        image_sde_r: int = 3,
        # Swin decoder parameters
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
        r: Tuple[int, ...] = (16, 16, 8),
        patch_size: int = 512,
        input_resolutions: Optional[Tuple[Tuple[int, int], ...]] = None,
        appearance_channels: Optional[int] = None,
        # Prediction heads
        approach: str = "4class_j",
        num_gland_classes: Optional[int] = None,
        num_cell_classes: Optional[int] = None,
        num_classification_classes: int = 5,
        predict_flow: Optional[bool] = None,
        multitask: bool = True,
        classification: bool = True,
        num_classes: Optional[int] = None,
        
        sde_block=(
            "SE_only",
            "Full",
            "Full"
        ),
        bottleneck_kernel=1,
        **kwargs,
    ):
        super().__init__()

        if geometric_encoder_channels is None:
            geometric_encoder_channels = encoder_channels

        self.multitask = multitask
        self.approach = approach
        self.classification = classification
        self.num_classification_classes = num_classification_classes
        self.patch_size = patch_size
        self.bottleneck_kernel = bottleneck_kernel

        # Resolve effective segmentation classes based on approach if not explicitly provided
        if num_classes is not None:
            effective_num_classes = num_classes
        elif self.approach in ("4class_j", "4class", "4_class_j", "4_class"):
            effective_num_classes = 4
        elif self.approach in ("3class_j", "3class", "3_class_j", "3_class"):
            effective_num_classes = 3
        elif self.approach in ("binary", "single", "single_channel", "flow", "hovernet"):
            effective_num_classes = 1
        else:
            effective_num_classes = 4

        self.num_classes = effective_num_classes

        # =====================================================
        # 1. IMAGE ENCODER (Depthwise SDE Block)
        # =====================================================
        self.image_encoder = ImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=image_sde_r,
            bottleneck_kernel=bottleneck_kernel,
            sde_block=kwargs.get("image_sde_block", kwargs.get("encoder_sde_block", "Full")),
            sd_conv_type=kwargs.get("image_sd_conv_type", kwargs.get("sd_conv_type", kwargs.get("conv_type", "learned"))),
        )

        # =====================================================
        # 2. GEOMETRIC ENCODER (PointGrad Convolutions)
        # =====================================================
        self.geometric_encoder = GeometricEncoder(
            in_channels=geometric_in_channels,
            out_channels=geometric_encoder_channels,
        )

        # =====================================================
        # 3. SWIN CROSS-ATTENTION DECODER
        # =====================================================
        self.decoder = SwinDecoder(
            channels=decoder_channels,
            skip_channels=skip_channels,
            geometry_channels=(
                geometric_encoder_channels[3],
                geometric_encoder_channels[2],
                geometric_encoder_channels[1],
                geometric_encoder_channels[0],
            ),
            input_resolutions=input_resolutions,
            patch_size=patch_size,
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
            r=r,
            sde_block=sde_block,
        )


        self.pred = PredictionHead(in_channels=encoder_channels[0], num_classes=self.num_classes, kernel_size=1)

        self.predict_flow = bool(predict_flow or self.approach in ("flow", "hovernet"))
        if self.predict_flow:
            self.flow_head = FlowHead(in_channels=encoder_channels[0], num_classes=2)
        else:
            self.flow_head = None

        if classification:
            self.classification_head = PredictionHead(in_channels=encoder_channels[0], num_classes=num_classification_classes, kernel_size=1)


    def forward(
        self,
        x: torch.Tensor,
        task: Optional[str] = None,
        task_ids: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        if x.ndim != 4:
            raise ValueError(f"Input must have shape [B, C, H, W], but received {x.shape}.")

        # 1. Feature extraction
        image_features = self.image_encoder(x)
        geometric_features = self.geometric_encoder(x)

        # 2. Swin Cross-Attention Decoder fusion
        decoder_features = self.decoder(
            image_features=image_features,
            geometry_features=geometric_features,
        )

        seg_map = self.pred(decoder_features)
        flow_map = self.flow_head(decoder_features) if self.flow_head is not None else None
        classification_map = self.classification_head(decoder_features) if self.classification else None

        if kwargs.get("return_dict", False):
            out_dict = {"seg": seg_map, "logits": seg_map}
            if flow_map is not None:
                out_dict["flow"] = flow_map
            if classification_map is not None:
                out_dict["classification"] = classification_map
            if task:
                out_dict[f"{task}_seg"] = seg_map
                if flow_map is not None:
                    out_dict[f"{task}_flow"] = flow_map
                if classification_map is not None:
                    out_dict[f"{task}_class"] = classification_map
            return out_dict
        
        returns = [seg_map]
        if flow_map is not None:
            returns.append(flow_map)
        if classification_map is not None:
            returns.append(classification_map)

        if len(returns) > 1:
            return tuple(returns)
        return seg_map


__all__ = ["Model"]

