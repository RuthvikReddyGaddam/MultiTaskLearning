from typing import Optional
import torch
from torch import nn

from models.encoders.image_encoder import ImageEncoder
from models.encoders.edgemap_encoder import EdgeMapEncoder
from models.encoders.geometric_encoder import GeometricEncoder
from models.concat_downsample_attention.decoder.trimodal_decoder import TriModalDecoder
from models.heads.prediction_head import (
    PredictionHead,
    FlowHead,
)


class ModelEdgeMapGeometric(nn.Module):
    """
    Tri-Modal MultiTask SDENet EdgeMap + Geometric Model.
    Integrates:
      1. SDE ImageEncoder
      2. EdgeMapEncoder (Color Structure Tensor edges)
      3. GeometricEncoder (PointGrad convolutions)
      4. TriModalDecoder (joint [image | edge | geometry] multimodal attention fusion)
      5. Dynamic multi-task prediction heads:
         - 4-class J-regularized segmentation ('4class_j')
         - 3-class J-regularized segmentation ('3class_j')
         - 2D gradient flow regression ('flow')
         - Binary segmentation ('binary')
    """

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
            "Full",
        ),
        r=(
            16,
            16,
            8,
        ),
        pooled_sizes=(
            (32, 32),  # Bottleneck
            (64, 64),  # skip_l1
            (64, 64),  # skip_l2
            (64, 64),  # skip_l3
        ),
        dropout: float = 0.0,
        image_sde_r: int = 3,
        edgemap_in_channels: int = 3,
        edgemap_encoder_channels=None,
        geometric_in_channels: int = 3,
        geometric_encoder_channels=None,
        approach: str = "4class_j",
        num_gland_classes: Optional[int] = None,
        num_cell_classes: Optional[int] = None,
        num_classification_classes: int = 5,
        predict_flow: Optional[bool] = None,
        multitask: bool = True,
        classification: bool = True,
        num_classes: Optional[int] = None,
        bottleneck_kernel: int = 1,
        **kwargs,
    ):
        super().__init__()

        if edgemap_encoder_channels is None:
            edgemap_encoder_channels = kwargs.get("edge_encoder_channels", encoder_channels)
        if "edge_in_channels" in kwargs and edgemap_in_channels == 3:
            edgemap_in_channels = kwargs["edge_in_channels"]
        if geometric_encoder_channels is None:
            geometric_encoder_channels = encoder_channels

        self.multitask = multitask
        self.approach = approach
        self.classification = classification
        self.num_classification_classes = num_classification_classes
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
        # 2. EDGEMAP ENCODER (Color Structure Tensor Edges)
        # =====================================================
        self.edgemap_encoder = EdgeMapEncoder(
            in_channels=edgemap_in_channels,
            out_channels=edgemap_encoder_channels,
        )

        # =====================================================
        # 3. GEOMETRIC ENCODER (PointGrad Convolutions)
        # =====================================================
        self.geometric_encoder = GeometricEncoder(
            in_channels=geometric_in_channels,
            out_channels=geometric_encoder_channels,
        )

        # =====================================================
        # 4. DECODER (Tri-Modal Attention Fusion)
        # =====================================================
        self.decoder = TriModalDecoder(
            num_heads=num_heads,
            channels=decoder_channels,
            skip_channels=skip_channels,
            edge_channels=(
                edgemap_encoder_channels[3],
                edgemap_encoder_channels[2],
                edgemap_encoder_channels[1],
                edgemap_encoder_channels[0],
            ),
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

        head_in_channels = decoder_channels[-1]
        self.pred = PredictionHead(in_channels=head_in_channels, num_classes=self.num_classes, kernel_size=1)

        self.predict_flow = bool(predict_flow or self.approach in ("flow", "hovernet"))
        if self.predict_flow:
            self.flow_head = FlowHead(in_channels=head_in_channels, num_classes=2)
        else:
            self.flow_head = None

        if classification:
            self.classification_head = PredictionHead(
                in_channels=head_in_channels,
                num_classes=num_classification_classes,
                kernel_size=1,
            )
        else:
            self.classification_head = None

    def forward(
        self,
        x: torch.Tensor,
        task: Optional[str] = None,
        task_ids: Optional[torch.Tensor] = None,
        return_dict: bool = False,
    ):
        if x.ndim != 4:
            raise ValueError(
                "Input must have shape [B, C, H, W], "
                f"but received {x.shape}."
            )

        # 1. Feature extraction
        image_features = self.image_encoder(x)
        edge_features = self.edgemap_encoder(x)
        geometric_features = self.geometric_encoder(x)

        # 2. Tri-modal decoder fusion
        decoder_features = self.decoder(
            image_features=image_features,
            edge_features=edge_features,
            geometry_features=geometric_features,
        )

        seg_map = self.pred(decoder_features)
        flow_map = self.flow_head(decoder_features) if self.flow_head is not None else None
        classification_map = self.classification_head(decoder_features) if self.classification_head is not None else None

        if return_dict:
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


# Class alias
Model = ModelEdgeMapGeometric
