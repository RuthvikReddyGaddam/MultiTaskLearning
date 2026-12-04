from typing import Optional, Union, Tuple, Dict, Any
import torch
from torch import nn

from models.encoders.image_encoder import ImageEncoder
from models.sde_conv_decoder.decoder import SDEDecoder
from models.heads.prediction_head import (
    PredictionHead,
    FlowHead,
    HVPredictionHead,
    JRegPredictionHead,
    MultiTaskPredictionHead,
)


class Model(nn.Module):
    """
    Image-Only SDE Architecture with SDE Upsampling and Two Convolutions.
    Completely eliminates the PointGrad geometric encoder and multimodal attention fusion blocks.
    
    Structure:
      1. Image Encoder: SDE-based convolutional encoder producing hierarchical skip features
         ('skip_l3', 'skip_l2', 'skip_l1') and 'bottleneck'.
      2. SDE Decoder: Progressively upsamples deeper features using SDEBlock and refines
         them with two consecutive ConvBlocks per stage.
      3. Dynamic Prediction Heads: Identical head structure across all training methodologies:
         - 'binary': Single-channel foreground segmentation (1 class)
         - '3class_j': 3-class J-regularized segmentation (Background, Interior, Touching)
         - '4class_j': 4-class J-regularized segmentation (Background, Interior, Touching, Gap)
         - 'flow': 2D gradient flow vector regression (2 channels)
         - 'phenotype': 4-class/binary segmentation + 5-class cell phenotype classification
         - 'multitask': Multi-task prediction routing across datasets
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
        image_sde_r: int = 3,
        bottleneck_kernel: int = 1,
        approach: str = "4class_j",
        num_classes: Optional[int] = None,
        num_gland_classes: Optional[int] = None,
        num_cell_classes: Optional[int] = None,
        num_classification_classes: int = 5,
        predict_flow: Optional[bool] = None,
        multitask: bool = False,
        classification: bool = False,
        **kwargs,
    ):
        super().__init__()

        self.approach = approach
        self.multitask = multitask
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

        # -----------------------------------------------------------------
        # 1. IMAGE-ONLY ENCODER (Depthwise SDE Block + ResNet Conv Stages)
        # -----------------------------------------------------------------
        self.image_encoder = ImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=image_sde_r,
            bottleneck_kernel=bottleneck_kernel,
            sde_block=kwargs.get("image_sde_block", kwargs.get("encoder_sde_block", "Full")),
            sd_conv_type=kwargs.get("image_sd_conv_type", kwargs.get("sd_conv_type", kwargs.get("conv_type", "learned"))),
        )

        # -----------------------------------------------------------------
        # 2. SDE DECODER (SDE Upsample + 2 Convolutions per Stage)
        # -----------------------------------------------------------------
        self.decoder = SDEDecoder(
            decoder_channels=decoder_channels,
            skip_channels=skip_channels,
            sde_block=sde_block,
            r=r,
        )

        # -----------------------------------------------------------------
        # 3. PREDICTION HEADS (Consistent across all training approaches)
        # -----------------------------------------------------------------
        head_in_channels = decoder_channels[-1]

        self.pred = PredictionHead(in_channels=head_in_channels, num_classes=self.num_classes, kernel_size=1)

        self.predict_flow = bool(predict_flow or self.approach in ("flow", "hovernet"))
        if self.predict_flow:
            self.flow_head = FlowHead(in_channels=head_in_channels, num_classes=2)
        else:
            self.flow_head = None

        if self.classification:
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
                f"Input must have shape [B, C, H, W], but received {x.shape}."
            )

        # 1. Feature extraction using only ImageEncoder
        image_features = self.image_encoder(x)

        # 2. Decoding using SDE UpBlock and 2 Convolutions
        decoder_features = self.decoder(image_features)

        # 3. Prediction Head forward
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

