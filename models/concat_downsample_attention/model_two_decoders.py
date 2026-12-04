# models/concat_downsample_attention/model_two_decoders.py
"""
Multi-Task Dual-Decoder SDENet Architectures for GLaS and MoNuSAC.

Architecture Concept:
  - Shared Encoders extracting multi-scale representations across the full batch.
  - Exactly Two Decoupled Decoders:
      1. gland_decoder: Dedicated decoder for GLaS gland segmentation.
      2. monusac_decoder: Dedicated single decoder for MoNuSAC that simultaneously produces:
           - Nuclear Segmentation (binary or multiclass) via monusac_seg_head
           - Cell Phenotype Classification (5-class) via monusac_class_head
  - Supports all encoder combinations:
      1. Image + Geometric + EdgeMap (Tri-Modal) -> ModelEdgeMapGeometricTwoDecoders
      2. Image + Geometric -> ModelGeometricTwoDecoders
      3. Image + EdgeMap -> ModelEdgeMapTwoDecoders
      4. Image Only -> ModelImageOnlyTwoDecoders (SDEConvDecoder-based)
"""

from typing import Optional, Union, Tuple, Dict, Any
import torch
from torch import nn

from models.encoders.image_encoder import ImageEncoder
from models.encoders.edgemap_encoder import EdgeMapEncoder
from models.encoders.geometric_encoder import GeometricEncoder
from models.concat_downsample_attention.decoder.decoder import Decoder
from models.concat_downsample_attention.decoder.trimodal_decoder import TriModalDecoder
from models.sde_conv_decoder.decoder import SDEDecoder
from models.heads.prediction_head import PredictionHead


def _slice_features(feat_dict: Dict[str, Any], idxs: torch.Tensor) -> Dict[str, Any]:
    """Helper to slice multi-scale feature maps for only the relevant task patches."""
    res = {}
    for k, v in feat_dict.items():
        if isinstance(v, dict):
            res[k] = {sub_k: sub_v[idxs] for sub_k, sub_v in v.items()}
        elif isinstance(v, torch.Tensor):
            res[k] = v[idxs]
        else:
            res[k] = v
    return res


# ==============================================================================
# 1. Tri-Modal: Image + Geometric + EdgeMap (Two Decoders)
# ==============================================================================
class ModelEdgeMapGeometricTwoDecoders(nn.Module):
    """
    Tri-Modal Multi-Task Network with Exactly Two Decoupled TriModalDecoders:
      - gland_decoder:   GLaS gland binary segmentation (1 class)
      - monusac_decoder: MoNuSAC dual-head decoder producing:
                           * monusac_seg_head:   cell nuclei segmentation (1 class)
                           * monusac_class_head: 5-class cell phenotype classification (5 classes)
    """
    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels=(64, 128, 128, 256),
        decoder_channels=(256, 128, 128, 64),
        skip_channels=(128, 128, 64),
        embed_dim: int = 128,
        num_heads: int = 4,
        sde_block=("SE_only", "Full", "Full"),
        r=(16, 16, 8),
        pooled_sizes=((32, 32), (64, 64), (64, 64), (64, 64)),
        dropout: float = 0.0,
        image_sde_r: int = 3,
        edgemap_in_channels: int = 3,
        edgemap_encoder_channels=None,
        geometric_in_channels: int = 3,
        geometric_encoder_channels=None,
        approach: str = "binary",
        num_gland_classes: int = 1,
        num_cell_classes: int = 1,
        num_classification_classes: int = 5,
        multitask: bool = True,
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
        self.num_gland_classes = num_gland_classes
        self.num_cell_classes = num_cell_classes
        self.num_classification_classes = num_classification_classes
        self.bottleneck_kernel = bottleneck_kernel

        # 1. Three Shared Encoders
        self.image_encoder = ImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=image_sde_r,
            bottleneck_kernel=bottleneck_kernel,
            sde_block=kwargs.get("image_sde_block", kwargs.get("encoder_sde_block", "Full")),
            sd_conv_type=kwargs.get("image_sd_conv_type", kwargs.get("sd_conv_type", kwargs.get("conv_type", "learned"))),
        )

        self.edgemap_encoder = EdgeMapEncoder(
            in_channels=edgemap_in_channels,
            out_channels=edgemap_encoder_channels,
        )

        self.geometric_encoder = GeometricEncoder(
            in_channels=geometric_in_channels,
            out_channels=geometric_encoder_channels,
        )

        # 2. Exactly Two Decoupled TriModal Decoders
        edge_channels = (
            edgemap_encoder_channels[3],
            edgemap_encoder_channels[2],
            edgemap_encoder_channels[1],
            edgemap_encoder_channels[0],
        )
        geometry_channels = (
            geometric_encoder_channels[3],
            geometric_encoder_channels[2],
            geometric_encoder_channels[1],
            geometric_encoder_channels[0],
        )

        # Decoder 1: GLaS gland segmentation
        self.gland_decoder = TriModalDecoder(
            num_heads=num_heads,
            channels=decoder_channels,
            skip_channels=skip_channels,
            edge_channels=edge_channels,
            geometry_channels=geometry_channels,
            embed_dim=embed_dim,
            sde_block=sde_block,
            r=r,
            pooled_sizes=pooled_sizes,
            dropout=dropout,
        )

        # Decoder 2: MoNuSAC joint segmentation and classification decoder
        self.monusac_decoder = TriModalDecoder(
            num_heads=num_heads,
            channels=decoder_channels,
            skip_channels=skip_channels,
            edge_channels=edge_channels,
            geometry_channels=geometry_channels,
            embed_dim=embed_dim,
            sde_block=sde_block,
            r=r,
            pooled_sizes=pooled_sizes,
            dropout=dropout,
        )

        # Backward compatibility aliases
        self.cell_seg_decoder = self.monusac_decoder
        self.cell_class_decoder = self.monusac_decoder

        # 3. Prediction Heads
        head_in_channels = decoder_channels[-1]

        self.gland_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_gland_classes,
            kernel_size=1,
        )

        self.cell_seg_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_cell_classes,
            kernel_size=1,
        )
        self.monusac_seg_head = self.cell_seg_head

        self.cell_class_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_classification_classes,
            kernel_size=1,
        )
        self.monusac_class_head = self.cell_class_head

    def forward(
        self,
        x: torch.Tensor,
        task: Optional[str] = None,
        task_ids: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Input must have shape [B, C, H, W], but received {x.shape}.")

        # 1. Feature extraction
        image_features = self.image_encoder(x)
        edge_features = self.edgemap_encoder(x)
        geometric_features = self.geometric_encoder(x)

        # 2. Single-task evaluation mode
        if task is not None and task_ids is None:
            if task in ("glas", "gland"):
                feat_gland = self.gland_decoder(image_features, edge_features, geometric_features)
                pred_gland = self.gland_head(feat_gland)
                return {
                    "gland_seg": pred_gland,
                    "glas_seg": pred_gland,
                    "segmentation": pred_gland,
                }
            elif task in ("monusac", "cell", "monuseg"):
                feat_monusac = self.monusac_decoder(image_features, edge_features, geometric_features)
                pred_seg = self.cell_seg_head(feat_monusac)
                pred_class = self.cell_class_head(feat_monusac)
                return {
                    "cell_seg": pred_seg,
                    "monusac_seg": pred_seg,
                    "monuseg_seg": pred_seg,
                    "segmentation": pred_seg,
                    "cell_class": pred_class,
                    "monusac_class": pred_class,
                    "classification": pred_class,
                }

        # 3. Dense evaluation mode (when eval or task_ids is None)
        if not self.training or task_ids is None:
            feat_gland = self.gland_decoder(image_features, edge_features, geometric_features)
            feat_monusac = self.monusac_decoder(image_features, edge_features, geometric_features)

            raw_gland = self.gland_head(feat_gland)
            raw_cell_seg = self.cell_seg_head(feat_monusac)
            raw_cell_class = self.cell_class_head(feat_monusac)

            return {
                "gland_seg": raw_gland,
                "glas_seg": raw_gland,
                "cell_seg": raw_cell_seg,
                "monuseg_seg": raw_cell_seg,
                "monusac_seg": raw_cell_seg,
                "cell_class": raw_cell_class,
                "monusac_class": raw_cell_class,
                "segmentation": raw_cell_seg,
                "classification": raw_cell_class,
            }

        # 4. Sliced multi-task training mode
        is_gland_idx = (task_ids == 0).nonzero(as_tuple=True)[0]
        is_monusac_idx = (task_ids == 2).nonzero(as_tuple=True)[0]
        # In case monuseg (task_id == 1) is present
        is_cell_idx = ((task_ids == 1) | (task_ids == 2)).nonzero(as_tuple=True)[0]

        outputs: Dict[str, torch.Tensor] = {}

        # GLaS branch
        if len(is_gland_idx) > 0:
            feat_gland = self.gland_decoder(
                _slice_features(image_features, is_gland_idx),
                _slice_features(edge_features, is_gland_idx),
                _slice_features(geometric_features, is_gland_idx),
            )
            pred_gland = self.gland_head(feat_gland)
            outputs["gland_seg"] = pred_gland
            outputs["glas_seg"] = pred_gland

        # MoNuSAC / Cell branch: single decoder computes both seg and class
        target_cell_idx = is_monusac_idx if len(is_cell_idx) == len(is_monusac_idx) else is_cell_idx
        if len(target_cell_idx) > 0:
            feat_cell = self.monusac_decoder(
                _slice_features(image_features, target_cell_idx),
                _slice_features(edge_features, target_cell_idx),
                _slice_features(geometric_features, target_cell_idx),
            )
            pred_seg = self.cell_seg_head(feat_cell)
            pred_cls = self.cell_class_head(feat_cell)

            outputs["cell_seg"] = pred_seg
            outputs["segmentation"] = pred_seg

            cell_task_ids = task_ids[target_cell_idx]
            sub_monuseg = (cell_task_ids == 1)
            sub_monusac = (cell_task_ids == 2)
            if sub_monuseg.any():
                outputs["monuseg_seg"] = pred_seg[sub_monuseg]
            if sub_monusac.any():
                outputs["monusac_seg"] = pred_seg[sub_monusac]
                outputs["cell_class"] = pred_cls[sub_monusac]
                outputs["monusac_class"] = pred_cls[sub_monusac]
                outputs["classification"] = pred_cls[sub_monusac]
            else:
                outputs["cell_class"] = pred_cls
                outputs["monusac_class"] = pred_cls
                outputs["classification"] = pred_cls

        return outputs


# ==============================================================================
# 2. Image + Geometric (Two Decoders)
# ==============================================================================
class ModelGeometricTwoDecoders(nn.Module):
    """
    Dual-Modal (Image + Geometric PointGrad) Multi-Task Network with Exactly Two Decoders:
      - gland_decoder:   GLaS gland binary segmentation
      - monusac_decoder: MoNuSAC joint segmentation and 5-class classification decoder
    """
    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels=(64, 128, 128, 256),
        decoder_channels=(256, 128, 128, 64),
        skip_channels=(128, 128, 64),
        embed_dim: int = 128,
        num_heads: int = 4,
        sde_block=("SE_only", "Full", "Full"),
        r=(16, 16, 8),
        pooled_sizes=((32, 32), (64, 64), (64, 64), (64, 64)),
        dropout: float = 0.0,
        image_sde_r: int = 3,
        geometric_in_channels: int = 3,
        geometric_encoder_channels=None,
        approach: str = "binary",
        num_gland_classes: int = 1,
        num_cell_classes: int = 1,
        num_classification_classes: int = 5,
        multitask: bool = True,
        bottleneck_kernel: int = 1,
        **kwargs,
    ):
        super().__init__()

        if geometric_encoder_channels is None:
            geometric_encoder_channels = encoder_channels

        self.multitask = multitask
        self.approach = approach
        self.num_gland_classes = num_gland_classes
        self.num_cell_classes = num_cell_classes
        self.num_classification_classes = num_classification_classes
        self.bottleneck_kernel = bottleneck_kernel

        # Shared Encoders
        self.image_encoder = ImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=image_sde_r,
            bottleneck_kernel=bottleneck_kernel,
            sde_block=kwargs.get("image_sde_block", kwargs.get("encoder_sde_block", "Full")),
            sd_conv_type=kwargs.get("image_sd_conv_type", kwargs.get("sd_conv_type", kwargs.get("conv_type", "learned"))),
        )

        self.geometric_encoder = GeometricEncoder(
            in_channels=geometric_in_channels,
            out_channels=geometric_encoder_channels,
        )

        geometry_channels = (
            geometric_encoder_channels[3],
            geometric_encoder_channels[2],
            geometric_encoder_channels[1],
            geometric_encoder_channels[0],
        )

        # Decoder 1: GLaS gland segmentation
        self.gland_decoder = Decoder(
            num_heads=num_heads,
            channels=decoder_channels,
            skip_channels=skip_channels,
            geometry_channels=geometry_channels,
            embed_dim=embed_dim,
            sde_block=sde_block,
            r=r,
            pooled_sizes=pooled_sizes,
            dropout=dropout,
        )

        # Decoder 2: MoNuSAC joint segmentation and classification decoder
        self.monusac_decoder = Decoder(
            num_heads=num_heads,
            channels=decoder_channels,
            skip_channels=skip_channels,
            geometry_channels=geometry_channels,
            embed_dim=embed_dim,
            sde_block=sde_block,
            r=r,
            pooled_sizes=pooled_sizes,
            dropout=dropout,
        )

        self.cell_seg_decoder = self.monusac_decoder
        self.cell_class_decoder = self.monusac_decoder

        # Prediction Heads
        head_in_channels = decoder_channels[-1]

        self.gland_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_gland_classes,
            kernel_size=1,
        )

        self.cell_seg_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_cell_classes,
            kernel_size=1,
        )
        self.monusac_seg_head = self.cell_seg_head

        self.cell_class_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_classification_classes,
            kernel_size=1,
        )
        self.monusac_class_head = self.cell_class_head

    def forward(
        self,
        x: torch.Tensor,
        task: Optional[str] = None,
        task_ids: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Input must have shape [B, C, H, W], but received {x.shape}.")

        image_features = self.image_encoder(x)
        geometric_features = self.geometric_encoder(x)

        if task is not None and task_ids is None:
            if task in ("glas", "gland"):
                feat = self.gland_decoder(image_features, geometric_features)
                pred = self.gland_head(feat)
                return {"gland_seg": pred, "glas_seg": pred, "segmentation": pred}
            elif task in ("monusac", "cell", "monuseg"):
                feat = self.monusac_decoder(image_features, geometric_features)
                p_seg = self.cell_seg_head(feat)
                p_cls = self.cell_class_head(feat)
                return {
                    "cell_seg": p_seg,
                    "monusac_seg": p_seg,
                    "monuseg_seg": p_seg,
                    "segmentation": p_seg,
                    "cell_class": p_cls,
                    "monusac_class": p_cls,
                    "classification": p_cls,
                }

        if not self.training or task_ids is None:
            feat_gland = self.gland_decoder(image_features, geometric_features)
            feat_monusac = self.monusac_decoder(image_features, geometric_features)

            raw_gland = self.gland_head(feat_gland)
            raw_cell_seg = self.cell_seg_head(feat_monusac)
            raw_cell_class = self.cell_class_head(feat_monusac)

            return {
                "gland_seg": raw_gland,
                "glas_seg": raw_gland,
                "cell_seg": raw_cell_seg,
                "monuseg_seg": raw_cell_seg,
                "monusac_seg": raw_cell_seg,
                "cell_class": raw_cell_class,
                "monusac_class": raw_cell_class,
                "segmentation": raw_cell_seg,
                "classification": raw_cell_class,
            }

        is_gland_idx = (task_ids == 0).nonzero(as_tuple=True)[0]
        is_monusac_idx = (task_ids == 2).nonzero(as_tuple=True)[0]
        is_cell_idx = ((task_ids == 1) | (task_ids == 2)).nonzero(as_tuple=True)[0]

        outputs: Dict[str, torch.Tensor] = {}

        if len(is_gland_idx) > 0:
            feat_gland = self.gland_decoder(
                _slice_features(image_features, is_gland_idx),
                _slice_features(geometric_features, is_gland_idx),
            )
            pred_gland = self.gland_head(feat_gland)
            outputs["gland_seg"] = pred_gland
            outputs["glas_seg"] = pred_gland

        target_cell_idx = is_monusac_idx if len(is_cell_idx) == len(is_monusac_idx) else is_cell_idx
        if len(target_cell_idx) > 0:
            feat_cell = self.monusac_decoder(
                _slice_features(image_features, target_cell_idx),
                _slice_features(geometric_features, target_cell_idx),
            )
            pred_seg = self.cell_seg_head(feat_cell)
            pred_cls = self.cell_class_head(feat_cell)

            outputs["cell_seg"] = pred_seg
            outputs["segmentation"] = pred_seg

            cell_task_ids = task_ids[target_cell_idx]
            sub_monuseg = (cell_task_ids == 1)
            sub_monusac = (cell_task_ids == 2)
            if sub_monuseg.any():
                outputs["monuseg_seg"] = pred_seg[sub_monuseg]
            if sub_monusac.any():
                outputs["monusac_seg"] = pred_seg[sub_monusac]
                outputs["cell_class"] = pred_cls[sub_monusac]
                outputs["monusac_class"] = pred_cls[sub_monusac]
                outputs["classification"] = pred_cls[sub_monusac]
            else:
                outputs["cell_class"] = pred_cls
                outputs["monusac_class"] = pred_cls
                outputs["classification"] = pred_cls

        return outputs


# ==============================================================================
# 3. Image + EdgeMap (Two Decoders)
# ==============================================================================
class ModelEdgeMapTwoDecoders(nn.Module):
    """
    Dual-Modal (Image + EdgeMap CST) Multi-Task Network with Exactly Two Decoders:
      - gland_decoder:   GLaS gland binary segmentation
      - monusac_decoder: MoNuSAC joint segmentation and 5-class classification decoder
    """
    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels=(64, 128, 128, 256),
        decoder_channels=(256, 128, 128, 64),
        skip_channels=(128, 128, 64),
        embed_dim: int = 128,
        num_heads: int = 4,
        sde_block=("SE_only", "Full", "Full"),
        r=(16, 16, 8),
        pooled_sizes=((32, 32), (64, 64), (64, 64), (64, 64)),
        dropout: float = 0.0,
        image_sde_r: int = 3,
        edgemap_in_channels: int = 3,
        edgemap_encoder_channels=None,
        approach: str = "binary",
        num_gland_classes: int = 1,
        num_cell_classes: int = 1,
        num_classification_classes: int = 5,
        multitask: bool = True,
        bottleneck_kernel: int = 1,
        **kwargs,
    ):
        super().__init__()

        if edgemap_encoder_channels is None:
            edgemap_encoder_channels = kwargs.get("edge_encoder_channels", encoder_channels)
        if "edge_in_channels" in kwargs and edgemap_in_channels == 3:
            edgemap_in_channels = kwargs["edge_in_channels"]

        self.multitask = multitask
        self.approach = approach
        self.num_gland_classes = num_gland_classes
        self.num_cell_classes = num_cell_classes
        self.num_classification_classes = num_classification_classes
        self.bottleneck_kernel = bottleneck_kernel

        # Shared Encoders
        self.image_encoder = ImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=image_sde_r,
            bottleneck_kernel=bottleneck_kernel,
            sde_block=kwargs.get("image_sde_block", kwargs.get("encoder_sde_block", "Full")),
            sd_conv_type=kwargs.get("image_sd_conv_type", kwargs.get("sd_conv_type", kwargs.get("conv_type", "learned"))),
        )

        self.edgemap_encoder = EdgeMapEncoder(
            in_channels=edgemap_in_channels,
            out_channels=edgemap_encoder_channels,
        )
        self.geometric_encoder = self.edgemap_encoder

        edge_channels = (
            edgemap_encoder_channels[3],
            edgemap_encoder_channels[2],
            edgemap_encoder_channels[1],
            edgemap_encoder_channels[0],
        )

        # Decoder 1: GLaS gland segmentation
        self.gland_decoder = Decoder(
            num_heads=num_heads,
            channels=decoder_channels,
            skip_channels=skip_channels,
            geometry_channels=edge_channels,
            embed_dim=embed_dim,
            sde_block=sde_block,
            r=r,
            pooled_sizes=pooled_sizes,
            dropout=dropout,
        )

        # Decoder 2: MoNuSAC joint segmentation and classification decoder
        self.monusac_decoder = Decoder(
            num_heads=num_heads,
            channels=decoder_channels,
            skip_channels=skip_channels,
            geometry_channels=edge_channels,
            embed_dim=embed_dim,
            sde_block=sde_block,
            r=r,
            pooled_sizes=pooled_sizes,
            dropout=dropout,
        )

        self.cell_seg_decoder = self.monusac_decoder
        self.cell_class_decoder = self.monusac_decoder

        # Prediction Heads
        head_in_channels = decoder_channels[-1]

        self.gland_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_gland_classes,
            kernel_size=1,
        )

        self.cell_seg_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_cell_classes,
            kernel_size=1,
        )
        self.monusac_seg_head = self.cell_seg_head

        self.cell_class_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_classification_classes,
            kernel_size=1,
        )
        self.monusac_class_head = self.cell_class_head

    def forward(
        self,
        x: torch.Tensor,
        task: Optional[str] = None,
        task_ids: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Input must have shape [B, C, H, W], but received {x.shape}.")

        image_features = self.image_encoder(x)
        edge_features = self.edgemap_encoder(x)

        if task is not None and task_ids is None:
            if task in ("glas", "gland"):
                feat = self.gland_decoder(image_features, edge_features)
                pred = self.gland_head(feat)
                return {"gland_seg": pred, "glas_seg": pred, "segmentation": pred}
            elif task in ("monusac", "cell", "monuseg"):
                feat = self.monusac_decoder(image_features, edge_features)
                p_seg = self.cell_seg_head(feat)
                p_cls = self.cell_class_head(feat)
                return {
                    "cell_seg": p_seg,
                    "monusac_seg": p_seg,
                    "monuseg_seg": p_seg,
                    "segmentation": p_seg,
                    "cell_class": p_cls,
                    "monusac_class": p_cls,
                    "classification": p_cls,
                }

        if not self.training or task_ids is None:
            feat_gland = self.gland_decoder(image_features, edge_features)
            feat_monusac = self.monusac_decoder(image_features, edge_features)

            raw_gland = self.gland_head(feat_gland)
            raw_cell_seg = self.cell_seg_head(feat_monusac)
            raw_cell_class = self.cell_class_head(feat_monusac)

            return {
                "gland_seg": raw_gland,
                "glas_seg": raw_gland,
                "cell_seg": raw_cell_seg,
                "monuseg_seg": raw_cell_seg,
                "monusac_seg": raw_cell_seg,
                "cell_class": raw_cell_class,
                "monusac_class": raw_cell_class,
                "segmentation": raw_cell_seg,
                "classification": raw_cell_class,
            }

        is_gland_idx = (task_ids == 0).nonzero(as_tuple=True)[0]
        is_monusac_idx = (task_ids == 2).nonzero(as_tuple=True)[0]
        is_cell_idx = ((task_ids == 1) | (task_ids == 2)).nonzero(as_tuple=True)[0]

        outputs: Dict[str, torch.Tensor] = {}

        if len(is_gland_idx) > 0:
            feat_gland = self.gland_decoder(
                _slice_features(image_features, is_gland_idx),
                _slice_features(edge_features, is_gland_idx),
            )
            pred_gland = self.gland_head(feat_gland)
            outputs["gland_seg"] = pred_gland
            outputs["glas_seg"] = pred_gland

        target_cell_idx = is_monusac_idx if len(is_cell_idx) == len(is_monusac_idx) else is_cell_idx
        if len(target_cell_idx) > 0:
            feat_cell = self.monusac_decoder(
                _slice_features(image_features, target_cell_idx),
                _slice_features(edge_features, target_cell_idx),
            )
            pred_seg = self.cell_seg_head(feat_cell)
            pred_cls = self.cell_class_head(feat_cell)

            outputs["cell_seg"] = pred_seg
            outputs["segmentation"] = pred_seg

            cell_task_ids = task_ids[target_cell_idx]
            sub_monuseg = (cell_task_ids == 1)
            sub_monusac = (cell_task_ids == 2)
            if sub_monuseg.any():
                outputs["monuseg_seg"] = pred_seg[sub_monuseg]
            if sub_monusac.any():
                outputs["monusac_seg"] = pred_seg[sub_monusac]
                outputs["cell_class"] = pred_cls[sub_monusac]
                outputs["monusac_class"] = pred_cls[sub_monusac]
                outputs["classification"] = pred_cls[sub_monusac]
            else:
                outputs["cell_class"] = pred_cls
                outputs["monusac_class"] = pred_cls
                outputs["classification"] = pred_cls

        return outputs


# ==============================================================================
# 4. Image Only (Two Decoders via SDE Conv Decoder)
# ==============================================================================
class ModelImageOnlyTwoDecoders(nn.Module):
    """
    Image-Only Multi-Task Network with Exactly Two Decoders (SDEDecoder):
      - gland_decoder:   GLaS gland binary segmentation
      - monusac_decoder: MoNuSAC joint segmentation and 5-class classification decoder
    """
    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels=(64, 128, 128, 256),
        decoder_channels=(256, 128, 128, 64),
        skip_channels=(128, 128, 64),
        sde_block=("SE_only", "Full", "Full"),
        r=(16, 16, 8),
        image_sde_r: int = 3,
        approach: str = "binary",
        num_gland_classes: int = 1,
        num_cell_classes: int = 1,
        num_classification_classes: int = 5,
        multitask: bool = True,
        bottleneck_kernel: int = 1,
        **kwargs,
    ):
        super().__init__()

        self.multitask = multitask
        self.approach = approach
        self.num_gland_classes = num_gland_classes
        self.num_cell_classes = num_cell_classes
        self.num_classification_classes = num_classification_classes
        self.bottleneck_kernel = bottleneck_kernel

        # Shared Image Encoder
        self.image_encoder = ImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=image_sde_r,
            bottleneck_kernel=bottleneck_kernel,
            sde_block=kwargs.get("image_sde_block", kwargs.get("encoder_sde_block", "Full")),
            sd_conv_type=kwargs.get("image_sd_conv_type", kwargs.get("sd_conv_type", kwargs.get("conv_type", "learned"))),
        )

        # Decoder 1: GLaS gland segmentation
        self.gland_decoder = SDEDecoder(
            decoder_channels=decoder_channels,
            skip_channels=skip_channels,
            sde_block=sde_block,
            r=r,
        )

        # Decoder 2: MoNuSAC joint segmentation and classification decoder
        self.monusac_decoder = SDEDecoder(
            decoder_channels=decoder_channels,
            skip_channels=skip_channels,
            sde_block=sde_block,
            r=r,
        )

        self.cell_seg_decoder = self.monusac_decoder
        self.cell_class_decoder = self.monusac_decoder

        # Prediction Heads
        head_in_channels = decoder_channels[-1]

        self.gland_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_gland_classes,
            kernel_size=1,
        )

        self.cell_seg_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_cell_classes,
            kernel_size=1,
        )
        self.monusac_seg_head = self.cell_seg_head

        self.cell_class_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_classification_classes,
            kernel_size=1,
        )
        self.monusac_class_head = self.cell_class_head

    def forward(
        self,
        x: torch.Tensor,
        task: Optional[str] = None,
        task_ids: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Input must have shape [B, C, H, W], but received {x.shape}.")

        image_features = self.image_encoder(x)

        if task is not None and task_ids is None:
            if task in ("glas", "gland"):
                feat = self.gland_decoder(image_features)
                pred = self.gland_head(feat)
                return {"gland_seg": pred, "glas_seg": pred, "segmentation": pred}
            elif task in ("monusac", "cell", "monuseg"):
                feat = self.monusac_decoder(image_features)
                p_seg = self.cell_seg_head(feat)
                p_cls = self.cell_class_head(feat)
                return {
                    "cell_seg": p_seg,
                    "monusac_seg": p_seg,
                    "monuseg_seg": p_seg,
                    "segmentation": p_seg,
                    "cell_class": p_cls,
                    "monusac_class": p_cls,
                    "classification": p_cls,
                }

        if not self.training or task_ids is None:
            feat_gland = self.gland_decoder(image_features)
            feat_monusac = self.monusac_decoder(image_features)

            raw_gland = self.gland_head(feat_gland)
            raw_cell_seg = self.cell_seg_head(feat_monusac)
            raw_cell_class = self.cell_class_head(feat_monusac)

            return {
                "gland_seg": raw_gland,
                "glas_seg": raw_gland,
                "cell_seg": raw_cell_seg,
                "monuseg_seg": raw_cell_seg,
                "monusac_seg": raw_cell_seg,
                "cell_class": raw_cell_class,
                "monusac_class": raw_cell_class,
                "segmentation": raw_cell_seg,
                "classification": raw_cell_class,
            }

        is_gland_idx = (task_ids == 0).nonzero(as_tuple=True)[0]
        is_monusac_idx = (task_ids == 2).nonzero(as_tuple=True)[0]
        is_cell_idx = ((task_ids == 1) | (task_ids == 2)).nonzero(as_tuple=True)[0]

        outputs: Dict[str, torch.Tensor] = {}

        if len(is_gland_idx) > 0:
            feat_gland = self.gland_decoder(_slice_features(image_features, is_gland_idx))
            pred_gland = self.gland_head(feat_gland)
            outputs["gland_seg"] = pred_gland
            outputs["glas_seg"] = pred_gland

        target_cell_idx = is_monusac_idx if len(is_cell_idx) == len(is_monusac_idx) else is_cell_idx
        if len(target_cell_idx) > 0:
            feat_cell = self.monusac_decoder(_slice_features(image_features, target_cell_idx))
            pred_seg = self.cell_seg_head(feat_cell)
            pred_cls = self.cell_class_head(feat_cell)

            outputs["cell_seg"] = pred_seg
            outputs["segmentation"] = pred_seg

            cell_task_ids = task_ids[target_cell_idx]
            sub_monuseg = (cell_task_ids == 1)
            sub_monusac = (cell_task_ids == 2)
            if sub_monuseg.any():
                outputs["monuseg_seg"] = pred_seg[sub_monuseg]
            if sub_monusac.any():
                outputs["monusac_seg"] = pred_seg[sub_monusac]
                outputs["cell_class"] = pred_cls[sub_monusac]
                outputs["monusac_class"] = pred_cls[sub_monusac]
                outputs["classification"] = pred_cls[sub_monusac]
            else:
                outputs["cell_class"] = pred_cls
                outputs["monusac_class"] = pred_cls
                outputs["classification"] = pred_cls

        return outputs
