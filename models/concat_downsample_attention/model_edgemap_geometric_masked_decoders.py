# models/concat_downsample_attention/model_edgemap_geometric_masked_decoders.py
"""
Tri-Modal Multi-Task SDENet EdgeMap + Geometric Model with Decoupled Task-Specific Decoders.

Architecture:
  - 3 Shared Encoders:
    1. ImageEncoder (SDE multi-scale convolutions)
    2. EdgeMapEncoder (Color Structure Tensor multi-scale convolutions)
    3. GeometricEncoder (PointGrad multi-scale convolutions)
  - 3 Dedicated TriModalDecoders (joint [image | edge | geometry] attention fusion):
    1. gland_decoder: Dedicated decoder for GLaS gland binary segmentation
    2. cell_seg_decoder: Dedicated decoder for shared cell nuclei binary segmentation (MoNuSeg + MoNuSAC)
    3. cell_class_decoder: Dedicated decoder for MoNuSAC 5-class cell phenotype classification
  - Dedicated Prediction Heads:
    * gland_head: 1x1 Conv producing binary gland segmentation (1 class)
    * cell_seg_head: 1x1 Conv producing binary cell nuclei segmentation (1 class)
    * cell_class_head: 1x1 Conv producing 5-class cell phenotype classification (5 classes)
  - Memory-efficient task slicing during training:
    * gland patches (task_ids == 0) only pass through gland_decoder
    * cell patches (task_ids == 1 or 2) only pass through cell_seg_decoder
    * monusac patches (task_ids == 2) only pass through cell_class_decoder
"""

from typing import Optional, Union, Tuple, Dict, Any
import torch
from torch import nn

from models.encoders.image_encoder import ImageEncoder
from models.encoders.edgemap_encoder import EdgeMapEncoder
from models.encoders.geometric_encoder import GeometricEncoder
from models.concat_downsample_attention.decoder.trimodal_decoder import TriModalDecoder
from models.heads.prediction_head import PredictionHead


class ModelEdgeMapGeometricMaskedDecoders(nn.Module):
    """
    Tri-Modal Multi-Task Network with 3 Decoupled TriModalDecoders:
      - gland_decoder:      GLaS gland binary segmentation (1 class)
      - cell_seg_decoder:   MoNuSeg & MoNuSAC nuclei binary segmentation (1 class)
      - cell_class_decoder: MoNuSAC 5-class cell phenotype classification (5 classes)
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

        # =====================================================
        # 1. THREE SHARED ENCODERS
        # =====================================================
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

        # =====================================================
        # 2. THREE TASK-SPECIFIC TRIMODAL DECODERS
        # =====================================================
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

        # Gland binary segmentation decoder (GLaS)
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

        # Cell nuclei binary segmentation decoder (MoNuSeg + MoNuSAC)
        self.cell_seg_decoder = TriModalDecoder(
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

        # Cell phenotype classification decoder (MoNuSAC)
        self.cell_class_decoder = TriModalDecoder(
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

        # =====================================================
        # 3. TASK-SPECIFIC PREDICTION HEADS
        # =====================================================
        head_in_channels = decoder_channels[-1]

        # 1x1 Conv head for GLaS binary gland segmentation
        self.gland_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_gland_classes,
            kernel_size=1,
        )

        # 1x1 Conv head for shared MoNuSeg + MoNuSAC binary nuclei segmentation
        self.cell_seg_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_cell_classes,
            kernel_size=1,
        )

        # 1x1 Conv head for MoNuSAC 5-class cell phenotype classification
        self.cell_class_head = PredictionHead(
            in_channels=head_in_channels,
            num_classes=self.num_classification_classes,
            kernel_size=1,
        )

    @staticmethod
    def _slice_features(feat_dict: Dict[str, Any], idxs: torch.Tensor) -> Dict[str, Any]:
        """Slices multi-scale feature dictionary along the batch dimension."""
        res = {}
        for k, v in feat_dict.items():
            if isinstance(v, dict):
                res[k] = {sub_k: sub_v[idxs] for sub_k, sub_v in v.items()}
            elif isinstance(v, torch.Tensor):
                res[k] = v[idxs]
            else:
                res[k] = v
        return res

    def forward(
        self,
        x: torch.Tensor,
        task: Optional[str] = None,
        task_ids: Optional[torch.Tensor] = None,
        return_dict: bool = True,
    ) -> Dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(
                f"Input must have shape [B, C, H, W], but received {x.shape}."
            )

        # 1. Feature extraction through all 3 shared encoders
        image_features = self.image_encoder(x)
        edge_features = self.edgemap_encoder(x)
        geometric_features = self.geometric_encoder(x)

        # 2. Single-task inference branch (evaluates only relevant task decoder)
        if task is not None and task_ids is None:
            if task in ("glas", "gland"):
                feat = self.gland_decoder(image_features, edge_features, geometric_features)
                pred = self.gland_head(feat)
                return {
                    "gland_seg": pred,
                    "glas_seg": pred,
                    "segmentation": pred,
                    "logits": pred,
                }
            elif task in ("monuseg", "cell", "nuclei"):
                feat = self.cell_seg_decoder(image_features, edge_features, geometric_features)
                pred = self.cell_seg_head(feat)
                return {
                    "cell_seg": pred,
                    "monuseg_seg": pred,
                    "segmentation": pred,
                    "logits": pred,
                }
            elif task == "monusac":
                feat_seg = self.cell_seg_decoder(image_features, edge_features, geometric_features)
                feat_cls = self.cell_class_decoder(image_features, edge_features, geometric_features)
                p_seg = self.cell_seg_head(feat_seg)
                p_cls = self.cell_class_head(feat_cls)
                return {
                    "cell_seg": p_seg,
                    "monusac_seg": p_seg,
                    "cell_class": p_cls,
                    "monusac_class": p_cls,
                    "segmentation": p_seg,
                    "classification": p_cls,
                    "logits": p_seg,
                }

        # 3. Dense Multi-Task Evaluation Mode (when evaluating without task slicing)
        if not self.training or task_ids is None:
            feat_gland = self.gland_decoder(image_features, edge_features, geometric_features)
            feat_cell_seg = self.cell_seg_decoder(image_features, edge_features, geometric_features)
            feat_cell_class = self.cell_class_decoder(image_features, edge_features, geometric_features)

            raw_gland = self.gland_head(feat_gland)
            raw_cell_seg = self.cell_seg_head(feat_cell_seg)
            raw_cell_class = self.cell_class_head(feat_cell_class)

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
                "logits": raw_cell_seg,
            }

        # 4. Memory-Efficient Task-Sliced Training Mode (training=True with task_ids)
        is_gland_idx = (task_ids == 0).nonzero(as_tuple=True)[0]
        is_cell_idx = ((task_ids == 1) | (task_ids == 2)).nonzero(as_tuple=True)[0]
        is_monuseg_idx = (task_ids == 1).nonzero(as_tuple=True)[0]
        is_monusac_idx = (task_ids == 2).nonzero(as_tuple=True)[0]

        outputs: Dict[str, torch.Tensor] = {}

        # 4a. GLaS branch (evaluated ONLY on GLaS patches: B/2)
        if len(is_gland_idx) > 0:
            feat_gland = self.gland_decoder(
                self._slice_features(image_features, is_gland_idx),
                self._slice_features(edge_features, is_gland_idx),
                self._slice_features(geometric_features, is_gland_idx),
            )
            pred_gland = self.gland_head(feat_gland)
            outputs["gland_seg"] = pred_gland
            outputs["glas_seg"] = pred_gland

        # 4b. Cell Segmentation branch (evaluated on MoNuSeg + MoNuSAC cell patches: B/2)
        if len(is_cell_idx) > 0:
            feat_cell_seg = self.cell_seg_decoder(
                self._slice_features(image_features, is_cell_idx),
                self._slice_features(edge_features, is_cell_idx),
                self._slice_features(geometric_features, is_cell_idx),
            )
            pred_cell_seg = self.cell_seg_head(feat_cell_seg)
            outputs["cell_seg"] = pred_cell_seg
            outputs["segmentation"] = pred_cell_seg

            # Sub-slice for task-specific keys matching loss contract
            cell_task_ids = task_ids[is_cell_idx]
            sub_monuseg = (cell_task_ids == 1)
            sub_monusac = (cell_task_ids == 2)
            if sub_monuseg.any():
                outputs["monuseg_seg"] = pred_cell_seg[sub_monuseg]
            if sub_monusac.any():
                outputs["monusac_seg"] = pred_cell_seg[sub_monusac]

        # 4c. Cell Phenotype Classification branch (evaluated ONLY on MoNuSAC patches: B/4)
        if len(is_monusac_idx) > 0:
            feat_cell_class = self.cell_class_decoder(
                self._slice_features(image_features, is_monusac_idx),
                self._slice_features(edge_features, is_monusac_idx),
                self._slice_features(geometric_features, is_monusac_idx),
            )
            pred_cell_class = self.cell_class_head(feat_cell_class)
            outputs["cell_class"] = pred_cell_class
            outputs["monusac_class"] = pred_cell_class
            outputs["classification"] = pred_cell_class

        return outputs


__all__ = ["ModelEdgeMapGeometricMaskedDecoders"]
