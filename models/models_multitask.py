# models/models_multitask.py
"""
Dedicated Model Architectures for Joint Multi-Task Learning.
Supports:
  1. MultiTaskSharedModel: Single attention decoder with task-conditioned heads.
  2. MultiTaskMaskedDecodersModel: 3 task-specific isolated decoders.
"""

from typing import Dict, Any, Optional, Union, Tuple
import torch
import torch.nn as nn

from models.concat_downsample_attention.model import Model as SharedModel
from models.concat_downsample_attention.model_masked_decoders import ModelMaskedDecoders
from models.concat_downsample_attention.model_edgemap_geometric_masked_decoders import (
    ModelEdgeMapGeometricMaskedDecoders,
)
from models.concat_downsample_attention.model_two_decoders import (
    ModelEdgeMapGeometricTwoDecoders,
    ModelGeometricTwoDecoders,
    ModelEdgeMapTwoDecoders,
    ModelImageOnlyTwoDecoders,
)


class MultiTaskSharedModel(SharedModel):
    """
    Dedicated Multi-Task Shared Decoder Network.
    Shared encoder -> shared attention decoder -> task-specific prediction heads.
    """
    pass


class MultiTaskMaskedDecodersModel(ModelMaskedDecoders):
    """
    Dedicated Multi-Task Network with 3 Isolated Decoders:
      - gland_decoder:      GLaS gland segmentation
      - cell_seg_decoder:   MoNuSeg & MoNuSAC nuclear segmentation
      - cell_class_decoder: MoNuSAC phenotype classification
    """
    pass


class MultiTaskEdgeMapGeometricMaskedDecodersModel(ModelEdgeMapGeometricMaskedDecoders):
    """
    Dedicated Multi-Task Tri-Modal Network with 3 Isolated Decoders:
      - gland_decoder:      GLaS gland binary segmentation
      - cell_seg_decoder:   MoNuSeg & MoNuSAC nuclear binary segmentation
      - cell_class_decoder: MoNuSAC 5-class cell phenotype classification
    """
    pass


class MultiTaskEdgeMapGeometricTwoDecodersModel(ModelEdgeMapGeometricTwoDecoders):
    """
    Tri-Modal Multi-Task Network with Exactly Two Decoupled Decoders:
      - gland_decoder: GLaS gland segmentation
      - monusac_decoder: MoNuSAC joint segmentation and 5-class phenotype classification
    """
    pass


class MultiTaskGeometricTwoDecodersModel(ModelGeometricTwoDecoders):
    """
    Image + Geometric Multi-Task Network with Exactly Two Decoupled Decoders:
      - gland_decoder: GLaS gland segmentation
      - monusac_decoder: MoNuSAC joint segmentation and 5-class phenotype classification
    """
    pass


class MultiTaskEdgeMapTwoDecodersModel(ModelEdgeMapTwoDecoders):
    """
    Image + EdgeMap Multi-Task Network with Exactly Two Decoupled Decoders:
      - gland_decoder: GLaS gland segmentation
      - monusac_decoder: MoNuSAC joint segmentation and 5-class phenotype classification
    """
    pass


class MultiTaskImageOnlyTwoDecodersModel(ModelImageOnlyTwoDecoders):
    """
    Image-Only Multi-Task Network with Exactly Two Decoupled Decoders:
      - gland_decoder: GLaS gland segmentation
      - monusac_decoder: MoNuSAC joint segmentation and 5-class phenotype classification
    """
    pass


def build_multitask_model(config: Dict[str, Any]) -> nn.Module:
    """Builds the appropriate multi-task model (shared or masked decoders) from config."""
    m_cfg = config.get("model", {})
    name = m_cfg.get("name", "").lower()

    if ("edgemap" in name and "geometric" in name and "two_decoders" in name) or (
        "trimodal" in name and "two_decoders" in name
    ):
        from scripts.build_models import build_concat_downsample_edgemap_geometric_two_decoders
        return build_concat_downsample_edgemap_geometric_two_decoders(config)

    if "geometric" in name and "two_decoders" in name:
        from scripts.build_models import build_concat_downsample_geometric_two_decoders
        return build_concat_downsample_geometric_two_decoders(config)

    if "edgemap" in name and "two_decoders" in name:
        from scripts.build_models import build_concat_downsample_edgemap_two_decoders
        return build_concat_downsample_edgemap_two_decoders(config)

    if "two_decoders" in name:
        from scripts.build_models import build_sde_conv_two_decoders
        return build_sde_conv_two_decoders(config)

    if ("edgemap" in name and "geometric" in name and "masked" in name) or (
        "trimodal" in name and "masked" in name
    ):
        from scripts.build_models import build_concat_downsample_edgemap_geometric_masked_decoders
        return build_concat_downsample_edgemap_geometric_masked_decoders(config)

    if "masked" in name or m_cfg.get("masked_decoders", False):
        return MultiTaskMaskedDecodersModel()

    # Use standard shared multi-task model
    return MultiTaskSharedModel()


