# scripts/build_models.py
"""
Dedicated Model Builder for Modular Multi-Task & Single-Task Architectures:
  1. ConcatDownsampleModel: Concatenate & downsampled multi-head self-attention fusion decoder
  2. ModelMaskedDecoders: Decoupled task-specific decoders with gradient isolation
  3. SwinCrossAttentionModel: Swin Cross-Attention multimodal fusion decoder
"""

from pathlib import Path
import sys
from typing import Dict, Any, Optional
import types
import yaml
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.concat_downsample_attention import (
    Model as ConcatDownsampleModel,
    ModelMaskedDecoders,
    ModelEdgeMap,
    ModelEdgeMapGeometric,
    ModelEdgeMapGeometricMaskedDecoders,
    ModelEdgeMapGeometricTwoDecoders,
    ModelGeometricTwoDecoders,
    ModelEdgeMapTwoDecoders,
    ModelImageOnlyTwoDecoders,
)
from models.swin_cross_attention import (
    Model as SwinCrossAttentionModel,
)
from models.MSDAFusionDecoder import (
    ModelMSDA,
    SDENetPointGradMSDA,
)

from models.models_binary import build_binary_model
from models.models_4class_j import build_4class_model
from models.models_flow import build_flow_model
from models.models_phenotype import build_phenotype_model
from models.models_multitask import build_multitask_model
from models.sde_conv_decoder import Model as SDEConvModel
from SDENetFusionPointGrad.Model import Model as SDENetFusionPointGradModel


def _resolve_bottleneck_kernel(
    model_config: Dict[str, Any],
    encoder_config: Optional[Dict[str, Any]] = None,
    default: int = 1,
) -> int:
    """Resolves bottleneck_kernel from encoder config, model config, or default."""
    if encoder_config and isinstance(encoder_config, dict) and "bottleneck_kernel" in encoder_config:
        return int(encoder_config["bottleneck_kernel"])
    if model_config and isinstance(model_config, dict) and "bottleneck_kernel" in model_config:
        return int(model_config["bottleneck_kernel"])
    return default


def _resolve_encoder_sde_block(
    model_config: Dict[str, Any],
    encoder_config: Optional[Dict[str, Any]] = None,
    default: str = "Full",
) -> str:
    """Resolves sde_block for image encoder."""
    if encoder_config and isinstance(encoder_config, dict):
        if "sde_block" in encoder_config:
            return str(encoder_config["sde_block"])
    if model_config and isinstance(model_config, dict):
        if "image_sde_block" in model_config:
            return str(model_config["image_sde_block"])
    return default


def _resolve_encoder_sd_conv_type(
    model_config: Dict[str, Any],
    encoder_config: Optional[Dict[str, Any]] = None,
    default: str = "learned",
) -> str:
    """Resolves sd_conv_type for image encoder SD operator."""
    if encoder_config and isinstance(encoder_config, dict):
        if "sd_conv_type" in encoder_config:
            return str(encoder_config["sd_conv_type"])
        if "conv_type" in encoder_config:
            return str(encoder_config["conv_type"])
    if model_config and isinstance(model_config, dict):
        if "image_sd_conv_type" in model_config:
            return str(model_config["image_sd_conv_type"])
        if "sd_conv_type" in model_config:
            return str(model_config["sd_conv_type"])
    return default


def build_concat_downsample_masked_decoders(config: Dict[str, Any]) -> ModelMaskedDecoders:
    """Instantiates ModelMaskedDecoders with task-specific decoders and masked outputs."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    geom_config = model_config.get("geometric_encoder", {})
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))

    pooled_sizes = decoder_config.get("pooled_sizes", ((32, 32), (64, 64), (64, 64), (64, 64)))
    if isinstance(pooled_sizes, (list, tuple)):
        pooled_sizes = tuple(tuple(size) for size in pooled_sizes)

    sde_block = decoder_config.get("sde_block", ("SE_only", "Full", "Full"))
    if isinstance(sde_block, list):
        sde_block = tuple(sde_block)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "4class_j")
    )

    num_gland_classes = heads_config.get("segmentation", {}).get("num_gland_classes", 4)
    num_cell_classes = heads_config.get("segmentation", {}).get("num_cell_classes", 4)
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")
    return ModelMaskedDecoders(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        geometric_in_channels=geom_config.get("in_channels", in_channels),
        geometric_encoder_channels=tuple(geom_config.get("encoder_channels", encoder_channels)),
        decoder_channels=tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64))),
        skip_channels=tuple(decoder_config.get("skip_channels", (128, 128, 64))),
        embed_dim=decoder_config.get("embed_dim", 128),
        num_heads=decoder_config.get("num_heads", 4),
        sde_block=sde_block,
        r=tuple(decoder_config.get("r", (16, 16, 8))),
        pooled_sizes=pooled_sizes,
        dropout=decoder_config.get("dropout", 0.0),
        approach=approach,
        num_gland_classes=num_gland_classes,
        num_cell_classes=num_cell_classes,
        num_classification_classes=num_classification_classes,
        multitask=True,
        bottleneck_kernel=bottleneck_kernel,
    )


def build_concat_downsample_attention(config: Dict[str, Any]) -> ConcatDownsampleModel:
    """Instantiates ConcatDownsampleModel from configuration dictionary."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    geom_config = model_config.get("geometric_encoder", {})
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))

    pooled_sizes = decoder_config.get("pooled_sizes", ((32, 32), (64, 64), (64, 64), (64, 64)))
    if isinstance(pooled_sizes, (list, tuple)):
        pooled_sizes = tuple(tuple(size) for size in pooled_sizes)

    sde_block = decoder_config.get("sde_block", ("SE_only", "Full", "Full"))
    if isinstance(sde_block, list):
        sde_block = tuple(sde_block)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "4class_j")
    )
    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")
    num_gland_classes = heads_config.get("segmentation", {}).get("num_gland_classes", None)
    num_cell_classes = heads_config.get("segmentation", {}).get("num_cell_classes", None)
    num_classes = heads_config.get("segmentation", {}).get("num_classes", model_config.get("num_classes", None))
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    predict_flow = (
        heads_config.get("flow", {}).get("enabled", False)
        or model_config.get("predict_flow", False)
        or config.get("predict_flow", False)
        or "flow" in str(approach).lower()
    )

    multitask = bool(model_config.get("multitask", True))
    classification = heads_config.get("classification", {}).get("enabled")
    if classification is None:
        ds_name = config.get("dataset", {}).get("name", "").lower()
        task = config.get("model", {}).get("task", "").lower()
        if ds_name in ("glas", "monuseg") or task in ("glas", "monuseg"):
            classification = False
        else:
            classification = bool(model_config.get("multitask", False) or ds_name in ("monusac", "multitask") or task == "monusac")

    return ConcatDownsampleModel(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        geometric_in_channels=geom_config.get("in_channels", in_channels),
        geometric_encoder_channels=tuple(geom_config.get("encoder_channels", encoder_channels)),
        decoder_channels=tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64))),
        skip_channels=tuple(decoder_config.get("skip_channels", (128, 128, 64))),
        embed_dim=decoder_config.get("embed_dim", 128),
        num_heads=decoder_config.get("num_heads", 4),
        sde_block=sde_block,
        r=tuple(decoder_config.get("r", (16, 16, 8))),
        pooled_sizes=pooled_sizes,
        dropout=decoder_config.get("dropout", 0.0),
        approach=approach,
        num_classes=num_classes,
        num_gland_classes=num_gland_classes,
        num_cell_classes=num_cell_classes,
        num_classification_classes=num_classification_classes,
        predict_flow=predict_flow,
        classification=classification,
        multitask=multitask,
        bottleneck_kernel=bottleneck_kernel,
    )


def build_concat_downsample_edgemap(config: Dict[str, Any]) -> ModelEdgeMap:
    """Instantiates ModelEdgeMap using EdgeMapEncoder with concat downsample attention decoder."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    edge_config = model_config.get("edgemap_encoder", model_config.get("geometric_encoder", {}))
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))

    pooled_sizes = decoder_config.get("pooled_sizes", ((32, 32), (64, 64), (64, 64), (64, 64)))
    if isinstance(pooled_sizes, (list, tuple)):
        pooled_sizes = tuple(tuple(size) for size in pooled_sizes)

    sde_block = decoder_config.get("sde_block", ("SE_only", "Full", "Full"))
    if isinstance(sde_block, list):
        sde_block = tuple(sde_block)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "4class_j")
    )

    num_gland_classes = heads_config.get("segmentation", {}).get("num_gland_classes", None)
    num_cell_classes = heads_config.get("segmentation", {}).get("num_cell_classes", None)
    num_classes = heads_config.get("segmentation", {}).get("num_classes", model_config.get("num_classes", None))
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    predict_flow = (
        heads_config.get("flow", {}).get("enabled", False)
        or model_config.get("predict_flow", False)
        or config.get("predict_flow", False)
        or "flow" in str(approach).lower()
    )
    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")
    multitask = bool(model_config.get("multitask", True))
    classification = heads_config.get("classification", {}).get("enabled")
    if classification is None:
        ds_name = config.get("dataset", {}).get("name", "").lower()
        task = config.get("model", {}).get("task", "").lower()
        if ds_name in ("glas", "monuseg") or task in ("glas", "monuseg"):
            classification = False
        else:
            classification = bool(model_config.get("multitask", False) or ds_name in ("monusac", "multitask") or task == "monusac")

    return ModelEdgeMap(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        edgemap_in_channels=edge_config.get("in_channels", in_channels),
        edgemap_encoder_channels=tuple(edge_config.get("encoder_channels", encoder_channels)),
        decoder_channels=tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64))),
        skip_channels=tuple(decoder_config.get("skip_channels", (128, 128, 64))),
        embed_dim=decoder_config.get("embed_dim", 128),
        num_heads=decoder_config.get("num_heads", 4),
        sde_block=sde_block,
        r=tuple(decoder_config.get("r", (16, 16, 8))),
        pooled_sizes=pooled_sizes,
        dropout=decoder_config.get("dropout", 0.0),
        approach=approach,
        num_classes=num_classes,
        num_gland_classes=num_gland_classes,
        num_cell_classes=num_cell_classes,
        num_classification_classes=num_classification_classes,
        predict_flow=predict_flow,
        classification=classification,
        multitask=multitask,
        bottleneck_kernel=bottleneck_kernel,
    )


def build_concat_downsample_edgemap_geometric(config: Dict[str, Any]) -> ModelEdgeMapGeometric:
    """Instantiates ModelEdgeMapGeometric using ImageEncoder, EdgeMapEncoder, GeometricEncoder, and TriModalDecoder."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    edge_config = model_config.get("edgemap_encoder", model_config.get("edge_encoder", {}))
    geom_config = model_config.get("geometric_encoder", {})
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))

    pooled_sizes = decoder_config.get("pooled_sizes", ((32, 32), (64, 64), (64, 64), (64, 64)))
    if isinstance(pooled_sizes, (list, tuple)):
        pooled_sizes = tuple(tuple(size) for size in pooled_sizes)

    sde_block = decoder_config.get("sde_block", ("SE_only", "Full", "Full"))
    if isinstance(sde_block, list):
        sde_block = tuple(sde_block)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "4class_j")
    )

    num_gland_classes = heads_config.get("segmentation", {}).get("num_gland_classes", None)
    num_cell_classes = heads_config.get("segmentation", {}).get("num_cell_classes", None)
    num_classes = heads_config.get("segmentation", {}).get("num_classes", model_config.get("num_classes", None))
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    predict_flow = (
        heads_config.get("flow", {}).get("enabled", False)
        or model_config.get("predict_flow", False)
        or config.get("predict_flow", False)
        or "flow" in str(approach).lower()
    )
    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")
    multitask = bool(model_config.get("multitask", True))
    classification = heads_config.get("classification", {}).get("enabled")
    if classification is None:
        ds_name = config.get("dataset", {}).get("name", "").lower()
        task = config.get("model", {}).get("task", "").lower()
        if ds_name in ("glas", "monuseg") or task in ("glas", "monuseg"):
            classification = False
        else:
            classification = bool(model_config.get("multitask", False) or ds_name in ("monusac", "multitask") or task == "monusac")

    return ModelEdgeMapGeometric(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        edgemap_in_channels=edge_config.get("in_channels", in_channels),
        edgemap_encoder_channels=tuple(edge_config.get("encoder_channels", encoder_channels)),
        geometric_in_channels=geom_config.get("in_channels", in_channels),
        geometric_encoder_channels=tuple(geom_config.get("encoder_channels", encoder_channels)),
        decoder_channels=tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64))),
        skip_channels=tuple(decoder_config.get("skip_channels", (128, 128, 64))),
        embed_dim=decoder_config.get("embed_dim", 128),
        num_heads=decoder_config.get("num_heads", 4),
        sde_block=sde_block,
        r=tuple(decoder_config.get("r", (16, 16, 8))),
        pooled_sizes=pooled_sizes,
        dropout=decoder_config.get("dropout", 0.0),
        approach=approach,
        num_classes=num_classes,
        num_gland_classes=num_gland_classes,
        num_cell_classes=num_cell_classes,
        num_classification_classes=num_classification_classes,
        predict_flow=predict_flow,
        classification=classification,
        multitask=multitask,
        bottleneck_kernel=bottleneck_kernel,
    )


def build_concat_downsample_edgemap_geometric_masked_decoders(config: Dict[str, Any]) -> ModelEdgeMapGeometricMaskedDecoders:
    """Instantiates ModelEdgeMapGeometricMaskedDecoders using ImageEncoder, EdgeMapEncoder, GeometricEncoder, and 3 Task-Specific TriModalDecoders."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    edge_config = model_config.get("edgemap_encoder", model_config.get("edge_encoder", {}))
    geom_config = model_config.get("geometric_encoder", {})
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))

    pooled_sizes = decoder_config.get("pooled_sizes", ((32, 32), (64, 64), (64, 64), (64, 64)))
    if isinstance(pooled_sizes, (list, tuple)):
        pooled_sizes = tuple(tuple(size) for size in pooled_sizes)

    sde_block = decoder_config.get("sde_block", ("SE_only", "Full", "Full"))
    if isinstance(sde_block, list):
        sde_block = tuple(sde_block)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "binary")
    )

    num_gland_classes = heads_config.get("segmentation", {}).get("num_gland_classes", 1)
    num_cell_classes = heads_config.get("segmentation", {}).get("num_cell_classes", 1)
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")

    return ModelEdgeMapGeometricMaskedDecoders(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        edgemap_in_channels=edge_config.get("in_channels", in_channels),
        edgemap_encoder_channels=tuple(edge_config.get("encoder_channels", encoder_channels)),
        geometric_in_channels=geom_config.get("in_channels", in_channels),
        geometric_encoder_channels=tuple(geom_config.get("encoder_channels", encoder_channels)),
        decoder_channels=tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64))),
        skip_channels=tuple(decoder_config.get("skip_channels", (128, 128, 64))),
        embed_dim=decoder_config.get("embed_dim", 128),
        num_heads=decoder_config.get("num_heads", 4),
        sde_block=sde_block,
        r=tuple(decoder_config.get("r", (16, 16, 8))),
        pooled_sizes=pooled_sizes,
        dropout=decoder_config.get("dropout", 0.0),
        approach=approach,
        num_gland_classes=num_gland_classes,
        num_cell_classes=num_cell_classes,
        num_classification_classes=num_classification_classes,
        multitask=True,
        bottleneck_kernel=bottleneck_kernel,
    )


def build_concat_downsample_edgemap_geometric_two_decoders(config: Dict[str, Any]) -> ModelEdgeMapGeometricTwoDecoders:
    """Instantiates ModelEdgeMapGeometricTwoDecoders (Image + EdgeMap + Geometric with two decoupled decoders)."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    edge_config = model_config.get("edgemap_encoder", model_config.get("edge_encoder", {}))
    geom_config = model_config.get("geometric_encoder", {})
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))

    pooled_sizes = decoder_config.get("pooled_sizes", ((32, 32), (64, 64), (64, 64), (64, 64)))
    if isinstance(pooled_sizes, (list, tuple)):
        pooled_sizes = tuple(tuple(size) for size in pooled_sizes)

    sde_block = decoder_config.get("sde_block", ("SE_only", "Full", "Full"))
    if isinstance(sde_block, list):
        sde_block = tuple(sde_block)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "binary")
    )

    num_gland_classes = heads_config.get("segmentation", {}).get("num_gland_classes", 1)
    num_cell_classes = heads_config.get("segmentation", {}).get("num_cell_classes", 1)
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")

    return ModelEdgeMapGeometricTwoDecoders(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        edgemap_in_channels=edge_config.get("in_channels", in_channels),
        edgemap_encoder_channels=tuple(edge_config.get("encoder_channels", encoder_channels)),
        geometric_in_channels=geom_config.get("in_channels", in_channels),
        geometric_encoder_channels=tuple(geom_config.get("encoder_channels", encoder_channels)),
        decoder_channels=tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64))),
        skip_channels=tuple(decoder_config.get("skip_channels", (128, 128, 64))),
        embed_dim=decoder_config.get("embed_dim", 128),
        num_heads=decoder_config.get("num_heads", 4),
        sde_block=sde_block,
        r=tuple(decoder_config.get("r", (16, 16, 8))),
        pooled_sizes=pooled_sizes,
        dropout=decoder_config.get("dropout", 0.0),
        approach=approach,
        num_gland_classes=num_gland_classes,
        num_cell_classes=num_cell_classes,
        num_classification_classes=num_classification_classes,
        multitask=True,
        bottleneck_kernel=bottleneck_kernel,
    )


def build_concat_downsample_geometric_two_decoders(config: Dict[str, Any]) -> ModelGeometricTwoDecoders:
    """Instantiates ModelGeometricTwoDecoders (Image + Geometric with two decoupled decoders)."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    geom_config = model_config.get("geometric_encoder", {})
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))

    pooled_sizes = decoder_config.get("pooled_sizes", ((32, 32), (64, 64), (64, 64), (64, 64)))
    if isinstance(pooled_sizes, (list, tuple)):
        pooled_sizes = tuple(tuple(size) for size in pooled_sizes)

    sde_block = decoder_config.get("sde_block", ("SE_only", "Full", "Full"))
    if isinstance(sde_block, list):
        sde_block = tuple(sde_block)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "binary")
    )

    num_gland_classes = heads_config.get("segmentation", {}).get("num_gland_classes", 1)
    num_cell_classes = heads_config.get("segmentation", {}).get("num_cell_classes", 1)
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")

    return ModelGeometricTwoDecoders(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        geometric_in_channels=geom_config.get("in_channels", in_channels),
        geometric_encoder_channels=tuple(geom_config.get("encoder_channels", encoder_channels)),
        decoder_channels=tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64))),
        skip_channels=tuple(decoder_config.get("skip_channels", (128, 128, 64))),
        embed_dim=decoder_config.get("embed_dim", 128),
        num_heads=decoder_config.get("num_heads", 4),
        sde_block=sde_block,
        r=tuple(decoder_config.get("r", (16, 16, 8))),
        pooled_sizes=pooled_sizes,
        dropout=decoder_config.get("dropout", 0.0),
        approach=approach,
        num_gland_classes=num_gland_classes,
        num_cell_classes=num_cell_classes,
        num_classification_classes=num_classification_classes,
        multitask=True,
        bottleneck_kernel=bottleneck_kernel,
    )


def build_concat_downsample_edgemap_two_decoders(config: Dict[str, Any]) -> ModelEdgeMapTwoDecoders:
    """Instantiates ModelEdgeMapTwoDecoders (Image + EdgeMap with two decoupled decoders)."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    edge_config = model_config.get("edgemap_encoder", model_config.get("edge_encoder", {}))
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))

    pooled_sizes = decoder_config.get("pooled_sizes", ((32, 32), (64, 64), (64, 64), (64, 64)))
    if isinstance(pooled_sizes, (list, tuple)):
        pooled_sizes = tuple(tuple(size) for size in pooled_sizes)

    sde_block = decoder_config.get("sde_block", ("SE_only", "Full", "Full"))
    if isinstance(sde_block, list):
        sde_block = tuple(sde_block)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "binary")
    )

    num_gland_classes = heads_config.get("segmentation", {}).get("num_gland_classes", 1)
    num_cell_classes = heads_config.get("segmentation", {}).get("num_cell_classes", 1)
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")

    return ModelEdgeMapTwoDecoders(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        edgemap_in_channels=edge_config.get("in_channels", in_channels),
        edgemap_encoder_channels=tuple(edge_config.get("encoder_channels", encoder_channels)),
        decoder_channels=tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64))),
        skip_channels=tuple(decoder_config.get("skip_channels", (128, 128, 64))),
        embed_dim=decoder_config.get("embed_dim", 128),
        num_heads=decoder_config.get("num_heads", 4),
        sde_block=sde_block,
        r=tuple(decoder_config.get("r", (16, 16, 8))),
        pooled_sizes=pooled_sizes,
        dropout=decoder_config.get("dropout", 0.0),
        approach=approach,
        num_gland_classes=num_gland_classes,
        num_cell_classes=num_cell_classes,
        num_classification_classes=num_classification_classes,
        multitask=True,
        bottleneck_kernel=bottleneck_kernel,
    )


def build_sde_conv_two_decoders(config: Dict[str, Any]) -> ModelImageOnlyTwoDecoders:
    """Instantiates ModelImageOnlyTwoDecoders (Image-Only SDE with two decoupled decoders)."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))
    decoder_channels = tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64)))
    skip_channels = tuple(decoder_config.get("skip_channels", (128, 128, 64)))

    sde_block = decoder_config.get("sde_block", ("SE_only", "Full", "Full"))
    if isinstance(sde_block, list):
        sde_block = tuple(sde_block)

    r = decoder_config.get("r", (16, 16, 8))
    if isinstance(r, list):
        r = tuple(r)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "binary")
    )

    num_gland_classes = heads_config.get("segmentation", {}).get("num_gland_classes", 1)
    num_cell_classes = heads_config.get("segmentation", {}).get("num_cell_classes", 1)
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")

    return ModelImageOnlyTwoDecoders(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        decoder_channels=decoder_channels,
        skip_channels=skip_channels,
        sde_block=sde_block,
        r=r,
        approach=approach,
        num_gland_classes=num_gland_classes,
        num_cell_classes=num_cell_classes,
        num_classification_classes=num_classification_classes,
        multitask=True,
        bottleneck_kernel=bottleneck_kernel,
    )



def build_swin_cross_attention(config: Dict[str, Any]) -> SwinCrossAttentionModel:
    """Instantiates SwinCrossAttentionModel with Swin Cross-Attention Decoder and Dynamic Heads."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    geom_config = model_config.get("geometric_encoder", {})
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))
    geom_channels = tuple(geom_config.get("encoder_channels", encoder_channels))
    decoder_channels = tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64)))
    skip_channels = tuple(decoder_config.get("skip_channels", (128, 128, 64)))

    patch_size = (
        config.get("dataset", {}).get("patch_size")
        or config.get("dataset", {}).get("image_size")
        or decoder_config.get("patch_size", 512)
    )

    input_resolutions = decoder_config.get("input_resolutions", None)
    if input_resolutions is not None and isinstance(input_resolutions, (list, tuple)):
        input_resolutions = tuple(tuple(size) for size in input_resolutions)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "4class_j")
    )
    
    sde_block = (
        model_config.get("encoder").get("sde_block", ("Full", "Full", "Full"))
    )

    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")

    num_gland_classes = heads_config.get("segmentation", {}).get("num_gland_classes", None)
    num_cell_classes = heads_config.get("segmentation", {}).get("num_cell_classes", None)
    num_classes = heads_config.get("segmentation", {}).get("num_classes", model_config.get("num_classes", None))
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    predict_flow = (
        heads_config.get("flow", {}).get("enabled", False)
        or model_config.get("predict_flow", False)
        or config.get("predict_flow", False)
        or "flow" in str(approach).lower()
    )
    multitask = bool(model_config.get("multitask", True))
    classification = heads_config.get("classification", {}).get("enabled")
    if classification is None:
        ds_name = config.get("dataset", {}).get("name", "").lower()
        task = config.get("model", {}).get("task", "").lower()
        if ds_name in ("glas", "monuseg") or task in ("glas", "monuseg"):
            classification = False
        else:
            classification = bool(model_config.get("multitask", False) or ds_name in ("monusac", "multitask") or task == "monusac")

    return SwinCrossAttentionModel(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        geometric_in_channels=geom_config.get("in_channels", in_channels),
        geometric_encoder_channels=geom_channels,
        decoder_channels=decoder_channels,
        skip_channels=skip_channels,
        dim=decoder_config.get("dim", 128),
        depth=decoder_config.get("depth", 2),
        num_heads=decoder_config.get("num_heads", 4),
        window_size=decoder_config.get("window_size", 8),
        mlp_ratio=decoder_config.get("mlp_ratio", 4.0),
        qkv_bias=decoder_config.get("qkv_bias", True),
        drop=decoder_config.get("drop", 0.0),
        attn_drop=decoder_config.get("attn_drop", 0.0),
        drop_path=decoder_config.get("drop_path", 0.0),
        r=tuple(decoder_config.get("r", (16, 16, 8))),
        patch_size=patch_size,
        input_resolutions=input_resolutions,
        appearance_channels=decoder_config.get("appearance_channels", None),
        approach=approach,
        num_classes=num_classes,
        num_gland_classes=num_gland_classes,
        num_cell_classes=num_cell_classes,
        num_classification_classes=num_classification_classes,
        predict_flow=predict_flow,
        classification=classification,
        multitask=multitask,
        sde_block=sde_block,
        bottleneck_kernel=bottleneck_kernel,
    )


def build_msda_fusion(config: Dict[str, Any]) -> ModelMSDA:
    """Instantiates ModelMSDA with Multi-Scale Deformable Attention fusion decoder."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    geom_config = model_config.get("geometric_encoder", {})
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))
    geom_channels = tuple(geom_config.get("encoder_channels", encoder_channels))
    decoder_channels = tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64)))
    skip_channels = tuple(decoder_config.get("skip_channels", (128, 128, 64)))

    r = decoder_config.get("r", (16, 16, 16))
    if isinstance(r, list):
        r = tuple(r)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "4class_j")
    )

    num_gland_classes = heads_config.get("segmentation", {}).get("num_gland_classes", None)
    num_cell_classes = heads_config.get("segmentation", {}).get("num_cell_classes", None)
    num_classes = heads_config.get("segmentation", {}).get("num_classes", model_config.get("num_classes", None))
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    predict_flow = (
        heads_config.get("flow", {}).get("enabled", False)
        or model_config.get("predict_flow", False)
        or config.get("predict_flow", False)
        or "flow" in str(approach).lower()
    )

    multitask = bool(model_config.get("multitask", True))
    classification = heads_config.get("classification", {}).get("enabled")
    if classification is None:
        ds_name = config.get("dataset", {}).get("name", "").lower()
        task = config.get("model", {}).get("task", "").lower()
        if ds_name in ("glas", "monuseg") or task in ("glas", "monuseg"):
            classification = False
        else:
            classification = bool(model_config.get("multitask", False) or ds_name in ("monusac", "multitask") or task == "monusac")

    aux_encoder = (
        model_config.get("aux_encoder")
        or model_config.get("encoder_type")
        or ("edgemap" if "edgemap" in str(model_config.get("name", "")).lower() else "geometric")
    )

    edge_config = model_config.get("edgemap_encoder", model_config.get("encoder", {}))
    edgemap_in_channels = edge_config.get("in_channels", in_channels)
    edgemap_encoder_channels = tuple(edge_config.get("encoder_channels", encoder_channels))

    use_edgemap = bool(
        model_config.get("use_edgemap", False)
        or aux_encoder == "edgemap"
        or "edgemap" in str(model_config.get("name", "")).lower()
    )
    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")
    return ModelMSDA(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        geometric_in_channels=geom_config.get("in_channels", in_channels),
        geometric_encoder_channels=geom_channels,
        edgemap_in_channels=edgemap_in_channels,
        edgemap_encoder_channels=edgemap_encoder_channels,
        decoder_channels=decoder_channels,
        skip_channels=skip_channels,
        embed_dim=decoder_config.get("embed_dim", 128),
        num_heads=decoder_config.get("num_heads", 4),
        num_points=decoder_config.get("num_points", 4),
        r=r,
        dropout=decoder_config.get("dropout", 0.0),
        aux_encoder=aux_encoder,
        use_edgemap=use_edgemap,
        approach=approach,
        num_classes=num_classes,
        num_gland_classes=num_gland_classes,
        num_cell_classes=num_cell_classes,
        num_classification_classes=num_classification_classes,
        predict_flow=predict_flow,
        classification=classification,
        multitask=multitask,
        bottleneck_kernel=bottleneck_kernel,
    )


def build_sde_conv_decoder(config: Dict[str, Any]) -> SDEConvModel:
    """Instantiates Image-Only SDEConvModel with SDE upsampling and two convolutions."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", model_config.get("image_encoder", {}))
    decoder_config = model_config.get("decoder", {})
    heads_config = model_config.get("heads", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))
    decoder_channels = tuple(decoder_config.get("decoder_channels", (256, 128, 128, 64)))
    skip_channels = tuple(decoder_config.get("skip_channels", (128, 128, 64)))

    sde_block = decoder_config.get("sde_block", ("SE_only", "Full", "Full"))
    if isinstance(sde_block, list):
        sde_block = tuple(sde_block)

    r = decoder_config.get("r", (16, 16, 8))
    if isinstance(r, list):
        r = tuple(r)

    approach = (
        model_config.get("approach")
        or heads_config.get("approach")
        or config.get("approach", "4class_j")
    )

    num_classes = heads_config.get("segmentation", {}).get("num_classes", model_config.get("num_classes", None))
    num_classification_classes = heads_config.get("classification", {}).get("num_classes", 5)
    predict_flow = (
        heads_config.get("flow", {}).get("enabled", False)
        or model_config.get("predict_flow", False)
        or config.get("predict_flow", False)
        or "flow" in str(approach).lower()
    )
    
    multitask = bool(model_config.get("multitask", False))
    classification = heads_config.get("classification", {}).get("enabled")
    if classification is None:
        ds_name = config.get("dataset", {}).get("name", "").lower()
        task = config.get("model", {}).get("task", "").lower()
        if ds_name in ("glas", "monuseg") or task in ("glas", "monuseg"):
            classification = False
        else:
            classification = bool(model_config.get("multitask", False) or ds_name in ("monusac", "multitask") or task == "monusac")

    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")

    return SDEConvModel(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        image_sde_r=encoder_config.get("sde_r", 3),
        image_sde_block=image_sde_block,
        image_sd_conv_type=image_sd_conv_type,
        bottleneck_kernel=bottleneck_kernel,
        decoder_channels=decoder_channels,
        skip_channels=skip_channels,
        sde_block=sde_block,
        r=r,
        approach=approach,
        num_classes=num_classes,
        num_classification_classes=num_classification_classes,
        predict_flow=predict_flow,
        classification=classification,
        multitask=multitask,
    )


def print_model_hyperparameters(
    model: nn.Module,
    config: Optional[Dict[str, Any]] = None,
    print_config: bool = True,
) -> None:
    """
    Prints loaded configuration and detailed model hyperparameters including
    parameter counts, architectural hyperparameters, and training/optimization specs.
    """
    cfg = config if config is not None else getattr(model, "_config", {})
    if not isinstance(cfg, dict):
        cfg = {}

    # 1. Print Config File
    if print_config and cfg:
        print("\n" + "=" * 80)
        print("                           LOADED CONFIGURATION FILE")
        print("=" * 80)
        try:
            print(yaml.dump(cfg, sort_keys=False, default_flow_style=False, indent=2).strip())
        except Exception:
            import pprint
            pprint.pprint(cfg)
        print("=" * 80)

    # 2. Compute Parameter Counts
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    frozen_buffers = sum(b.numel() for b in model.buffers())
    total_non_trainable = frozen_params + frozen_buffers
    total_model_elements = total_params + frozen_buffers

    model_cfg = cfg.get("model", {})
    encoder_cfg = model_cfg.get("encoder", model_cfg.get("image_encoder", {}))
    geom_cfg = model_cfg.get("geometric_encoder", {})
    decoder_cfg = model_cfg.get("decoder", {})
    heads_cfg = model_cfg.get("heads", {})
    train_cfg = cfg.get("training", {})
    opt_cfg = cfg.get("optimizer", {})
    sched_cfg = cfg.get("scheduler", {})
    loss_cfg = cfg.get("loss", {})

    # 3. Print Model Hyperparameters
    print("\n" + "=" * 80)
    print("                      MODEL HYPERPARAMETERS & SPECIFICATIONS")
    print("=" * 80)
    print(f"Model Class:              {model.__class__.__name__}")
    print(f"Configuration Name:       {model_cfg.get('name', 'N/A')}")
    print(f"Total Parameters:         {total_params:,}")
    print(f"Trainable Parameters:     {trainable_params:,}")
    if frozen_buffers > 0:
        print(f"Non-Trainable Parameters: {total_non_trainable:,} ({frozen_params:,} frozen weights + {frozen_buffers:,} frozen structural buffers/kernels)")
    else:
        print(f"Non-Trainable Parameters: {total_non_trainable:,}")
    print("-" * 80)
    print("Architectural Hyperparameters:")
    print(f"  - Task / Dataset:       {model_cfg.get('task', cfg.get('dataset', {}).get('name', 'N/A'))}")
    print(f"  - Approach / Method:    {model_cfg.get('approach', getattr(model, 'approach', 'N/A'))}")
    print(f"  - Multi-Task Mode:      {model_cfg.get('multitask', getattr(model, 'multitask', False))}")

    in_ch = encoder_cfg.get("in_channels", 3)
    enc_ch = encoder_cfg.get("encoder_channels", [64, 128, 128, 256])
    sde_r = encoder_cfg.get("sde_r", 3)
    enc_sde_blk = _resolve_encoder_sde_block(model_cfg, encoder_cfg, default="Full")
    enc_sd_conv = _resolve_encoder_sd_conv_type(model_cfg, encoder_cfg, default="learned")
    print(f"  - Image Encoder:        in_channels={in_ch}, channels={list(enc_ch)}, sde_r={sde_r}, sde_block={enc_sde_blk}, sd_conv_type={enc_sd_conv}")

    if hasattr(model, "geometric_encoder") and model.geometric_encoder is not None:
        geom_in_ch = geom_cfg.get("in_channels", in_ch)
        geom_ch = geom_cfg.get("encoder_channels", enc_ch)
        print(f"  - Geometric Encoder:    in_channels={geom_in_ch}, channels={list(geom_ch)}")
    else:
        print(f"  - Geometric Encoder:    None (Image-Only Architecture)")

    if (
        (hasattr(model, "edge_encoder") and model.edge_encoder is not None)
        or (hasattr(model, "edgemap_encoder") and model.edgemap_encoder is not None)
    ):
        edge_cfg = model_cfg.get("edgemap_encoder") or model_cfg.get("edge_encoder") or {}
        edge_in_ch = edge_cfg.get("in_channels", in_ch)
        edge_ch = edge_cfg.get("encoder_channels", enc_ch)
        print(f"  - EdgeMap Encoder:      in_channels={edge_in_ch}, channels={list(edge_ch)}")

    bottleneck_k = _resolve_bottleneck_kernel(
        model_cfg,
        encoder_cfg,
        default=getattr(model, "bottleneck_kernel", 1),
    )
    print(f"  - Bottleneck Kernel:    {bottleneck_k}")

    dec_ch = decoder_cfg.get("decoder_channels", [256, 128, 128, 64])
    skip_ch = decoder_cfg.get("skip_channels", [128, 128, 64])
    print(f"  - Decoder Channels:     {list(dec_ch)}")
    print(f"  - Skip Channels:        {list(skip_ch)}")

    has_attention_fusion = False
    for dec_attr in ["decoder", "gland_decoder", "cell_seg_decoder", "cell_class_decoder", "monusac_decoder"]:
        dec_obj = getattr(model, dec_attr, None)
        if dec_obj is not None and hasattr(dec_obj, "bottleneck_fusion"):
            has_attention_fusion = True
            break

    if has_attention_fusion:
        embed_dim = decoder_cfg.get("embed_dim", getattr(model, "embed_dim", 128))
        num_heads = decoder_cfg.get("num_heads", getattr(model, "num_heads", 4))
        dropout = decoder_cfg.get("dropout", 0.0)
        pooled_sizes = decoder_cfg.get("pooled_sizes", [[16, 16], [16, 16], [32, 32], [32, 32]])
        print(f"  - Attention Fusion:     embed_dim={embed_dim}, num_heads={num_heads}, dropout={dropout}")
        print(f"  - Spatial Pooling:      {pooled_sizes}")
    else:
        print(f"  - Attention Fusion:     None (Pure SDE Skip Upsampling + 2 Convolutions per stage)")

    sde_block = decoder_cfg.get("sde_block", ["Full", "Full", "Full"])
    r = decoder_cfg.get("r", [16, 16, 8])
    print(f"  - SDE Blocks:           {list(sde_block) if isinstance(sde_block, (list, tuple)) else sde_block} with r={list(r) if isinstance(r, (list, tuple)) else r}")

    if heads_cfg:
        print(f"  - Heads Configuration:  {heads_cfg}")
    else:
        num_classes = model_cfg.get("num_classes", getattr(model, "num_classes", "N/A"))
        predict_flow = model_cfg.get("predict_flow", getattr(model, "predict_flow", False))
        classification = model_cfg.get("classification", getattr(model, "classification", False))
        print(f"  - Heads:                classes={num_classes}, predict_flow={predict_flow}, classification={classification}")

    if train_cfg or opt_cfg or sched_cfg or loss_cfg:
        print("-" * 80)
        print("Training & Optimization Hyperparameters:")
        if train_cfg:
            print(f"  - Training:             epochs={train_cfg.get('epochs')}, batch_size={train_cfg.get('batch_size')}, grad_accum={train_cfg.get('gradient_accumulation_steps', 1)}")
        if opt_cfg:
            print(f"  - Optimizer:            {opt_cfg.get('name', 'Adam')} (lr={opt_cfg.get('learning_rate', opt_cfg.get('lr'))}, weight_decay={opt_cfg.get('weight_decay')})")
        if sched_cfg:
            print(f"  - Scheduler:            {sched_cfg.get('name', 'None')} (T_max={sched_cfg.get('T_max', sched_cfg.get('t_max'))}, eta_min={sched_cfg.get('eta_min')})")
        if loss_cfg:
            print(f"  - Loss Configuration:   name={loss_cfg.get('name', 'single')}")
            for lk, lv in loss_cfg.items():
                if lk != "name" and not isinstance(lv, dict):
                    print(f"    * {lk}: {lv}")

    print("=" * 80 + "\n")


def build_sdenetfusion_pointgrad(config: Dict[str, Any]) -> nn.Module:
    """Instantiates the standalone SDENetFusionPointGradModel with config parameters."""
    model_config = config.get("model", {})
    encoder_config = model_config.get("encoder", {})
    edge_config = model_config.get("edge_encoder", model_config.get("edgemap_encoder", {}))
    geom_config = model_config.get("geometric_encoder", {})
    heads_config = model_config.get("heads", {})
    decoder_config = model_config.get("decoder", {})

    in_channels = encoder_config.get("in_channels", 3)
    encoder_channels = tuple(encoder_config.get("encoder_channels", (64, 128, 128, 256)))
    num_classes = heads_config.get("segmentation", {}).get("num_classes", model_config.get("num_classes", 1))
    num_heads = decoder_config.get("num_heads", 4)

    kwargs = {}
    if "decoder_channels" in decoder_config:
        kwargs["decoder_channels"] = tuple(decoder_config["decoder_channels"])
    if "skip_channels" in decoder_config:
        kwargs["skip_channels"] = tuple(decoder_config["skip_channels"])
    if "edge_channels" in decoder_config:
        kwargs["edge_channels"] = tuple(decoder_config["edge_channels"])
    if "geometric_channels" in decoder_config:
        kwargs["geometric_channels"] = tuple(decoder_config["geometric_channels"])
    if "embed_dim" in decoder_config:
        kwargs["embed_dim"] = decoder_config["embed_dim"]
    if "r" in decoder_config:
        kwargs["r"] = tuple(decoder_config["r"])
    if "pooled_sizes" in decoder_config:
        kwargs["pooled_sizes"] = tuple(tuple(size) for size in decoder_config["pooled_sizes"])
    if "dropout" in decoder_config:
        kwargs["dropout"] = decoder_config["dropout"]

    if "in_channels" in edge_config:
        kwargs["edge_in_channels"] = edge_config["in_channels"]
    if "encoder_channels" in edge_config:
        kwargs["edge_encoder_channels"] = tuple(edge_config["encoder_channels"])
    if "in_channels" in geom_config:
        kwargs["geometric_in_channels"] = geom_config["in_channels"]
    if "encoder_channels" in geom_config:
        kwargs["geometric_encoder_channels"] = tuple(geom_config["encoder_channels"])

    bottleneck_kernel = _resolve_bottleneck_kernel(model_config, encoder_config, default=1)
    image_sde_block = _resolve_encoder_sde_block(model_config, encoder_config, default="Full")
    image_sd_conv_type = _resolve_encoder_sd_conv_type(model_config, encoder_config, default="learned")
    kwargs["bottleneck_kernel"] = bottleneck_kernel
    kwargs["image_sde_block"] = image_sde_block
    kwargs["image_sd_conv_type"] = image_sd_conv_type

    return SDENetFusionPointGradModel(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        num_classes=num_classes,
        num_heads=num_heads,
        **kwargs,
    )


def _setup_model_hyperparameters_printer(model: nn.Module, config: Dict[str, Any]) -> None:
    """Attaches print_hyperparameters method and configuration to model instance."""
    model._config = config
    model.print_hyperparameters = types.MethodType(
        lambda self, print_config=True: print_model_hyperparameters(
            self, getattr(self, "_config", None), print_config=print_config
        ),
        model,
    )


def build_model(config: Dict[str, Any]) -> nn.Module:
    """Universal model builder routing concat_downsample_attention vs swin_cross_attention vs masked decoders vs edgemap vs msda."""
    model_cfg = config.get("model", {})
    model_name = str(model_cfg.get("name", "concat_downsample_attention")).lower().strip()
    decoder_type = str(model_cfg.get("decoder_type", "")).lower().strip()
    encoder_type = str(model_cfg.get("encoder_type", "")).lower().strip()

    if (
        ("edgemap" in model_name and "geometric" in model_name and "two_decoders" in model_name)
        or ("trimodal" in model_name and "two_decoders" in model_name)
    ):
        model = build_concat_downsample_edgemap_geometric_two_decoders(config)
    elif "geometric" in model_name and "two_decoders" in model_name:
        model = build_concat_downsample_geometric_two_decoders(config)
    elif "edgemap" in model_name and "two_decoders" in model_name:
        model = build_concat_downsample_edgemap_two_decoders(config)
    elif "two_decoders" in model_name:
        model = build_sde_conv_two_decoders(config)
    elif "sdenetfusion" in model_name or "sdenet_fusion" in model_name:
        model = build_sdenetfusion_pointgrad(config)
    elif "sde_conv" in model_name or "image_only" in model_name or "sde_unet" in model_name or decoder_type in ("sde_conv", "sde_only", "image_only", "sde_decoder"):
        model = build_sde_conv_decoder(config)
    elif (
        ("edgemap" in model_name and "geometric" in model_name and "masked" in model_name)
        or ("trimodal" in model_name and "masked" in model_name)
    ):
        model = build_concat_downsample_edgemap_geometric_masked_decoders(config)
    elif (
        ("edgemap" in model_name and "geometric" in model_name)
        or "trimodal" in model_name
        or "tri_modal" in model_name
        or ("edgemap_encoder" in model_cfg and "geometric_encoder" in model_cfg)
    ):
        model = build_concat_downsample_edgemap_geometric(config)
    elif "edgemap" in model_name or encoder_type == "edgemap" or "edgemap_encoder" in model_cfg:
        model = build_concat_downsample_edgemap(config)
    elif decoder_type in ("decoupled", "masked", "split") or any(k in model_name for k in ["masked", "split", "decoupled"]):
        model = build_concat_downsample_masked_decoders(config)
    elif decoder_type == "swin" or "swin" in model_name:
        model = build_swin_cross_attention(config)
    else:
        model = build_concat_downsample_attention(config)

    # Attach hyperparameters printing method to model and print config + hyperparameters
    _setup_model_hyperparameters_printer(model, config)
    model.print_hyperparameters(print_config=True)

    return model


MODEL_BUILDERS = {
    "binary": build_binary_model,
    "4class_j": build_4class_model,
    "flow": build_flow_model,
    "phenotype": build_phenotype_model,
    "multitask_shared": build_multitask_model,
    "concat_downsample_attention": build_concat_downsample_attention,
    "concat_downsample_edgemap": build_concat_downsample_edgemap,
    "concat_downsample_edgemap_geometric": build_concat_downsample_edgemap_geometric,
    "concat_downsample_edgemap_geometric_masked_decoders": build_concat_downsample_edgemap_geometric_masked_decoders,
    "concat_downsample_edgemap_geometric_two_decoders": build_concat_downsample_edgemap_geometric_two_decoders,
    "concat_downsample_geometric_two_decoders": build_concat_downsample_geometric_two_decoders,
    "concat_downsample_edgemap_two_decoders": build_concat_downsample_edgemap_two_decoders,
    "sde_conv_two_decoders": build_sde_conv_two_decoders,
    "trimodal_concat_downsample_two_decoders": build_concat_downsample_edgemap_geometric_two_decoders,
    "trimodal_concat_downsample_attention": build_concat_downsample_edgemap_geometric,
    "trimodal_concat_downsample_masked_decoders": build_concat_downsample_edgemap_geometric_masked_decoders,
    "swin_cross_attention": build_swin_cross_attention,
    "concat_downsample_masked_decoders": build_concat_downsample_masked_decoders,
    "msda": build_msda_fusion,
    "msda_geometric": build_msda_fusion,
    "msda_edgemap": build_msda_fusion,
    "sde_conv_decoder": build_sde_conv_decoder,
    "image_only_sde": build_sde_conv_decoder,
    "sdenetfusion_pointgrad": build_sdenetfusion_pointgrad,
    "sdenetfusion": build_sdenetfusion_pointgrad,
}


__all__ = [
    "build_model",
    "print_model_hyperparameters",
    "build_sdenetfusion_pointgrad",
    "build_concat_downsample_attention",
    "build_concat_downsample_edgemap",
    "build_concat_downsample_edgemap_geometric",
    "build_swin_cross_attention",
    "build_concat_downsample_masked_decoders",
    "build_msda_fusion",
    "build_sde_conv_decoder",
    "build_concat_downsample_edgemap_geometric_two_decoders",
    "build_concat_downsample_geometric_two_decoders",
    "build_concat_downsample_edgemap_two_decoders",
    "build_sde_conv_two_decoders",
    "ConcatDownsampleModel",
    "ModelMaskedDecoders",
    "ModelEdgeMap",
    "ModelEdgeMapGeometric",
    "ModelEdgeMapGeometricTwoDecoders",
    "ModelGeometricTwoDecoders",
    "ModelEdgeMapTwoDecoders",
    "ModelImageOnlyTwoDecoders",
    "ModelMSDA",
    "SDENetPointGradMSDA",
    "SwinCrossAttentionModel",
    "SDEConvModel",
    "MODEL_BUILDERS",
]
