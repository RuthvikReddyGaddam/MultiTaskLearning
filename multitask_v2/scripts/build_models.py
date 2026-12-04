# scripts/build_models.py
"""
Compact Model Builder for `multitask_v2`.
Automatically selects between the two unified two-decoder models based on
which auxiliary encoder blocks are present in `config["model"]`:
  - Both `edgemap_encoder` and `geometric_encoder` -> ThreeEncoderTwoDecoderModel
  - Only `geometric_encoder`                       -> TwoEncoderTwoDecoderModel(aux_encoder_type="geometric")
  - Only `edgemap_encoder`                         -> TwoEncoderTwoDecoderModel(aux_encoder_type="edgemap")
"""

from pathlib import Path
import sys
from typing import Dict, Any
import yaml
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.concat_downsample_attention import (
    ThreeEncoderTwoDecoderModel,
    TwoEncoderTwoDecoderModel,
)


def _parse_pooled_sizes(val, default=((16, 16), (16, 16), (32, 32), (32, 32))):
    if val is None:
        return default
    return tuple(tuple(size) for size in val)


def _parse_decoder_block(
    specific_cfg: Dict[str, Any],
    fallback_cfg: Dict[str, Any],
    default_pooled_key: str,
) -> Dict[str, Any]:
    """Merges a per-decoder YAML block (`gland_decoder` / `cell_decoder`) over optional shared `decoder` defaults."""
    merged = dict(fallback_cfg or {})
    if isinstance(specific_cfg, dict):
        merged.update(specific_cfg)

    default_ps = _parse_pooled_sizes(fallback_cfg.get("pooled_sizes", None) if fallback_cfg else None)
    fallback_specific_ps = _parse_pooled_sizes(
        fallback_cfg.get(default_pooled_key, None) if fallback_cfg else None,
        default=default_ps,
    )
    ps = _parse_pooled_sizes(merged.get("pooled_sizes", None), default=fallback_specific_ps)

    return dict(
        channels=tuple(merged.get("decoder_channels", merged.get("channels", (256, 128, 128, 64)))),
        skip_channels=tuple(merged.get("skip_channels", (128, 128, 64))),
        embed_dim=int(merged.get("embed_dim", 128)),
        num_heads=int(merged.get("num_heads", 4)),
        sde_block=tuple(merged.get("sde_block", ("SE_only", "Full", "Full"))),
        r=tuple(merged.get("r", (16, 16, 8))),
        pooled_sizes=ps,
        dropout=float(merged.get("dropout", 0.1)),
    )


def build_model(config: Dict[str, Any]) -> nn.Module:
    model_cfg = config.get("model", {})
    enc_cfg = model_cfg.get("image_encoder", model_cfg.get("encoder", {}))
    edge_cfg = model_cfg.get("edgemap_encoder")
    geom_cfg = model_cfg.get("geometric_encoder")
    dec_cfg = model_cfg.get("decoder", {})
    gland_dec_raw = model_cfg.get("gland_decoder", {})
    cell_dec_raw = model_cfg.get("cell_decoder", {})
    heads_cfg = model_cfg.get("heads", {})

    in_channels = int(enc_cfg.get("in_channels", 3))
    encoder_channels = tuple(enc_cfg.get("encoder_channels", (64, 128, 128, 256)))

    gland_dec_cfg = _parse_decoder_block(gland_dec_raw, dec_cfg, "gland_pooled_sizes")
    cell_dec_cfg = _parse_decoder_block(cell_dec_raw, dec_cfg, "cell_pooled_sizes")

    seg_heads_cfg = heads_cfg.get("segmentation", {})
    cls_heads_cfg = heads_cfg.get("classification", {})
    flow_heads_cfg = heads_cfg.get("flow", {})

    shared_kwargs = dict(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        decoder_channels=gland_dec_cfg["channels"],
        skip_channels=gland_dec_cfg["skip_channels"],
        embed_dim=gland_dec_cfg["embed_dim"],
        num_heads=gland_dec_cfg["num_heads"],
        sde_block=gland_dec_cfg["sde_block"],
        r=gland_dec_cfg["r"],
        gland_pooled_sizes=gland_dec_cfg["pooled_sizes"],
        cell_pooled_sizes=cell_dec_cfg["pooled_sizes"],
        dropout=gland_dec_cfg["dropout"],
        gland_decoder_cfg=gland_dec_cfg,
        cell_decoder_cfg=cell_dec_cfg,
        image_sde_r=int(enc_cfg.get("sde_r", 3)),
        image_sde_block=str(enc_cfg.get("sde_block", "Full")),
        image_sd_conv_type=str(enc_cfg.get("sd_conv_type", "learned")),
        bottleneck_kernel=int(enc_cfg.get("bottleneck_kernel", 3)),
        num_gland_classes=int(seg_heads_cfg.get("num_gland_classes", 1)),
        num_cell_classes=int(seg_heads_cfg.get("num_cell_classes", 1)),
        num_classification_classes=int(cls_heads_cfg.get("num_classes", 5)),
        gland_head_layers=int(seg_heads_cfg.get("gland_num_layers", 1)),
        cell_seg_head_layers=int(seg_heads_cfg.get("cell_num_layers", 1)),
        cell_flow_head_layers=int(flow_heads_cfg.get("num_layers", 1)),
        cell_class_head_layers=int(cls_heads_cfg.get("num_layers", 2)),
    )

    has_edge = isinstance(edge_cfg, dict) and edge_cfg.get("enabled", True)
    has_geom = isinstance(geom_cfg, dict) and geom_cfg.get("enabled", True)

    if has_edge and has_geom:
        return ThreeEncoderTwoDecoderModel(
            edgemap_in_channels=int(edge_cfg.get("in_channels", in_channels)),
            edgemap_encoder_channels=tuple(edge_cfg.get("encoder_channels", encoder_channels)),
            geometric_in_channels=int(geom_cfg.get("in_channels", in_channels)),
            geometric_encoder_channels=tuple(geom_cfg.get("encoder_channels", encoder_channels)),
            **shared_kwargs,
        )
    if has_geom:
        return TwoEncoderTwoDecoderModel(
            aux_encoder_type="geometric",
            aux_in_channels=int(geom_cfg.get("in_channels", in_channels)),
            aux_encoder_channels=tuple(geom_cfg.get("encoder_channels", encoder_channels)),
            **shared_kwargs,
        )
    if has_edge:
        return TwoEncoderTwoDecoderModel(
            aux_encoder_type="edgemap",
            aux_in_channels=int(edge_cfg.get("in_channels", in_channels)),
            aux_encoder_channels=tuple(edge_cfg.get("encoder_channels", encoder_channels)),
            **shared_kwargs,
        )

    raise ValueError(
        "Config must specify at least one auxiliary encoder block under `model`: "
        "`geometric_encoder`, `edgemap_encoder`, or both."
    )


MODEL_BUILDERS = {
    "three_encoder_two_decoders": build_model,
    "two_encoder_two_decoders": build_model,
    "multitask_two_decoders": build_model,
}


def load_config_and_build_model(config_path: str) -> nn.Module:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return build_model(cfg)
