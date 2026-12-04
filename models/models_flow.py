# models/models_flow.py
"""
Dedicated Model Architecture for Flow (HV Gradient Map Regression) Segmentation.
Outputs:
  - seg_logits: [B, 1, H, W] binary foreground logits
  - flow_map:   [B, 2, H, W] normalized 2D horizontal/vertical gradient flow vectors
"""

from typing import Dict, Any, Tuple, Union
import torch
import torch.nn as nn

from models.concat_downsample_attention.model import Model


class FlowRegressionModel(Model):
    """
    Dedicated Flow / HoVer-Net Style Regression Network.
    Dual prediction branches:
      1. Binary Segmentation Head (1 channel)
      2. Flow Vector Regression Head (2 channels: H, V)
    """
    def __init__(self, **kwargs):
        kwargs["approach"] = "flow"
        kwargs["num_classes"] = 1
        kwargs["predict_flow"] = True
        kwargs["classification"] = False
        super().__init__(**kwargs)


def build_flow_model(config: Dict[str, Any]) -> nn.Module:
    """Builds a dedicated flow regression model from config dict."""
    m_cfg = config.get("model", {})
    enc_cfg = m_cfg.get("encoder", {})
    dec_cfg = m_cfg.get("decoder", {})

    use_edgemap = "edgemap" in m_cfg.get("name", "").lower() or "edgemap_encoder" in m_cfg

    kwargs = {
        "in_channels": enc_cfg.get("in_channels", 3),
        "encoder_channels": tuple(enc_cfg.get("encoder_channels", (64, 128, 128, 256))),
        "decoder_channels": tuple(dec_cfg.get("decoder_channels", (256, 128, 128, 64))),
        "skip_channels": tuple(dec_cfg.get("skip_channels", (128, 128, 64))),
        "embed_dim": dec_cfg.get("embed_dim", 128),
        "num_heads": dec_cfg.get("num_heads", 4),
        "dropout": dec_cfg.get("dropout", 0.0),
        "use_edgemap": use_edgemap,
        "image_sde_block": enc_cfg.get("sde_block", m_cfg.get("image_sde_block", "Full")),
        "image_sd_conv_type": enc_cfg.get("sd_conv_type", enc_cfg.get("conv_type", m_cfg.get("image_sd_conv_type", "learned"))),
    }
    bottleneck_kernel = enc_cfg.get("bottleneck_kernel", m_cfg.get("bottleneck_kernel"))
    if bottleneck_kernel is not None:
        kwargs["bottleneck_kernel"] = bottleneck_kernel
    if "sde_block" in dec_cfg:
        kwargs["sde_block"] = tuple(dec_cfg["sde_block"])
    if "r" in dec_cfg:
        kwargs["r"] = tuple(dec_cfg["r"])
    if "pooled_sizes" in dec_cfg:
        kwargs["pooled_sizes"] = tuple(tuple(s) for s in dec_cfg["pooled_sizes"])

    return FlowRegressionModel(**kwargs)
