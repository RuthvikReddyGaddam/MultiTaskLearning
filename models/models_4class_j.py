# models/models_4class_j.py
"""
Dedicated Model Architecture for 4-Class J-Regularization Segmentation.
Outputs 4-channel logits [B, 4, H, W]:
  Channel 0: Background
  Channel 1: Interior Core
  Channel 2: Touching Boundary
  Channel 3: Gap (Bottom-hat valleys)
"""

from typing import Dict, Any, Optional
import torch
import torch.nn as nn

from models.concat_downsample_attention.model import Model


class JReg4ClassModel(Model):
    """
    Dedicated 4-Class J-Reg Network.
    Outputs [B, 4, H, W] 4-channel logits (+ optional [B, 5, H, W] phenotype logits if classification enabled).
    """
    def __init__(self, **kwargs):
        kwargs.setdefault("approach", "4class_j")
        kwargs.setdefault("num_classes", 4)
        kwargs.setdefault("predict_flow", False)
        super().__init__(**kwargs)


def build_4class_model(config: Dict[str, Any]) -> nn.Module:
    """Builds a dedicated 4-class J-reg model from config dict."""
    m_cfg = config.get("model", {})
    enc_cfg = m_cfg.get("encoder", {})
    dec_cfg = m_cfg.get("decoder", {})
    heads_cfg = m_cfg.get("heads", {})

    use_edgemap = "edgemap" in m_cfg.get("name", "").lower() or "edgemap_encoder" in m_cfg
    classification = heads_cfg.get("classification", {}).get("enabled")
    if classification is None:
        ds_name = config.get("dataset", {}).get("name", "").lower()
        task = m_cfg.get("task", "").lower()
        classification = (ds_name == "monusac" or task == "monusac")

    num_classes = heads_cfg.get("segmentation", {}).get("num_classes", 4)
    num_classification_classes = heads_cfg.get("classification", {}).get("num_classes", 5)

    kwargs = {
        "in_channels": enc_cfg.get("in_channels", 3),
        "encoder_channels": tuple(enc_cfg.get("encoder_channels", (64, 128, 128, 256))),
        "decoder_channels": tuple(dec_cfg.get("decoder_channels", (256, 128, 128, 64))),
        "skip_channels": tuple(dec_cfg.get("skip_channels", (128, 128, 64))),
        "embed_dim": dec_cfg.get("embed_dim", 128),
        "num_heads": dec_cfg.get("num_heads", 4),
        "dropout": dec_cfg.get("dropout", 0.0),
        "use_edgemap": use_edgemap,
        "classification": classification,
        "num_classes": num_classes,
        "num_classification_classes": num_classification_classes,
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

    return JReg4ClassModel(**kwargs)
