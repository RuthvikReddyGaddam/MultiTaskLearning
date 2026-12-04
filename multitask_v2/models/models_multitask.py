# models/models_multitask.py
"""
Compact Two-Decoder Multi-Task Models for `multitask_v2`:
  - ThreeEncoderTwoDecoderModel (Image + EdgeMap + Geometric)
  - TwoEncoderTwoDecoderModel   (Image + Geometric OR EdgeMap)
"""

from typing import Dict, Any

from models.concat_downsample_attention.model_two_decoders import (
    ThreeEncoderTwoDecoderModel,
    TwoEncoderTwoDecoderModel,
)


def build_multitask_model(config: Dict[str, Any]):
    from scripts.build_models import build_model
    return build_model(config)


__all__ = [
    "ThreeEncoderTwoDecoderModel",
    "TwoEncoderTwoDecoderModel",
    "build_multitask_model",
]
