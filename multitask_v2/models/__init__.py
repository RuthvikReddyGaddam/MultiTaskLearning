# models/__init__.py
"""Multi-task models package (compact 2-model Concat-Downsample-Attention Two-Decoder design)."""

from models.models_multitask import (
    ThreeEncoderTwoDecoderModel,
    TwoEncoderTwoDecoderModel,
    build_multitask_model,
)

__all__ = [
    "ThreeEncoderTwoDecoderModel",
    "TwoEncoderTwoDecoderModel",
    "build_multitask_model",
]
