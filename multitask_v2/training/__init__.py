# training/__init__.py
"""Dedicated Multi-Task Training Engine."""

from training.trainer_multitask import MultiTaskTrainer
from training.trainer_utils import (
    format_loss_components,
    parse_model_outputs,
    resolve_task_target,
)

__all__ = [
    "MultiTaskTrainer",
    "format_loss_components",
    "parse_model_outputs",
    "resolve_task_target",
]
