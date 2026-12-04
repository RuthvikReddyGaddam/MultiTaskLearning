# scripts/build_losses.py
"""
Dedicated Loss Builder for Multi-Task and Single-Task Learning.
Builds combinations of:
  - BCE Loss
  - Dice Loss
  - Topology Loss (with SDF)
  - 4-Class J-Reg Loss
  - 3-Class J-Reg Loss
  - Cell Classification: Cross-Entropy + Multiclass Dice
  - Flow Loss (MSE + Cosine)

Uses a single unified function that figures out the task-specific loss being used.
"""

from typing import Dict, Any, Optional
import torch.nn as nn
from losses.Loss import (
    MultiTaskLoss,
    TaskSpecificLoss,
    build_loss,
    build_task_loss,
    build_multitask_loss,
    JRegLoss,
    WCE_J_SIMPL_Loss,
)

__all__ = [
    "build_loss",
    "build_task_loss",
    "build_multitask_loss",
    "MultiTaskLoss",
    "TaskSpecificLoss",
    "JRegLoss",
    "WCE_J_SIMPL_Loss",
]
