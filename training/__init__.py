# training/__init__.py
"""
Dedicated Training Engines by Methodology:
  - Binary segmentation: BinaryTrainer
  - 4-Class J-Reg segmentation: JReg4ClassTrainer
  - Flow / HV regression: FlowTrainer
  - Phenotype classification: PhenotypeTrainer
  - Multi-task joint learning: MultiTaskTrainer
"""

from training.trainer_binary import BinaryTrainer
from training.trainer_4class_j import JReg4ClassTrainer
from training.trainer_flow import FlowTrainer
from training.trainer_phenotype import PhenotypeTrainer
from training.trainer_multitask import MultiTaskTrainer
from training.trainer_utils import format_loss_components, parse_model_outputs, resolve_task_target

__all__ = [
    "BinaryTrainer",
    "JReg4ClassTrainer",
    "FlowTrainer",
    "PhenotypeTrainer",
    "MultiTaskTrainer",
    "format_loss_components",
    "parse_model_outputs",
    "resolve_task_target",
]
