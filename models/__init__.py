# models/__init__.py
"""
Models package organized by training approach:
  - Binary segmentation: BinarySegmentationModel, build_binary_model
  - 4-Class J-Reg segmentation: JReg4ClassModel, build_4class_model
  - Flow / HV regression: FlowRegressionModel, build_flow_model
  - Phenotype classification: PhenotypeClassificationModel, build_phenotype_model
  - Multi-task joint learning: MultiTaskSharedModel, MultiTaskMaskedDecodersModel, build_multitask_model
"""

from models.models_binary import BinarySegmentationModel, build_binary_model
from models.models_4class_j import JReg4ClassModel, build_4class_model
from models.models_flow import FlowRegressionModel, build_flow_model
from models.models_phenotype import PhenotypeClassificationModel, build_phenotype_model
from models.models_multitask import (
    MultiTaskSharedModel,
    MultiTaskMaskedDecodersModel,
    build_multitask_model,
)
from models.sde_conv_decoder import (
    Model as SDEConvModel,
    SDEDecoder,
    SDEUpBlock,
)

__all__ = [
    "BinarySegmentationModel",
    "build_binary_model",
    "JReg4ClassModel",
    "build_4class_model",
    "FlowRegressionModel",
    "build_flow_model",
    "PhenotypeClassificationModel",
    "build_phenotype_model",
    "MultiTaskSharedModel",
    "MultiTaskMaskedDecodersModel",
    "build_multitask_model",
    "SDEConvModel",
    "SDEDecoder",
    "SDEUpBlock",
]
