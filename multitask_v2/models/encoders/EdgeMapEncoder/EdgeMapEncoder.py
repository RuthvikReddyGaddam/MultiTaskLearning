# models/encoders/EdgeMapEncoder/EdgeMapEncoder.py
"""
Backward compatibility re-export module for EdgeMapEncoder.
Original implementation is unified in models.encoders.edgemap_encoder.
"""

from models.encoders.edgemap_encoder import (
    BasicBlock,
    ResidualBlock,
    EdgeMapEncoder,
    ColorStructureTensor,
    color_structure_tensor_edges,
    edges_from_grads,
    remap_edges,
)

__all__ = [
    "BasicBlock",
    "ResidualBlock",
    "EdgeMapEncoder",
    "ColorStructureTensor",
    "color_structure_tensor_edges",
    "edges_from_grads",
    "remap_edges",
]
