# models/encoders/EdgeMapEncoder/EdgeMap.py
"""
Backward compatibility re-export module for EdgeMap functions.
Original implementation is unified in models.encoders.edgemap_encoder.
"""

from models.encoders.edgemap_encoder import (
    ColorStructureTensor,
    color_structure_tensor_edges,
    edges_from_grads,
    remap_edges,
)

__all__ = [
    "ColorStructureTensor",
    "color_structure_tensor_edges",
    "edges_from_grads",
    "remap_edges",
]
