"""
omnipose_flow_generator.py
Standalone adapter to compute PyTorch-ready flow fields from 2D instance masks.
"""

import numpy as np
import torch
import torch.nn.functional as F
from omnipose.core import masks_to_flows


def generate_omnipose_flows(
    instance_mask: np.ndarray,
    pad: int = 1,
    per_instance: bool = True,
    smooth: bool = False,
    normalize: bool = False,
    use_gpu: bool = False,
    gaussian_sigma: float = 0.0,
) -> dict:
    """
    Computes medial-axis flow maps using Omnipose.

    Args:
        instance_mask (np.ndarray): 2D integer array [H, W] of instance IDs.
        pad (int): 0-padding width added to borders.
                   CRITICAL: pad >= 1 closes borders for cut-off edge objects.
        per_instance (bool): If True, computes flow per instance independently.
                             Prevents giant objects from suppressing small ones.
        smooth (bool): If True, applies iterative heat diffusion.
                       CRITICAL: Set to False for large structures (>100px)
                       to prevent zero-gradient dead zones.
        normalize (bool): If True, unit-normalizes vector magnitudes in Omnipose.
        use_gpu (bool): Compute on GPU if available.
        gaussian_sigma (float): Kept for API compatibility (unused).

    Returns:
        dict:
            - "flow_xy": np.ndarray [2, H, W] (channel 0 = Fx, channel 1 = Fy)
            - "flow_yx": np.ndarray [2, H, W] (channel 0 = Fy, channel 1 = Fx)
            - "distance": np.ndarray [H, W] (Euclidean distance transform)
            - "foreground": np.ndarray [1, H, W] (float32 binary mask: mask > 0)
    """
    labels = np.asarray(instance_mask)
    if labels.ndim != 2:
        raise ValueError(f"Expected 2D array [H, W], got shape {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"Instance mask must be integer type, got {labels.dtype}")

    H, W = labels.shape
    unique_ids = np.unique(labels)
    unique_ids = unique_ids[unique_ids > 0]

    # Initialize outputs
    flow_yx_total = np.zeros((2, H, W), dtype=np.float32)
    dist_total = np.zeros((H, W), dtype=np.float32)

    if len(unique_ids) == 0:
        flow_xy_total = np.zeros((2, H, W), dtype=np.float32)
        fg_mask = np.zeros((1, H, W), dtype=np.float32)
        return {
            "flow_xy": flow_xy_total,
            "flow_yx": flow_yx_total,
            "distance": dist_total,
            "foreground": fg_mask,
        }

    # Helper function to call Omnipose with optional boundary padding
    def _solve_single_mask(mask_2d):
        if pad > 0:
            padded_mask = np.pad(mask_2d, pad, mode="constant", constant_values=0)
        else:
            padded_mask = mask_2d

        padded_mask = padded_mask.astype(np.int32, copy=True)

        # omnipose.core.masks_to_flows returns 5 outputs:
        # (processed_labels, raw_dist, boundary, smooth_field, flow_yx)
        _, raw_dist, _, _, flow_yx = masks_to_flows(
            padded_mask,
            dists=None,
            omni=True,
            dim=2,
            use_gpu=use_gpu,
            smooth=smooth,
            normalize=normalize,
        )

        # Ensure arrays are on CPU numpy
        if isinstance(raw_dist, torch.Tensor):
            raw_dist = raw_dist.cpu().numpy()
        if isinstance(flow_yx, torch.Tensor):
            flow_yx = flow_yx.cpu().numpy()

        # Unpad back to original size
        if pad > 0:
            raw_dist = raw_dist[pad:-pad, pad:-pad]
            flow_yx = flow_yx[:, pad:-pad, pad:-pad]

        return np.asarray(raw_dist, dtype=np.float32), np.asarray(flow_yx, dtype=np.float32)

    if per_instance:
        # Process each instance in its local bounding box for speed and scale-independence
        for inst_id in unique_ids:
            inst_binary = (labels == inst_id).astype(np.int32)
            y_indices, x_indices = np.where(inst_binary > 0)
            ymin, ymax = y_indices.min(), y_indices.max() + 1
            xmin, xmax = x_indices.min(), x_indices.max() + 1

            sub_mask = inst_binary[ymin:ymax, xmin:xmax]
            sub_dist, sub_flow_yx = _solve_single_mask(sub_mask)

            mask_patch = sub_mask > 0
            dist_total[ymin:ymax, xmin:xmax][mask_patch] = sub_dist[mask_patch]
            flow_yx_total[0, ymin:ymax, xmin:xmax][mask_patch] = sub_flow_yx[0][mask_patch]
            flow_yx_total[1, ymin:ymax, xmin:xmax][mask_patch] = sub_flow_yx[1][mask_patch]
    else:
        dist_total, flow_yx_total = _solve_single_mask(labels)

    # Clean sub-precision numerical floating-point noise
    mag = np.linalg.norm(flow_yx_total, axis=0)
    noise_mask = (mag < 1e-5) | (labels == 0)
    flow_yx_total[:, noise_mask] = 0.0

    # Convert Omnipose [Fy, Fx] -> standard Cartesian/PyTorch [Fx, Fy]
    flow_xy_total = flow_yx_total[[1, 0], :, :].copy()
    fg_mask = (labels > 0).astype(np.float32)[None, :, :]

    return {
        "flow_xy": flow_xy_total,
        "flow_yx": flow_yx_total,
        "distance": dist_total,
        "foreground": fg_mask,
    }


def to_torch_tensors(flow_dict: dict, normalize_unit: bool = False):
    """
    Converts adapter output dictionary to PyTorch batch tensors in (y, x) convention
    (channel 0 = Fy, channel 1 = Fx).
    """
    flow_yx = torch.from_numpy(flow_dict["flow_yx"]).float().unsqueeze(0)   # [1, 2, H, W]
    fg_mask = torch.from_numpy(flow_dict["foreground"]).float().unsqueeze(0) # [1, 1, H, W]

    if normalize_unit:
        flow_yx = F.normalize(flow_yx, p=2, dim=1, eps=1e-6)
        flow_yx = flow_yx * fg_mask

    return flow_yx, fg_mask
