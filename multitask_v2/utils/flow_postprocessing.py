"""
Pure Vector-Field Instance Segmentation Post-Processing (Watershed-Free).

Provides two robust vector-field post-processing methods:
1. Method A: Cellpose-Style Pixel Marching (Euler streamline integration toward flow attractors/sinks).
2. Method B: Directional Opposition Cut & Refinement (detecting opposing vectors at contact interfaces,
   cutting boundaries, and refining via flow-directed alignment).
"""

from typing import Optional, Tuple
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt


def _prepare_binary_u8(binary_mask: np.ndarray, prob_thresh: float = 0.5) -> np.ndarray:
    """Safely converts floating probability maps or integer masks to uint8 binary mask {0, 1}."""
    mask_np = np.asarray(binary_mask)
    if np.issubdtype(mask_np.dtype, np.floating) or (mask_np.max() <= 1.0 and np.any((mask_np > 0.0) & (mask_np < 1.0))):
        return (mask_np > prob_thresh).astype(np.uint8)
    return (mask_np > 0).astype(np.uint8)


def _fallback_connected_components(binary_mask: np.ndarray, min_size: int = 10, prob_thresh: float = 0.5) -> np.ndarray:
    """Standard connected components fallback."""
    bin_u8 = _prepare_binary_u8(binary_mask, prob_thresh=prob_thresh)
    if not bin_u8.any():
        return np.zeros_like(bin_u8, dtype=np.int32)
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
    out = np.zeros_like(labels, dtype=np.int32)
    new_id = 1
    for i in range(1, num_cc):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            out[labels == i] = new_id
            new_id += 1
    out[bin_u8 == 0] = 0
    return out


def flow_marching_instances(
    binary_mask: np.ndarray,
    flow_vector: Optional[np.ndarray],
    n_iter: int = 100,
    step: float = 1.0,
    min_size: int = 10,
    peak_min_dist: int = 7,
    prob_thresh: float = 0.5,
    oppose_margin: float = 0.20,
) -> np.ndarray:
    """
    Cellpose-style Euler flow integration toward instance attractors/sinks.
    Prevents artificial cutting/fragmentation of isolated single-spine instances by
    verifying topological divergence cores before splitting touching components.

    Args:
        binary_mask: 2D binary array [H, W] or continuous probability map in [0, 1].
        flow_vector: 3D flow array [2, H, W] in (y, x) convention where flow[0] is Fy and flow[1] is Fx.
        n_iter: Maximum number of Euler integration steps.
        step: Step size along normalized flow direction.
        min_size: Minimum instance area threshold in pixels.
        peak_min_dist: Minimum distance between adjacent attractor peaks.
        prob_thresh: Probability threshold for continuous probability inputs (default 0.5).
        oppose_margin: Margin for detecting opposing flow at true touching boundaries.

    Returns:
        instance_map: 2D array [H, W] with integer instance IDs (1..K, 0=bg).
    """
    bin_u8 = _prepare_binary_u8(binary_mask, prob_thresh=prob_thresh)
    if not bin_u8.any():
        return np.zeros_like(bin_u8, dtype=np.int32)

    if flow_vector is None or flow_vector.ndim != 3 or flow_vector.shape[0] != 2:
        return _fallback_connected_components(bin_u8, min_size=min_size, prob_thresh=prob_thresh)

    H, W = bin_u8.shape
    fy = flow_vector[0].astype(np.float32)
    fx = flow_vector[1].astype(np.float32)

    # Zero out flow outside binary mask
    fx[bin_u8 == 0] = 0.0
    fy[bin_u8 == 0] = 0.0

    mag = np.sqrt(fx**2 + fy**2)
    if float(mag.max()) < 1e-4:
        return _fallback_connected_components(bin_u8, min_size=min_size, prob_thresh=prob_thresh)

    # Normalize vectors inside foreground
    nonzero = (mag > 0.02) & (bin_u8 > 0)
    fx_norm = np.zeros_like(fx)
    fy_norm = np.zeros_like(fy)
    fx_norm[nonzero] = fx[nonzero] / mag[nonzero]
    fy_norm[nonzero] = fy[nonzero] / mag[nonzero]

    # Detect opposing flow cuts across horizontal, vertical, and diagonal axes
    both_x = nonzero[:, :-1] & nonzero[:, 1:]
    opp_x = (fx_norm[:, :-1] < -oppose_margin) & (fx_norm[:, 1:] > oppose_margin) & both_x
    both_y = nonzero[:-1, :] & nonzero[1:, :]
    opp_y = (fy_norm[:-1, :] < -oppose_margin) & (fy_norm[1:, :] > oppose_margin) & both_y
    both_d1 = nonzero[:-1, :-1] & nonzero[1:, 1:]
    v_d1_tl = (fx_norm[:-1, :-1] + fy_norm[:-1, :-1]) / 1.4142
    v_d1_br = (fx_norm[1:, 1:] + fy_norm[1:, 1:]) / 1.4142
    opp_d1 = (v_d1_tl < -oppose_margin) & (v_d1_br > oppose_margin) & both_d1
    both_d2 = nonzero[:-1, 1:] & nonzero[1:, :-1]
    v_d2_tr = (-fx_norm[:-1, 1:] + fy_norm[:-1, 1:]) / 1.4142
    v_d2_bl = (-fx_norm[1:, :-1] + fy_norm[1:, :-1]) / 1.4142
    opp_d2 = (v_d2_tr < -oppose_margin) & (v_d2_bl > oppose_margin) & both_d2

    cut_mask = np.zeros((H, W), dtype=bool)
    cut_mask[:, :-1] |= opp_x
    cut_mask[:, 1:] |= opp_x
    cut_mask[:-1, :] |= opp_y
    cut_mask[1:, :] |= opp_y
    cut_mask[:-1, :-1] |= opp_d1
    cut_mask[1:, 1:] |= opp_d1
    cut_mask[:-1, 1:] |= opp_d2
    cut_mask[1:, :-1] |= opp_d2
    if cut_mask.any():
        cut_mask = cv2.dilate(cut_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))).astype(bool) & (bin_u8 > 0)

    split_mask = (bin_u8 > 0) & (~cut_mask)
    num_cores, core_labels = cv2.connectedComponents(split_mask.astype(np.uint8), connectivity=8)

    num_cc, cc_labels, stats, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
    final_instance_map = np.zeros((H, W), dtype=np.int32)
    next_id = 1

    for c in range(1, num_cc):
        if stats[c, cv2.CC_STAT_AREA] < min_size:
            continue
        c_mask = (cc_labels == c)
        cores_in_c = np.unique(core_labels[c_mask & (core_labels > 0)])

        # If isolated (no opposing flow cuts disconnecting the instance core), preserve as 1 instance
        if len(cores_in_c) <= 1:
            final_instance_map[c_mask] = next_id
            next_id += 1
            continue

        # Multiple touching cores inside this component: Euler trajectory integration
        fg_y, fg_x = np.where(c_mask)
        p_y = fg_y.astype(np.float32).copy()
        p_x = fg_x.astype(np.float32).copy()
        for _ in range(n_iter):
            iy = np.clip(np.round(p_y).astype(np.int32), 0, H - 1)
            ix = np.clip(np.round(p_x).astype(np.int32), 0, W - 1)
            vy = fy_norm[iy, ix]
            vx = fx_norm[iy, ix]
            disp = np.sqrt(vy**2 + vx**2)
            if np.mean(disp) < 0.02:
                break
            p_y = np.clip(p_y + step * vy, 0, H - 1)
            p_x = np.clip(p_x + step * vx, 0, W - 1)

        final_y = np.clip(np.round(p_y).astype(np.int32), 0, H - 1)
        final_x = np.clip(np.round(p_x).astype(np.int32), 0, W - 1)
        term_core = core_labels[final_y, final_x]
        unassigned = (term_core == 0) | (~np.isin(term_core, cores_in_c))
        if np.any(unassigned):
            mask_valid = np.isin(core_labels, cores_in_c)
            _, idx = cv2.distanceTransformWithLabels((~mask_valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
            flat_core = core_labels.flatten()
            term_core[unassigned] = flat_core[idx[final_y[unassigned], final_x[unassigned]] - 1]

        for core_id in cores_in_c:
            pix = (term_core == core_id)
            if np.any(pix):
                final_instance_map[fg_y[pix], fg_x[pix]] = next_id
                next_id += 1

    # Final filter: ensure no instances smaller than min_size survive
    if final_instance_map.max() > 0 and min_size > 1:
        uids, counts = np.unique(final_instance_map, return_counts=True)
        clean_map = np.zeros_like(final_instance_map)
        new_id = 1
        for uid, count in zip(uids, counts):
            if uid == 0:
                continue
            if count >= min_size:
                clean_map[final_instance_map == uid] = new_id
                new_id += 1
        final_instance_map = clean_map

    return final_instance_map


def flow_directional_cut_instances(
    binary_mask: np.ndarray,
    flow_vector: Optional[np.ndarray],
    cos_thresh: float = 0.0,
    min_size: int = 10,
    oppose_margin: float = 0.20,
    refine_step: float = 1.5,
    prob_thresh: float = 0.5,
) -> np.ndarray:
    """
    Directional Opposition Cut & Flow Refinement (Watershed-Free).

    Identifies touching cell/gland boundaries by detecting diverging flow vectors
    where neighboring pixels point away from each other into their respective centers.
    Cuts the diverging boundary line to isolate distinct component cores, then refines
    all boundary pixels along their predicted inward flow trajectories and nearest
    core geodesics.

    Args:
        binary_mask: 2D binary array [H, W] or continuous probability map in [0, 1].
        flow_vector: 3D flow array [2, H, W] in (y, x) convention where flow[0] is Fy and flow[1] is Fx.
        cos_thresh: Cosine similarity threshold for opposing flow pairs (kept for API compatibility).
        min_size: Minimum instance area threshold in pixels.
        oppose_margin: Minimum outward flow projection margin along neighbor step.
        refine_step: Step distance along normalized flow to project boundary pixels into cores.
        prob_thresh: Probability threshold for continuous probability inputs (default 0.5).

    Returns:
        instance_map: 2D array [H, W] with integer instance IDs (1..K, 0=bg).
    """
    bin_u8 = _prepare_binary_u8(binary_mask, prob_thresh=prob_thresh)
    if not bin_u8.any():
        return np.zeros_like(bin_u8, dtype=np.int32)

    if flow_vector is None or flow_vector.ndim != 3 or flow_vector.shape[0] != 2:
        return _fallback_connected_components(bin_u8, min_size=min_size, prob_thresh=prob_thresh)

    H, W = bin_u8.shape
    fy = flow_vector[0].astype(np.float32)
    fx = flow_vector[1].astype(np.float32)

    # Zero out flow outside binary mask
    fx[bin_u8 == 0] = 0.0
    fy[bin_u8 == 0] = 0.0

    mag = np.sqrt(fx**2 + fy**2)
    if float(mag.max()) < 1e-4:
        return _fallback_connected_components(bin_u8, min_size=min_size)

    # Normalize vectors inside foreground (only consider pixels with meaningful flow)
    nonzero = (mag > 0.02) & (bin_u8 > 0)
    fx_norm = np.zeros_like(fx)
    fy_norm = np.zeros_like(fy)
    fx_norm[nonzero] = fx[nonzero] / mag[nonzero]
    fy_norm[nonzero] = fy[nonzero] / mag[nonzero]

    cut_mask = np.zeros((H, W), dtype=bool)

    # 1. Horizontal neighbor opposition (left pixel points left, right pixel points right)
    both_x = nonzero[:, :-1] & nonzero[:, 1:]
    oppose_x = (fx_norm[:, :-1] < -oppose_margin) & (fx_norm[:, 1:] > oppose_margin) & both_x
    cut_mask[:, :-1] |= oppose_x
    cut_mask[:, 1:] |= oppose_x

    # 2. Vertical neighbor opposition (top pixel points up, bottom pixel points down)
    both_y = nonzero[:-1, :] & nonzero[1:, :]
    oppose_y = (fy_norm[:-1, :] < -oppose_margin) & (fy_norm[1:, :] > oppose_margin) & both_y
    cut_mask[:-1, :] |= oppose_y
    cut_mask[1:, :] |= oppose_y

    # 3. Diagonal 1 opposition (down-right: top-left points up-left, bottom-right points down-right)
    both_d1 = nonzero[:-1, :-1] & nonzero[1:, 1:]
    v_d1_tl = (fx_norm[:-1, :-1] + fy_norm[:-1, :-1]) / 1.4142
    v_d1_br = (fx_norm[1:, 1:] + fy_norm[1:, 1:]) / 1.4142
    oppose_d1 = (v_d1_tl < -oppose_margin) & (v_d1_br > oppose_margin) & both_d1
    cut_mask[:-1, :-1] |= oppose_d1
    cut_mask[1:, 1:] |= oppose_d1

    # 4. Diagonal 2 opposition (down-left: top-right points up-right, bottom-left points down-left)
    both_d2 = nonzero[:-1, 1:] & nonzero[1:, :-1]
    v_d2_tr = (-fx_norm[:-1, 1:] + fy_norm[:-1, 1:]) / 1.4142
    v_d2_bl = (-fx_norm[1:, :-1] + fy_norm[1:, :-1]) / 1.4142
    oppose_d2 = (v_d2_tr < -oppose_margin) & (v_d2_bl > oppose_margin) & both_d2
    cut_mask[:-1, 1:] |= oppose_d2
    cut_mask[1:, :-1] |= oppose_d2

    cut_mask &= (bin_u8 > 0)

    # 4b. Dilate cut mask slightly with 2x2/cross kernel to prevent 8-connected diagonal leakage across cut lines
    if cut_mask.any():
        kernel_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        cut_mask = cv2.dilate(cut_mask.astype(np.uint8), kernel_cross).astype(bool) & (bin_u8 > 0)

    # 5. Split binary mask into disconnected cores
    split_mask = (bin_u8 > 0) & (~cut_mask)

    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(split_mask.astype(np.uint8), connectivity=8)

    if num_cc <= 1:
        # If cuts didn't split, fallback
        return _fallback_connected_components(bin_u8, min_size=min_size, prob_thresh=prob_thresh)

    # Assign initial core labels (filtering noise smaller than min_size // 2)
    core_min_size = max(3, min_size // 2)
    core_map = np.zeros((H, W), dtype=np.int32)
    new_id = 1
    for i in range(1, num_cc):
        if stats[i, cv2.CC_STAT_AREA] >= core_min_size:
            core_map[labels == i] = new_id
            new_id += 1

    if core_map.max() == 0:
        return _fallback_connected_components(bin_u8, min_size=min_size, prob_thresh=prob_thresh)

    # 6. Flow-directed boundary reclamation (multi-step projection along normalized flow vectors)
    for step_scale in (1.0, 2.0, 3.0):
        unassigned_y, unassigned_x = np.where((bin_u8 > 0) & (core_map == 0))
        if len(unassigned_y) == 0:
            break
        proj_y = np.clip(np.round(unassigned_y + step_scale * refine_step * fy_norm[unassigned_y, unassigned_x]).astype(np.int32), 0, H - 1)
        proj_x = np.clip(np.round(unassigned_x + step_scale * refine_step * fx_norm[unassigned_y, unassigned_x]).astype(np.int32), 0, W - 1)

        proj_labels = core_map[proj_y, proj_x]
        valid_proj = proj_labels > 0
        core_map[unassigned_y[valid_proj], unassigned_x[valid_proj]] = proj_labels[valid_proj]

    # 7. Re-assign any remaining boundary pixels via exact nearest labeled core
    remaining = (bin_u8 > 0) & (core_map == 0)
    if remaining.any() and core_map.max() > 0:
        dist, indices = distance_transform_edt(core_map == 0, return_indices=True)
        nearest_labels = core_map[tuple(indices)]
        core_map[remaining] = nearest_labels[remaining]

    # 8. Final filtering by min_size and sequential renumbering
    final_instance_map = np.zeros((H, W), dtype=np.int32)
    unique_ids = np.unique(core_map)
    new_id = 1
    for uid in unique_ids:
        if uid == 0:
            continue
        mask_u = (core_map == uid)
        if int(np.count_nonzero(mask_u)) >= min_size:
            final_instance_map[mask_u] = new_id
            new_id += 1

    if final_instance_map.max() == 0:
        return _fallback_connected_components(bin_u8, min_size=min_size, prob_thresh=prob_thresh)

    # Only restore boundary seam pixels directly adjacent (dist <= 3.0) to a valid instance core,
    # strictly leaving isolated small specks discarded as background (0)
    missing_fg = (bin_u8 > 0) & (final_instance_map == 0)
    if missing_fg.any() and final_instance_map.max() > 0:
        dist, indices = distance_transform_edt(final_instance_map == 0, return_indices=True)
        valid_restore = missing_fg & (dist <= 3.0)
        if valid_restore.any():
            nearest_labels = final_instance_map[tuple(indices)]
            final_instance_map[valid_restore] = nearest_labels[valid_restore]

    # Final filter: ensure no instances smaller than min_size survive
    if final_instance_map.max() > 0 and min_size > 1:
        uids, counts = np.unique(final_instance_map, return_counts=True)
        clean_map = np.zeros_like(final_instance_map)
        new_id = 1
        for uid, count in zip(uids, counts):
            if uid == 0:
                continue
            if count >= min_size:
                clean_map[final_instance_map == uid] = new_id
                new_id += 1
        final_instance_map = clean_map

    final_instance_map[bin_u8 == 0] = 0
    return final_instance_map


# Alias for flow-cut instance segmentation
flow_cut_instances = flow_directional_cut_instances

