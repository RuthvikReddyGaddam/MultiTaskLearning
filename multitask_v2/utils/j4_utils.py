# utils/j4_utils.py
"""
Central Utilities for 4-Class J-Regularization & Instance Reconstruction Pipeline.
Implements:
  1. Exact Parameter-Free MAP 4-Class J Instance Separation (Guerrero-Pena et al.):
     - Class 0: Background
     - Class 1: Interior Core (M_cell / M_gland)
     - Class 2: Touching / Boundary Region (Gamma)
     - Class 3: Bottom-Hat Inter-cellular Gap
  2. Colorization for 4-Class Discrete Semantic Maps.
  3. 4-Channel Probability Heatmap Generation (Individual & Composite Panels).
  4. Comprehensive Summary Panels & Disk Saving for Evaluation Scripts (GLaS, MoNuSeg, MoNuSAC).
"""

import os
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union, List

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, binary_fill_holes
import scipy.special
import torch


# ==============================================================================
# Standard Color Palettes
# ==============================================================================

# Standard 4-Class J Palette:
# 0: Background       -> Black       [0, 0, 0]
# 1: Interior Core    -> Emerald     [46, 204, 113]
# 2: Touching Region  -> Royal Blue  [41, 128, 185]
# 3: Inter-cell Gap   -> Crimson Red [231, 76, 60]
DEFAULT_4CLASS_PALETTE = [
    [0, 0, 0],         # 0: Background
    [46, 204, 113],    # 1: Interior Core (Emerald Green)
    [41, 128, 185],    # 2: Touching / Boundary (Royal Blue)
    [231, 76, 60],     # 3: Bottom-Hat Gap (Crimson Red)
]


# ==============================================================================
# 1. Parameter-Free 4-Class J Instance Separation
# ==============================================================================

def j4_reconstruct_instances(
    probs_or_logits: Union[np.ndarray, torch.Tensor],
    min_size: int = 10,
    is_gland: bool = False,
    fill_lumen: bool = False,
    close_kernel: int = 25,
    original_rgb: Optional[np.ndarray] = None,
    return_processed_4class: bool = False,
    **kwargs,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """
    Inference Instance Reconstruction Pipeline for 4-Class J Outputs:
      Channel 0: Background
      Channel 1: Cell/Gland Interior
      Channel 2: Touching / Boundary Region
      Channel 3: Gap (Intercellular crevices from Black-Hat transform)

    Inference Contract:
      1. Compute MAP (argmax) over predicted classes to obtain 4-class discrete map in {0, 1, 2, 3}.
      2. The Gap class (3) is strictly removed completely (set to 0 / background).
      3. Touching regions (2) are removed from the interior so that connected components on
         interior pixels (1) produce independent instance seeds (1..N).
      4. Figure out to which instance the touching areas will be a part of via Euclidean distance
         transform, cleanly partitioning the contact interfaces between neighboring instances.
      5. Returns the final instance mask in Z_{>=0}^{H x W} (0=background, 1..N=instances).
    """
    if isinstance(probs_or_logits, torch.Tensor):
        probs = probs_or_logits.detach().cpu().numpy()
    else:
        probs = np.asarray(probs_or_logits, dtype=np.float32)

    # Handle shape variations
    if probs.ndim == 4:
        probs = probs[0]  # [1, 4, H, W] -> [4, H, W]

    if probs.ndim == 3 and probs.shape[-1] == 4 and probs.shape[0] != 4:
        probs = np.transpose(probs, (2, 0, 1))  # [H, W, 4] -> [4, H, W]

    if probs.ndim == 3 and probs.shape[0] == 4:
        # Normalize raw logits to probabilities
        p_min = float(probs.min())
        p_max = float(probs.max())
        if p_min < -1e-4 or p_max > 1.0 + 1e-4 or not np.allclose(np.sum(probs, axis=0), 1.0, atol=0.05):
            probs = scipy.special.softmax(probs, axis=0)

        # Step 1: MAP discrete classification to get the 4 classes
        map_h = np.argmax(probs, axis=0)  # [H, W] in {0, 1, 2, 3}

        # Step 2: Remove Gap Class completely
        # Gap pixels (Class 3) are strictly removed and set to background (0)
        is_gap = (map_h == 3)
        if np.any(is_gap):
            map_h[is_gap] = 0
    elif probs.ndim == 2:
        map_h = probs.astype(np.int64).copy()
        # Strictly remove gap
        map_h[map_h == 3] = 0
    else:
        raise ValueError(f"Expected 4-channel [4, H, W] or argmax [H, W], got shape {probs.shape}")

    # Step 3: Connected-component labeling on cell/gland interiors (class 1)
    # Touching parts (class 2) and gap (class 3) are removed from initial seed components
    interior = (map_h == 1).astype(np.uint8)

    # Gland-specific safe lumen reclamation if requested
    if is_gland and fill_lumen:
        fg_mask = ((map_h == 1) | (map_h == 2)).astype(np.uint8)
        if close_kernel > 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
            closed_fg = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, k)
        else:
            closed_fg = fg_mask
        enclosed_holes = binary_fill_holes(closed_fg > 0) & (map_h == 0)
        if original_rgb is not None and np.any(enclosed_holes):
            orig_hsv = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2HSV)
            is_optical_white = (orig_hsv[:, :, 2] > 210) & (orig_hsv[:, :, 1] < 35)
            enclosed_holes = enclosed_holes & is_optical_white
        interior = (interior | enclosed_holes.astype(np.uint8))

    num_labels, labels = cv2.connectedComponents(interior)
    inst_mask = np.zeros_like(labels, dtype=np.int32)
    next_id = 1

    if num_labels > 1:
        unique_ids, counts = np.unique(labels, return_counts=True)
        for uid, count in zip(unique_ids, counts):
            if uid == 0:
                continue
            if count >= min_size:
                inst_mask[labels == uid] = next_id
                next_id += 1

    # Fallback: if no interior components met min_size, seed from foreground (interior | touching)
    if next_id == 1:
        touching_seed = (map_h == 2).astype(np.uint8)
        fg_candidate = (interior | touching_seed)
        n_c, l_c = cv2.connectedComponents(fg_candidate)
        if n_c > 1:
            u_c, c_c = np.unique(l_c, return_counts=True)
            for uid, count in zip(u_c, c_c):
                if uid == 0:
                    continue
                if count >= min_size:
                    inst_mask[l_c == uid] = next_id
                    next_id += 1

    # Step 4: Figure out to which instance the touching areas (class 2) will be a part of
    touching = (map_h == 2)
    if np.any(touching):
        has_labels = (inst_mask > 0)
        if np.any(has_labels):
            dists, (nearest_y, nearest_x) = distance_transform_edt(~has_labels, return_indices=True)
            # Only assign touching pixels within reasonable proximity of a valid core seed
            # to prevent stray touching pixels in the background from creating floating specs
            close_touching = touching & (dists <= 10.0)
            inst_mask[close_touching] = inst_mask[nearest_y[close_touching], nearest_x[close_touching]]

    # Step 6: Final instance mask (with gland lumen sealing if applicable)
    if is_gland and fill_lumen and next_id > 1:
        for inst_id in range(1, next_id):
            curr_inst = (inst_mask == inst_id)
            single_holes = binary_fill_holes(curr_inst) & (~curr_inst)
            if np.any(single_holes):
                if original_rgb is not None:
                    orig_hsv = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2HSV)
                    is_white = (orig_hsv[:, :, 2] > 210) & (orig_hsv[:, :, 1] < 35)
                    single_holes = single_holes & is_white
                inst_mask[single_holes] = inst_id

    # Step 7: Filter any small specks that ended up smaller than min_size
    if inst_mask.max() > 0 and min_size > 1:
        uids, counts = np.unique(inst_mask, return_counts=True)
        clean_mask = np.zeros_like(inst_mask)
        new_id = 1
        for uid, count in zip(uids, counts):
            if uid == 0:
                continue
            if count >= min_size:
                clean_mask[inst_mask == uid] = new_id
                new_id += 1
        inst_mask = clean_mask

    if return_processed_4class:
        # Create processed 4-class map where gap is removed (0) and touching is merged into cell interior (1)
        processed_4c = np.zeros_like(map_h, dtype=np.int64)
        processed_4c[inst_mask > 0] = 1
        return inst_mask, processed_4c

    return inst_mask


def postprocess_4class_outputs(
    probs_or_logits: Union[np.ndarray, torch.Tensor],
    min_size: int = 10,
    is_gland: bool = False,
    fill_lumen: bool = False,
    close_kernel: int = 25,
    original_rgb: Optional[np.ndarray] = None,
    **kwargs,
) -> Dict[str, np.ndarray]:
    """
    Applies inference post-processing to 4-class outputs:
      - Gap (Class 3) is strictly removed and set to background (0).
      - Touching regions (Class 2) are partitioned and assigned to one of the predicted instance cells.

    Returns:
      Dictionary with:
        'instances': [H, W] int32 instance segmentation mask (0=bg, 1..N=cells)
        'binary_mask': [H, W] uint8 binary mask (instances > 0)
        'processed_4class': [H, W] int64 semantic map where gap is 0 and touching is assigned to cells
        'colorized_instances': [H, W, 3] RGB colorized instance mask
        'colorized_processed_4class': [H, W, 3] RGB visualization of processed 4-class map
    """
    from utils.test_utils import colorize_instance_mask, overlay_instance_labels

    inst_mask, processed_4c = j4_reconstruct_instances(
        probs_or_logits=probs_or_logits,
        min_size=min_size,
        is_gland=is_gland,
        fill_lumen=fill_lumen,
        close_kernel=close_kernel,
        original_rgb=original_rgb,
        return_processed_4class=True,
        **kwargs,
    )
    binary_mask = (inst_mask > 0).astype(np.uint8)

    return {
        "instances": inst_mask,
        "binary_mask": binary_mask,
        "processed_4class": processed_4c,
        "colorized_instances": colorize_instance_mask(inst_mask),
        "colorized_instances_numbered": overlay_instance_labels(inst_mask),
        "colorized_processed_4class": colorize_4class_map(processed_4c),
    }


# Direct drop-in alias
class4_to_instances = j4_reconstruct_instances
separate_instances_4class_j = j4_reconstruct_instances


# ==============================================================================
# 2. Colorize 4-Class Discrete Semantic Map
# ==============================================================================

def colorize_4class_map(
    class4_map: Union[np.ndarray, torch.Tensor],
    palette: Optional[List[List[int]]] = None,
) -> np.ndarray:
    """
    Convert a 4-class semantic map (0: background, 1: cell/gland interior, 2: touching, 3: gap)
    into a vivid, publication-ready RGB visualization.
    """
    if isinstance(class4_map, torch.Tensor):
        c4 = class4_map.detach().cpu().numpy()
    else:
        c4 = np.asarray(class4_map)

    if c4.ndim == 3 and c4.shape[0] == 4:
        c4 = np.argmax(c4, axis=0)
    elif c4.ndim == 3 and c4.shape[-1] == 4:
        c4 = np.argmax(c4, axis=-1)

    h, w = c4.shape[-2:]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    pal = palette or DEFAULT_4CLASS_PALETTE
    for c_idx, color in enumerate(pal):
        rgb[c4 == c_idx] = color
    return rgb


# ==============================================================================
# 3. 4-Channel Probability Heatmap & Panel Generation
# ==============================================================================

def visualize_4channel_probabilities(
    probs_4ch: Union[np.ndarray, torch.Tensor],
    colormap: int = cv2.COLORMAP_JET,
) -> Dict[str, np.ndarray]:
    """
    Given a 4-channel probability map [4, H, W] in range [0, 1] (or raw logits):
      1. Converts each channel into a color-mapped heatmap (OpenCV colormap).
      2. Creates a labeled 2x2 grid panel showing all 4 channels simultaneously.
      3. Produces the discrete colorized 4-class MAP.

    Returns:
      Dictionary with:
        'background': [H, W, 3] RGB uint8 heatmap
        'interior':   [H, W, 3] RGB uint8 heatmap
        'touching':   [H, W, 3] RGB uint8 heatmap
        'gap':        [H, W, 3] RGB uint8 heatmap
        'four_channel_panel': [2*H, 2*W, 3] RGB uint8 composite panel
        'argmax_colorized':   [H, W, 3] RGB uint8 discrete 4-class map
    """
    if isinstance(probs_4ch, torch.Tensor):
        p = probs_4ch.detach().cpu().numpy()
    else:
        p = np.asarray(probs_4ch, dtype=np.float32)

    if p.ndim == 4:
        p = p[0]
    if p.ndim == 3 and p.shape[-1] == 4 and p.shape[0] != 4:
        p = np.transpose(p, (2, 0, 1))

    # Apply softmax if values are raw logits
    p_min, p_max = float(p.min()), float(p.max())
    if p_min < -1e-4 or p_max > 1.0 + 1e-4 or not np.allclose(np.sum(p, axis=0), 1.0, atol=0.05):
        p = scipy.special.softmax(p, axis=0)

    p = np.clip(p, 0.0, 1.0)
    h, w = p.shape[1], p.shape[2]

    channel_names = ["background", "interior", "touching", "gap"]
    channel_titles = [
        "Ch 0: Background",
        "Ch 1: Interior Core",
        "Ch 2: Touching / Boundary",
        "Ch 3: Bottom-Hat Gap",
    ]

    heatmaps: Dict[str, np.ndarray] = {}
    labeled_tiles: List[np.ndarray] = []

    for c_idx in range(4):
        ch_prob = (p[c_idx] * 255.0).astype(np.uint8)
        ch_bgr = cv2.applyColorMap(ch_prob, colormap)
        ch_rgb = cv2.cvtColor(ch_bgr, cv2.COLOR_BGR2RGB)
        heatmaps[channel_names[c_idx]] = ch_rgb

        # Add text banner on top
        tile = ch_rgb.copy()
        banner_h = max(32, int(h * 0.08))
        banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
        # Background bar
        banner[:] = [20, 24, 32]
        title_text = channel_titles[c_idx]
        font_scale = max(0.5, h / 700.0)
        thickness = max(1, int(round(font_scale * 2)))
        cv2.putText(
            banner,
            title_text,
            (10, int(banner_h * 0.7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        tile_with_banner = np.vstack([banner, tile])
        labeled_tiles.append(tile_with_banner)

    # Assemble 2x2 grid
    row1 = np.hstack([labeled_tiles[0], labeled_tiles[1]])
    row2 = np.hstack([labeled_tiles[2], labeled_tiles[3]])
    panel = np.vstack([row1, row2])

    heatmaps["four_channel_panel"] = panel
    heatmaps["argmax_colorized"] = colorize_4class_map(p)
    return heatmaps


# ==============================================================================
# 4. Summary & Comparison Panel
# ==============================================================================

def create_j4_summary_panel(
    image_rgb: np.ndarray,
    probs_4ch: np.ndarray,
    pred_instances: np.ndarray,
    gt_instances: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> np.ndarray:
    """
    Creates a comprehensive 2x4 visual panel summarizing the full J4 inference pipeline:
      Row 1: [Original Image] [Ch 0: Background] [Ch 1: Interior Core] [Ch 2: Touching / Boundary]
      Row 2: [Ground Truth]   [Ch 3: Gap Cleft]  [4-Class MAP (Color)] [Separated Instances]
    """
    from utils.test_utils import colorize_instance_mask, overlay_instance_labels

    h, w = image_rgb.shape[:2]
    vis_dict = visualize_4channel_probabilities(probs_4ch)

    def _prepare_tile(img: np.ndarray, label: str) -> np.ndarray:
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
        banner_h = max(28, int(h * 0.07))
        banner = np.zeros((banner_h, w, 3), dtype=np.uint8)
        banner[:] = [20, 24, 32]
        font_scale = max(0.45, h / 800.0)
        thickness = max(1, int(round(font_scale * 2)))
        cv2.putText(
            banner,
            label,
            (8, int(banner_h * 0.7)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        return np.vstack([banner, img])

    tile_orig = _prepare_tile(image_rgb, "Original Histology")
    tile_ch0 = _prepare_tile(vis_dict["background"], "Ch 0: Background")
    tile_ch1 = _prepare_tile(vis_dict["interior"], "Ch 1: Interior Core")
    tile_ch2 = _prepare_tile(vis_dict["touching"], "Ch 2: Touching Region")

    if gt_instances is not None and gt_instances.size > 0:
        gt_color = colorize_instance_mask(gt_instances)
        tile_gt = _prepare_tile(gt_color, "Ground Truth Instances")
    else:
        tile_gt = _prepare_tile(image_rgb, "Ground Truth (N/A)")

    tile_ch3 = _prepare_tile(vis_dict["gap"], "Ch 3: Bottom-Hat Gap")
    tile_c4 = _prepare_tile(vis_dict["argmax_colorized"], "4-Class Discrete MAP")

    inst_clean = colorize_instance_mask(pred_instances)
    inst_numbered = overlay_instance_labels(pred_instances)
    tile_inst = _prepare_tile(inst_clean, "Separated J4 Instances")
    tile_inst_num = _prepare_tile(inst_numbered, "Separated J4 Instances + IDs")

    row1 = np.hstack([tile_orig, tile_ch0, tile_ch1, tile_ch2, tile_inst])
    row2 = np.hstack([tile_gt, tile_ch3, tile_c4, tile_inst_num, _prepare_tile(image_rgb, "Reference H&E")])
    panel = np.vstack([row1, row2])

    if title:
        top_banner_h = max(36, int(h * 0.09))
        top_banner = np.zeros((top_banner_h, panel.shape[1], 3), dtype=np.uint8)
        top_banner[:] = [15, 18, 25]
        cv2.putText(
            top_banner,
            title,
            (16, int(top_banner_h * 0.68)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.65, h / 650.0),
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        panel = np.vstack([top_banner, panel])

    return panel


# ==============================================================================
# 5. Central Save Visualizations Function
# ==============================================================================

def save_j4_visualizations(
    save_dir: Union[str, Path],
    sample_name: str,
    probs_4ch: np.ndarray,
    pred_instances: np.ndarray,
    gt_instances: Optional[np.ndarray] = None,
    original_rgb: Optional[np.ndarray] = None,
    is_gland: bool = False,
) -> Dict[str, str]:
    """
    Saves comprehensive 4-channel visualizations to disk:
      1. Dedicated structured folders under '<save_dir>/four_channel/':
         - channel_0_background/<sample_name>_ch0_bg.png
         - channel_1_interior/<sample_name>_ch1_interior.png
         - channel_2_touching/<sample_name>_ch2_touching.png
         - channel_3_gap/<sample_name>_ch3_gap.png
         - panels/<sample_name>_4ch_panel.png
         - argmax/<sample_name>_4class_map.png
         - instances/<sample_name>_pred_instances.png
         - summary/<sample_name>_j4_summary.png
      2. Per-sample individual folders under '<save_dir>/individual/<sample_name>/':
         - ch0_background.png
         - ch1_interior.png
         - ch2_touching.png
         - ch3_gap.png
         - four_channel_panel.png
         - pred_4class.png
         - pred_instance.png
         - j4_summary_panel.png

    Returns:
      Dictionary mapping output keys to their saved absolute/relative filepaths.
    """
    from utils.test_utils import save_image_safe, colorize_instance_mask, overlay_instance_labels

    save_dir = Path(save_dir)
    vis = visualize_4channel_probabilities(probs_4ch)
    saved_paths: Dict[str, str] = {}

    # 1. Save individual channels in structured directories
    ch_map = {
        "channel_0_background": ("background", f"{sample_name}_ch0_bg.png", "ch0_background.png"),
        "channel_1_interior":   ("interior",   f"{sample_name}_ch1_interior.png", "ch1_interior.png"),
        "channel_2_touching":   ("touching",   f"{sample_name}_ch2_touching.png", "ch2_touching.png"),
        "channel_3_gap":        ("gap",        f"{sample_name}_ch3_gap.png", "ch3_gap.png"),
    }

    for folder_name, (k, fname_struct, fname_indiv) in ch_map.items():
        p_struct = save_dir / "four_channel" / folder_name / fname_struct
        save_image_safe(p_struct, vis[k])
        saved_paths[folder_name] = str(p_struct)

        p_indiv = save_dir / "individual" / sample_name / fname_indiv
        save_image_safe(p_indiv, vis[k])

    # 2. Save 4-channel composite panel
    p_panel = save_dir / "four_channel" / "panels" / f"{sample_name}_4ch_panel.png"
    save_image_safe(p_panel, vis["four_channel_panel"])
    saved_paths["panels"] = str(p_panel)

    save_image_safe(save_dir / "individual" / sample_name / "four_channel_panel.png", vis["four_channel_panel"])

    # 3. Save discrete colorized 4-class MAP
    p_argmax = save_dir / "four_channel" / "argmax" / f"{sample_name}_4class_map.png"
    save_image_safe(p_argmax, vis["argmax_colorized"])
    saved_paths["argmax"] = str(p_argmax)

    save_image_safe(save_dir / "individual" / sample_name / "pred_4class.png", vis["argmax_colorized"])

    # 4. Save reconstructed instance mask (clean + numbered + raw uint16 IDs)
    inst_clean = colorize_instance_mask(pred_instances)
    inst_numbered = overlay_instance_labels(pred_instances)
    p_inst = save_dir / "four_channel" / "instances" / f"{sample_name}_pred_instances.png"
    save_image_safe(p_inst, inst_clean)
    saved_paths["instances"] = str(p_inst)

    p_inst_num = save_dir / "four_channel" / "instances" / f"{sample_name}_pred_instances_numbered.png"
    save_image_safe(p_inst_num, inst_numbered)
    saved_paths["instances_numbered"] = str(p_inst_num)

    save_image_safe(save_dir / "individual" / sample_name / "pred_instance.png", inst_clean)
    save_image_safe(save_dir / "individual" / sample_name / "pred_instance_numbered.png", inst_numbered)
    save_image_safe(save_dir / "individual" / sample_name / "pred_instance_ids.png", pred_instances.astype(np.uint16))

    # 5. Save J4 summary panel if original RGB image is available
    if original_rgb is not None:
        title_str = f"Sample: {sample_name} | {'GLaS Gland' if is_gland else 'MoNuSeg/MoNuSAC Cell'} 4-Class J Separation"
        summary_panel = create_j4_summary_panel(
            image_rgb=original_rgb,
            probs_4ch=probs_4ch,
            pred_instances=pred_instances,
            gt_instances=gt_instances,
            title=title_str,
        )
        p_summary = save_dir / "four_channel" / "summary" / f"{sample_name}_j4_summary.png"
        save_image_safe(p_summary, summary_panel)
        saved_paths["summary"] = str(p_summary)

        save_image_safe(save_dir / "individual" / sample_name / "j4_summary_panel.png", summary_panel)

    return saved_paths


__all__ = [
    "j4_reconstruct_instances",
    "class4_to_instances",
    "separate_instances_4class_j",
    "postprocess_4class_outputs",
    "colorize_4class_map",
    "visualize_4channel_probabilities",
    "create_j4_summary_panel",
    "save_j4_visualizations",
    "DEFAULT_4CLASS_PALETTE",
]

