# create_datasets/plot_utils.py
"""
Central Plotting Utilities for Full-Size Ground Truth Visualizations.
Used by patchification and dataset inspection scripts to generate comprehensive multi-panel previews.
"""

from pathlib import Path
from typing import Optional, Union
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from create_datasets.utils import (
    merge_to_unified_instance_mask,
    compute_inside_distance_and_hv,
    compute_3class_target,
    compute_4class_target,
    compute_instance_sdf,
    compute_instance_boundary_maps,
)


def colorize_instance_mask(inst_mask: np.ndarray, seed: int = 42) -> np.ndarray:
    """Colorizes an integer instance mask [H, W] into RGB [H, W, 3] with unique colors."""
    if inst_mask.ndim == 3 and inst_mask.shape[0] == 4:
        inst_mask = merge_to_unified_instance_mask(inst_mask)
    h, w = inst_mask.shape[:2]
    colored = np.zeros((h, w, 3), dtype=np.uint8)
    uids = np.unique(inst_mask)
    uids = uids[uids > 0]
    if len(uids) == 0:
        return colored

    rng = np.random.RandomState(seed)
    colors = rng.randint(40, 255, size=(len(uids), 3), dtype=np.uint8)
    for i, uid in enumerate(uids):
        colored[inst_mask == uid] = colors[i]
    return colored


def create_flow_rgb(gy: np.ndarray, gx: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Creates an RGB visualization of 2D flow fields (gy=Fy, gx=Fx) using an HSV color wheel."""
    h, w = gy.shape[:2]
    mag, ang = cv2.cartToPolar(gx.astype(np.float32), gy.astype(np.float32))
    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(mag * 255, 0, 255).astype(np.uint8)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if mask is not None:
        rgb[~mask] = 255
    return rgb


def save_full_image_preview(
    preview_path: Union[str, Path],
    image: np.ndarray,
    mask: np.ndarray,
    sdf: Optional[np.ndarray] = None,
    hv_map: Optional[np.ndarray] = None,
    target_3class: Optional[np.ndarray] = None,
    target_4class: Optional[np.ndarray] = None,
    boundary_map: Optional[np.ndarray] = None,
    title: str = "",
    se1_radius: int = 0,
    se2_radius: int = 7,
    flow_pad: int = 1,
    flow_per_instance: bool = True,
    flow_smooth: bool = False,
    flow_normalize: bool = True,
    flow_use_gpu: bool = False,
    flow_gaussian_sigma: float = 1.5,
) -> None:
    """
    Saves a comprehensive 12-panel full-size preview of the image and its derived ground truths:
      1. RGB Image
      2. Binary Mask
      3. Instance Mask (Colorized)
      4. Yellow Boundary Overlay on RGB
      5. Signed Distance Field (SDF)
      6. Inside Distance Map
      7. 3-Class Target Map
      8. 4-Class Target Map
      9. Horizontal Flow (Gx)
      10. Vertical Flow (Gy)
      11. 2D Flow Field (HSV RGB)
      12. 4-Class Overlay on RGB
    """
    preview_path = Path(preview_path)
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    if mask.ndim == 3 and mask.shape[0] == 4:
        inst_mask = merge_to_unified_instance_mask(mask)
    else:
        inst_mask = mask

    h, w = image.shape[:2]
    bin_mask = (inst_mask > 0)

    # Derive missing components if not provided
    if sdf is None:
        sdf = compute_instance_sdf(inst_mask)
    if target_3class is None:
        target_3class = compute_3class_target(
            inst_mask,
            se1_radius=se1_radius,
        )
    if target_4class is None:
        target_4class = compute_4class_target(
            inst_mask,
            se1_radius=se1_radius,
            se2_radius=se2_radius,
        )
    if hv_map is None:
        dist_map, gy, gx = compute_inside_distance_and_hv(
            inst_mask,
            pad=flow_pad,
            per_instance=flow_per_instance,
            smooth=flow_smooth,
            normalize=flow_normalize,
            use_gpu=flow_use_gpu,
            gaussian_sigma=flow_gaussian_sigma,
        )
    else:
        gy, gx = hv_map[0], hv_map[1]
        dist_map = np.abs(sdf) * bin_mask

    # Per-instance boundary overlay (preserves boundaries between touching instances)
    if boundary_map is None:
        boundary_map = compute_instance_boundary_maps(mask)
    boundary = (boundary_map.sum(axis=0) > 0) if boundary_map.ndim == 3 else (boundary_map > 0)
    overlay = image.copy()
    overlay[boundary] = [255, 230, 0]

    # 4-class color overlay
    overlay_4c = image.copy()
    colors_4c = {1: [0, 200, 0], 2: [255, 140, 0], 3: [255, 0, 0]}  # Interior, Touch, Gap
    for cid, col in colors_4c.items():
        overlay_4c[target_4class == cid] = (0.5 * overlay_4c[target_4class == cid] + 0.5 * np.array(col)).astype(np.uint8)

    flow_rgb = create_flow_rgb(gy, gx, mask=bin_mask)
    colorized_inst = colorize_instance_mask(inst_mask)

    fig, axes = plt.subplots(3, 4, figsize=(20, 15), dpi=120)
    if title:
        fig.suptitle(f"Ground Truth Preview: {title}", fontsize=14, fontweight="bold")

    # Row 1: Spatial representations
    axes[0, 0].imshow(image)
    axes[0, 0].set_title(f"1. RGB ({h}x{w})")
    axes[0, 1].imshow(bin_mask, cmap="gray")
    axes[0, 1].set_title("2. Binary Mask")
    axes[0, 2].imshow(colorized_inst)
    axes[0, 2].set_title(f"3. Instances (N={len(np.unique(inst_mask)) - 1})")
    axes[0, 3].imshow(overlay)
    axes[0, 3].set_title("4. Boundary Overlay")

    # Row 2: Topological & Classification targets
    cmap_3c = ListedColormap([[0.0, 0.0, 0.0], [0.0, 0.78, 0.0], [1.0, 0.55, 0.0]])
    cmap_4c = ListedColormap([[0.0, 0.0, 0.0], [0.0, 0.78, 0.0], [1.0, 0.55, 0.0], [1.0, 0.0, 0.0]])

    axes[1, 0].imshow(sdf, cmap="seismic")
    axes[1, 0].set_title("5. Signed Distance Field")
    axes[1, 1].imshow(dist_map, cmap="viridis")
    axes[1, 1].set_title("6. Inside Distance Map")
    axes[1, 2].imshow(target_3class, cmap=cmap_3c, vmin=0, vmax=2)
    axes[1, 2].set_title("7. JCell 3-Class (bg, fg, touch)")
    axes[1, 3].imshow(target_4class, cmap=cmap_4c, vmin=0, vmax=3)
    axes[1, 3].set_title("8. JCell 4-Class (bg, fg, touch, gap)")

    # Row 3: Flow fields and multi-representation overlays
    axes[2, 0].imshow(gx, cmap="bwr", vmin=-1.0, vmax=1.0)
    axes[2, 0].set_title("9. Omnipose Flow (Fx)")
    axes[2, 1].imshow(gy, cmap="bwr", vmin=-1.0, vmax=1.0)
    axes[2, 1].set_title("10. Omnipose Flow (Fy)")
    axes[2, 2].imshow(flow_rgb)
    axes[2, 2].set_title("11. Omnipose Flow Field (HSV)")
    axes[2, 3].imshow(overlay_4c)
    axes[2, 3].set_title("12. 4-Class Semantic Overlay")

    for ax in axes.flat:
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(preview_path, bbox_inches="tight")
    plt.close(fig)

