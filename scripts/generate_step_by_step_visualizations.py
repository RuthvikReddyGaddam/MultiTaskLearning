"""
Generate a single-file, comprehensive step-by-step visualization of the entire pipeline
for full whole-slide/train images on GLaS and MoNuSeg using our own Eikonal distance transform.

Visualizes:
1. Input RGB Image
2. Ground Truth Instance Mask
3. Raw Topological Skeleton (with branches)
4. Pruned Branches Isolated (degree-1 leaf pruning)
5. Main Medial Skeleton Spine (preserved root spine)
6. Outward Eikonal Distance Field (0 at spine -> boundary)
7. Outward Propagation Direction (HSV color-wheel)
8. Outward Vector Field (Quiver arrows: skeleton to boundary)
"""

import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.eikonal_distance import compute_skeleton_eikonal_distance_field


def generate_single_file_step_by_step_visualization(
    image: np.ndarray,
    instance_mask: np.ndarray,
    output_path: Path,
    dataset_name: str,
    sample_name: str,
    smooth: bool = True,
    smoothing_factor: float = 0.25,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{dataset_name} | {sample_name}] Computing Eikonal distance field (smooth={smooth})...")

    # Run our Eikonal distance transform
    res = compute_skeleton_eikonal_distance_field(
        instance_mask=instance_mask,
        num_sweeps=None,  # dynamic via classical EDT
        smooth=smooth,
        smoothing_factor=smoothing_factor,
    )

    eikonal_dist = res["distance"]
    u_x = res["flow_x"]
    u_y = res["flow_y"]
    raw_skel = res["raw_skeleton"]
    main_spine = res["main_spine"]
    pruned_branches = raw_skel & (~main_spine)

    num_instances = len(np.unique(instance_mask)) - 1

    # Normalize image for plotting [0, 1]
    img_disp = image.copy().astype(np.float32)
    if img_disp.max() > 1.0:
        img_disp /= 255.0

    # HSV Representation of Outward Vector Flow
    angle = np.arctan2(u_y, u_x)  # [-pi, pi]
    angle_norm = (angle + np.pi) / (2.0 * np.pi)
    hsv_img = np.zeros((*instance_mask.shape, 3), dtype=np.float32)
    hsv_img[..., 0] = angle_norm
    hsv_img[..., 1] = (instance_mask > 0).astype(np.float32)
    hsv_img[..., 2] = (instance_mask > 0).astype(np.float32)
    rgb_flow = mcolors.hsv_to_rgb(hsv_img)

    # Setup 2x4 grid figure
    fig, axes = plt.subplots(2, 4, figsize=(26, 13), dpi=150)

    # 1. Input Image
    axes[0, 0].imshow(img_disp)
    axes[0, 0].set_title("1. Input Histology Image", fontsize=13, fontweight="bold")
    axes[0, 0].axis("off")

    # 2. Instance Ground Truth Mask
    inst_disp = np.ma.masked_where(instance_mask == 0, instance_mask)
    axes[0, 1].imshow(img_disp)
    axes[0, 1].imshow(inst_disp, cmap="tab20", alpha=0.6)
    axes[0, 1].set_title(f"2. GT Instance Mask ({num_instances} instances)", fontsize=13, fontweight="bold")
    axes[0, 1].axis("off")

    # 3. Raw Topological Skeleton
    axes[0, 2].imshow(img_disp)
    raw_overlay = np.zeros((*instance_mask.shape, 4), dtype=np.float32)
    raw_overlay[raw_skel] = [1.0, 0.2, 0.2, 1.0]  # Red
    axes[0, 2].imshow(raw_overlay)
    axes[0, 2].set_title("3. Raw Skeleton (with branches)", fontsize=13, fontweight="bold")
    axes[0, 2].axis("off")

    # 4. Pruned Branches Isolated
    axes[0, 3].imshow(img_disp)
    branch_overlay = np.zeros((*instance_mask.shape, 4), dtype=np.float32)
    branch_overlay[pruned_branches] = [1.0, 0.1, 0.1, 1.0]  # Red
    axes[0, 3].imshow(branch_overlay)
    axes[0, 3].set_title("4. Pruned Spurious Branches", fontsize=13, fontweight="bold")
    axes[0, 3].axis("off")

    # 5. Main Medial Skeleton Spine
    axes[1, 0].imshow(img_disp)
    spine_overlay = np.zeros((*instance_mask.shape, 4), dtype=np.float32)
    spine_overlay[main_spine] = [0.0, 1.0, 0.0, 1.0]  # Bright Green
    axes[1, 0].imshow(spine_overlay)
    axes[1, 0].set_title("5. Main Medial Spine (Source: T=0)", fontsize=13, fontweight="bold")
    axes[1, 0].axis("off")

    # 6. Outward Eikonal Distance Field
    masked_dist = np.ma.masked_where(instance_mask == 0, eikonal_dist)
    im6 = axes[1, 1].imshow(masked_dist, cmap="viridis")
    axes[1, 1].contour(instance_mask > 0, levels=[0.5], colors="white", linewidths=0.5)
    plt.colorbar(im6, ax=axes[1, 1], fraction=0.046, pad=0.04, label="Distance (px)")
    axes[1, 1].set_title("6. Eikonal Distance (0 at Spine -> Max at Boundary)", fontsize=13, fontweight="bold")
    axes[1, 1].axis("off")

    # 7. Outward Direction Field (HSV)
    axes[1, 2].imshow(rgb_flow)
    axes[1, 2].set_title("7. Outward Direction Field (HSV)", fontsize=13, fontweight="bold")
    axes[1, 2].axis("off")

    # 8. Outward Vector Field (Quiver)
    axes[1, 3].imshow(img_disp)
    step = max(6, instance_mask.shape[0] // 45)
    y_grid, x_grid = np.mgrid[0:instance_mask.shape[0]:step, 0:instance_mask.shape[1]:step]
    mask_sub = (instance_mask[::step, ::step] > 0)
    axes[1, 3].quiver(
        x_grid[mask_sub],
        y_grid[mask_sub],
        u_x[::step, ::step][mask_sub],
        -u_y[::step, ::step][mask_sub],  # Invert y for image coordinates
        color="cyan",
        scale=28,
        width=0.003,
    )
    axes[1, 3].contour(instance_mask > 0, levels=[0.5], colors="yellow", linewidths=0.5)
    axes[1, 3].contour(main_spine, levels=[0.5], colors="lime", linewidths=0.8)
    axes[1, 3].set_title("8. Outward Vector Field (Spine to Boundary)", fontsize=13, fontweight="bold")
    axes[1, 3].axis("off")

    fig.suptitle(
        f"Whole Image Step-by-Step Eikonal Distance Transform | {dataset_name.upper()} ({sample_name})",
        fontsize=17,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Successfully saved step-by-step visualization to: {output_path}")


def main():
    out_dir = PROJECT_ROOT / "visualizations" / "eikonal_step_by_step"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. GLaS Whole Train Image
    glas_sample = "train_1"
    glas_path = PROJECT_ROOT / "data" / "glas_train_full" / glas_sample
    glas_img = np.load(glas_path / "image.npy")
    glas_mask = np.load(glas_path / "mask.npy")
    glas_out = out_dir / f"glas_{glas_sample}_step_by_step_eikonal_no_smooth.png"

    generate_single_file_step_by_step_visualization(
        image=glas_img,
        instance_mask=glas_mask,
        output_path=glas_out,
        dataset_name="glas",
        sample_name=glas_sample,
        smooth=False,
    )

    # 2. MoNuSeg Whole Train Image
    monuseg_sample = "TCGA-18-5592-01Z-00-DX1"
    monuseg_path = PROJECT_ROOT / "data" / "monuseg_train_full" / monuseg_sample
    monuseg_img = np.load(monuseg_path / "image.npy")
    monuseg_mask = np.load(monuseg_path / "mask.npy")
    monuseg_out = out_dir / f"monuseg_{monuseg_sample}_step_by_step_eikonal_no_smooth.png"

    generate_single_file_step_by_step_visualization(
        image=monuseg_img,
        instance_mask=monuseg_mask,
        output_path=monuseg_out,
        dataset_name="monuseg",
        sample_name=monuseg_sample,
        smooth=False,
    )


if __name__ == "__main__":
    main()
