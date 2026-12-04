# scripts/visualize_skeleton_eikonal.py
"""
Script to read dataset images (MoNuSeg, GLaS) and generate multi-panel visualizations
of every intermediate step in the Medial Skeleton & Eikonal Distance pipeline:
1. Input RGB Image
2. Instance Ground Truth Mask
3. Raw Topological Skeleton (with branches)
4. Main Medial Skeleton Spine (branches stripped)
5. Pruned Branches Isolated (Raw Skeleton minus Main Spine)
6. Eikonal Distance Transform (Main Skeleton to Boundary: 0 at spine -> max at boundary)
7. Outward Normalized Gradient Vectors (Quiver / Direction of propagation)
8. Direct Comparison with Omnipose Inward Distance (Boundary to Medial Axis)
"""

import argparse
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.eikonal_distance import (
    compute_skeleton_eikonal_distance_field,
    compute_instance_skeleton_eikonal,
)
from omnipose_flow_generator import generate_omnipose_flows


def plot_intermediate_steps_full_canvas(
    image: np.ndarray,
    instance_mask: np.ndarray,
    output_path: Path,
    title_prefix: str = "MoNuSeg Sample",
    smooth: bool = True,
    smoothing_factor: float = 0.25,
) -> None:
    """
    Plots an 8-panel visualization of the full image canvas and its instances.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Compute our skeleton + Eikonal distance field and clean domain-aware flow
    print(f"[{title_prefix}] Computing Medial Skeleton and Eikonal distance (smooth={smooth}, smoothing_factor={smoothing_factor})...")
    res = compute_skeleton_eikonal_distance_field(
        instance_mask,
        num_sweeps=None,  # auto-determined via classical EDT (Omnipose method)
        smooth=smooth,
        smoothing_factor=smoothing_factor,
    )
    eikonal_dist = res["distance"]
    u_x = res["flow_x"]
    u_y = res["flow_y"]
    raw_skel = res["raw_skeleton"]
    main_spine = res["main_spine"]
    pruned_branches = raw_skel & (~main_spine)

    # 2. Compute Omnipose inward distance for comparison
    print(f"[{title_prefix}] Computing Omnipose inward distance for contrast...")
    try:
        omni_res = generate_omnipose_flows(instance_mask, per_instance=True, pad=1)
        omni_dist = omni_res["distance"]
    except Exception as e:
        print(f"Warning: Omnipose distance computation skipped: {e}")
        omni_dist = np.zeros_like(eikonal_dist)

    # Compute clean high-fidelity HSV Flow Visualization:
    # Hue = direction angle [0, 2pi]
    # Saturation = 1.0 inside instances, 0.0 outside
    # Value = 1.0 inside instances, 0.0 outside
    angle = np.arctan2(u_y, u_x)  # [-pi, pi]
    angle_norm = (angle + np.pi) / (2 * np.pi)
    hsv_img = np.zeros((*instance_mask.shape, 3), dtype=np.float32)
    hsv_img[..., 0] = angle_norm
    hsv_img[..., 1] = (instance_mask > 0).astype(np.float32)
    hsv_img[..., 2] = (instance_mask > 0).astype(np.float32)
    rgb_flow = matplotlib.colors.hsv_to_rgb(hsv_img)

    # Normalize image for plotting
    img_disp = image.copy()
    if img_disp.max() > 1.0:
        img_disp = img_disp / 255.0

    # Save standalone intermediate outputs to a dedicated folder next to the overview
    stem = output_path.stem.replace("_eikonal_full", "")
    inter_dir = output_path.parent / f"{stem}_intermediates"
    inter_dir.mkdir(parents=True, exist_ok=True)

    img_uint8 = (img_disp * 255.0).astype(np.uint8) if img_disp.max() <= 1.0 else img_disp.astype(np.uint8)
    matplotlib.image.imsave(inter_dir / "01_input_image.png", img_uint8)
    matplotlib.image.imsave(inter_dir / "02_hsv_flow.png", rgb_flow)

    # Standalone distance map:
    # 1. Normalize per instance (0 on spine -> 1.0 at instance boundary)
    # 2. Render background in white so instance interiors are clearly visible
    norm_dist_per_inst = np.zeros_like(eikonal_dist)
    for inst_id, d_info in res["instance_details"].items():
        sub_m = d_info["sub_mask"]
        sub_d = d_info["distance"]
        ymin, ymax, xmin, xmax = d_info["bbox"]
        max_d = sub_d[sub_m].max() if np.any(sub_m) else 1.0
        norm_dist_per_inst[ymin:ymax, xmin:xmax][sub_m] = sub_d[sub_m] / max(1e-5, max_d)

    # Colormap with white background
    viridis = plt.colormaps["viridis"].copy()
    viridis.set_bad(color="white")
    masked_norm_dist = np.ma.masked_where(instance_mask == 0, norm_dist_per_inst)
    plt.imsave(inter_dir / "03_eikonal_distance.png", masked_norm_dist, cmap=viridis)

    # Standalone skeleton overlays
    skel_img = img_disp.copy()
    skel_img[main_spine] = [0.0, 1.0, 0.0]  # Green spine
    skel_img[pruned_branches] = [1.0, 0.0, 0.0]  # Red branches
    matplotlib.image.imsave(inter_dir / "04_skeleton_spine_and_branches.png", (skel_img * 255).astype(np.uint8))

    # Create 2x4 visualization figure
    fig, axes = plt.subplots(2, 4, figsize=(24, 12), dpi=150)

    # Panel 1: Input RGB Image
    axes[0, 0].imshow(img_disp)
    axes[0, 0].set_title("1. Input Histology Image", fontsize=14, fontweight="bold")
    axes[0, 0].axis("off")

    # Panel 2: Ground Truth Instance Mask
    # Color instances with a distinct colormap
    inst_disp = np.ma.masked_where(instance_mask == 0, instance_mask)
    axes[0, 1].imshow(img_disp)
    axes[0, 1].imshow(inst_disp, cmap="tab20", alpha=0.55)
    axes[0, 1].set_title(f"2. Instance GT Mask ({len(np.unique(instance_mask))-1} instances)", fontsize=14, fontweight="bold")
    axes[0, 1].axis("off")

    # Panel 3: Raw Skeleton (with all side branches)
    axes[0, 2].imshow(img_disp)
    raw_overlay = np.zeros((*instance_mask.shape, 4), dtype=np.float32)
    raw_overlay[raw_skel] = [1.0, 0.2, 0.2, 1.0]  # Red
    axes[0, 2].imshow(raw_overlay)
    axes[0, 2].set_title("3. Raw Skeleton (with branches)", fontsize=14, fontweight="bold")
    axes[0, 2].axis("off")

    # Panel 4: Main Medial Skeleton Spine (branches stripped)
    axes[0, 3].imshow(img_disp)
    spine_overlay = np.zeros((*instance_mask.shape, 4), dtype=np.float32)
    spine_overlay[main_spine] = [0.1, 1.0, 0.1, 1.0]  # Bright Green
    branch_overlay = np.zeros((*instance_mask.shape, 4), dtype=np.float32)
    branch_overlay[pruned_branches] = [1.0, 0.2, 0.2, 0.8]  # Faded Red
    axes[0, 3].imshow(branch_overlay)
    axes[0, 3].imshow(spine_overlay)
    axes[0, 3].set_title("4. Main Medial Spine (Green) vs Removed Branches (Red)", fontsize=14, fontweight="bold")
    axes[0, 3].axis("off")

    # Panel 5: Our Eikonal Distance (Main Skeleton -> Boundary)
    dist_masked = np.ma.masked_where(instance_mask == 0, eikonal_dist)
    im5 = axes[1, 0].imshow(dist_masked, cmap="viridis")
    axes[1, 0].contour(instance_mask > 0, levels=[0.5], colors="white", linewidths=0.5)
    plt.colorbar(im5, ax=axes[1, 0], fraction=0.046, pad=0.04, label="Distance (px)")
    axes[1, 0].set_title("5. Eikonal Distance: Spine -> Boundary (0 at spine)", fontsize=14, fontweight="bold")
    axes[1, 0].axis("off")

    # Panel 6: Omnipose Inward Distance (Boundary -> Medial Axis) for Contrast
    omni_masked = np.ma.masked_where(instance_mask == 0, omni_dist)
    im6 = axes[1, 1].imshow(omni_masked, cmap="magma")
    axes[1, 1].contour(instance_mask > 0, levels=[0.5], colors="white", linewidths=0.5)
    plt.colorbar(im6, ax=axes[1, 1], fraction=0.046, pad=0.04, label="Distance (px)")
    axes[1, 1].set_title("6. Contrast: Omnipose Inward (Boundary -> Medial)", fontsize=14, fontweight="bold")
    axes[1, 1].axis("off")

    # Panel 7: Outward Direction Field (Color wheel / HSV representation)
    angle = np.arctan2(u_y, u_x)  # [-pi, pi]
    angle_norm = (angle + np.pi) / (2 * np.pi)
    hsv_img = np.zeros((*instance_mask.shape, 3), dtype=np.float32)
    hsv_img[..., 0] = angle_norm
    hsv_img[..., 1] = (instance_mask > 0).astype(np.float32)
    hsv_img[..., 2] = (instance_mask > 0).astype(np.float32)
    rgb_flow = matplotlib.colors.hsv_to_rgb(hsv_img)
    axes[1, 2].imshow(rgb_flow)
    axes[1, 2].set_title("7. Outward Propagation Direction (HSV)", fontsize=14, fontweight="bold")
    axes[1, 2].axis("off")

    # Panel 8: Zoomed Quiver Overlay of Outward Vector Flow
    axes[1, 3].imshow(img_disp)
    # Downsample quiver arrows for clarity
    step = max(8, instance_mask.shape[0] // 40)
    y_grid, x_grid = np.mgrid[0:instance_mask.shape[0]:step, 0:instance_mask.shape[1]:step]
    mask_sub = (instance_mask[::step, ::step] > 0)
    axes[1, 3].quiver(
        x_grid[mask_sub],
        y_grid[mask_sub],
        u_x[::step, ::step][mask_sub],
        -u_y[::step, ::step][mask_sub],  # Invert y for image coordinates
        color="cyan",
        scale=30,
        width=0.003,
    )
    axes[1, 3].contour(instance_mask > 0, levels=[0.5], colors="yellow", linewidths=0.6)
    axes[1, 3].contour(main_spine, levels=[0.5], colors="lime", linewidths=1.0)
    axes[1, 3].set_title("8. Outward Vector Field (Spine to Boundary)", fontsize=14, fontweight="bold")
    axes[1, 3].axis("off")

    fig.suptitle(f"{title_prefix} - Main Medial Skeleton & Eikonal Distance Transform", fontsize=18, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved visualization to {output_path}")


def plot_single_instance_zoom(
    image: np.ndarray,
    instance_mask: np.ndarray,
    inst_id: int,
    output_path: Path,
    title_prefix: str = "Instance Detail",
    smooth: bool = True,
    smoothing_factor: float = 0.25,
) -> None:
    """
    Plots a high-resolution zoomed-in 8-panel diagnostic for a single chosen instance.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    inst_res = compute_instance_skeleton_eikonal(
        instance_mask,
        inst_id=inst_id,
        num_sweeps=None,  # auto-determined via classical EDT (Omnipose method)
        crop_padding=6,
        smooth=smooth,
        smoothing_factor=smoothing_factor,
    )

    ymin, ymax, xmin, xmax = inst_res["bbox"]
    sub_img = image[ymin:ymax, xmin:xmax].copy()
    if sub_img.max() > 1.0:
        sub_img = sub_img / 255.0

    sub_mask = inst_res["sub_mask"]
    raw_skel = inst_res["raw_skeleton"]
    main_spine = inst_res["main_spine"]
    pruned_branches = raw_skel & (~main_spine)
    dist = inst_res["distance"]

    # Inward Omnipose distance for contrast on sub_mask
    try:
        sub_omni = generate_omnipose_flows(sub_mask.astype(np.int32), per_instance=False, pad=1)
        omni_dist = sub_omni["distance"]
    except Exception:
        omni_dist = np.zeros_like(dist)

    ux = inst_res["flow_x"]
    uy = inst_res["flow_y"]

    fig, axes = plt.subplots(2, 4, figsize=(20, 10), dpi=150)

    # 1. Cropped image
    axes[0, 0].imshow(sub_img)
    axes[0, 0].set_title(f"1. Instance #{inst_id} Crop", fontsize=13, fontweight="bold")
    axes[0, 0].axis("off")

    # 2. Binary mask
    axes[0, 1].imshow(sub_img)
    axes[0, 1].contour(sub_mask, levels=[0.5], colors="magenta", linewidths=2.0)
    axes[0, 1].set_title("2. Instance Boundary", fontsize=13, fontweight="bold")
    axes[0, 1].axis("off")

    # 3. Raw skeleton with all branches
    axes[0, 2].imshow(sub_img)
    axes[0, 2].imshow(np.ma.masked_where(~raw_skel, raw_skel), cmap="autumn", alpha=0.9)
    for r, c in inst_res["branch_points"]:
        axes[0, 2].plot(c, r, "yo", markersize=6, label="Branch Point")
    axes[0, 2].set_title(f"3. Raw Skeleton ({len(inst_res['branch_points'])} branch points)", fontsize=13, fontweight="bold")
    axes[0, 2].axis("off")

    # 4. Main medial spine (branches stripped)
    axes[0, 3].imshow(sub_img)
    axes[0, 3].imshow(np.ma.masked_where(~pruned_branches, pruned_branches), cmap="Reds", alpha=0.7)
    axes[0, 3].imshow(np.ma.masked_where(~main_spine, main_spine), cmap="cool", alpha=0.95)
    for r, c in inst_res["endpoints"]:
        axes[0, 3].plot(c, r, "r*", markersize=10, label="Spine Endpoint")
    axes[0, 3].set_title("4. Main Medial Spine (Pruned Branches in Red)", fontsize=13, fontweight="bold")
    axes[0, 3].axis("off")

    # 5. Outward Eikonal Distance
    im5 = axes[1, 0].imshow(np.ma.masked_where(~sub_mask, dist), cmap="viridis")
    axes[1, 0].contour(main_spine, levels=[0.5], colors="white", linewidths=1.2)
    plt.colorbar(im5, ax=axes[1, 0], fraction=0.046, pad=0.04, label="Distance (px)")
    axes[1, 0].set_title("5. Eikonal: Spine -> Boundary (0 at spine)", fontsize=13, fontweight="bold")
    axes[1, 0].axis("off")

    # 6. Omnipose Inward Distance
    im6 = axes[1, 1].imshow(np.ma.masked_where(~sub_mask, omni_dist), cmap="magma")
    axes[1, 1].contour(sub_mask, levels=[0.5], colors="white", linewidths=1.2)
    plt.colorbar(im6, ax=axes[1, 1], fraction=0.046, pad=0.04, label="Distance (px)")
    axes[1, 1].set_title("6. Contrast: Omnipose Inward (0 at boundary)", fontsize=13, fontweight="bold")
    axes[1, 1].axis("off")

    # 7. Level contours of Eikonal distance
    axes[1, 2].imshow(sub_img)
    cs = axes[1, 2].contour(dist, levels=np.linspace(1, max(1, dist.max()), 6), cmap="plasma", linewidths=1.5)
    axes[1, 2].clabel(cs, inline=True, fontsize=8)
    axes[1, 2].plot([c for r, c in inst_res["spine_coords"]], [r for r, c in inst_res["spine_coords"]], "g-", linewidth=2.0)
    axes[1, 2].set_title("7. Distance Level Contours from Spine", fontsize=13, fontweight="bold")
    axes[1, 2].axis("off")

    # 8. Dense Quiver vector field
    axes[1, 3].imshow(sub_img)
    step = max(2, sub_mask.shape[0] // 20)
    y_grid, x_grid = np.mgrid[0:sub_mask.shape[0]:step, 0:sub_mask.shape[1]:step]
    mask_sub = sub_mask[::step, ::step]
    axes[1, 3].quiver(
        x_grid[mask_sub],
        y_grid[mask_sub],
        ux[::step, ::step][mask_sub],
        -uy[::step, ::step][mask_sub],
        color="cyan",
        scale=20,
        width=0.005,
    )
    axes[1, 3].contour(main_spine, levels=[0.5], colors="lime", linewidths=1.5)
    axes[1, 3].contour(sub_mask, levels=[0.5], colors="yellow", linewidths=1.0)
    axes[1, 3].set_title("8. Outward Gradient Vectors", fontsize=13, fontweight="bold")
    axes[1, 3].axis("off")

    fig.suptitle(f"{title_prefix} - Single Instance Detailed Diagnostic (ID: {inst_id})", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"Saved instance zoom to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Visualize Medial Skeleton & Eikonal Distance pipeline.")
    parser.add_argument("--dataset_type", type=str, default="monuseg", choices=["monuseg", "glas"])
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--sample_name", type=str, default=None)
    parser.add_argument("--num_samples", type=int, default=3, help="Number of samples to process if sample_name is not provided.")
    parser.add_argument("--smoothing_factor", type=float, default=0.25, help="Smoothing factor for Eikonal distance iterations (default: 0.25).")
    parser.add_argument("--smooth", action="store_true", default=True, help="Apply smoothing after every iteration like Omnipose.")
    parser.add_argument("--no_smooth", dest="smooth", action="store_false", help="Disable iterative smoothing.")
    parser.add_argument("--output_dir", type=Path, default=None)
    args = parser.parse_args()

    artifact_dir = Path("/usr/mvl2/rgnm9/.gemini/antigravity/brain/df625b0c-8996-493e-b054-6087f75821e2")
    output_dir = args.output_dir or artifact_dir

    if args.dataset_type == "monuseg":
        data_dir = args.data_dir or (PROJECT_ROOT / "data" / "monuseg_train_full")
    else:
        data_dir = args.data_dir or (PROJECT_ROOT / "data" / "glas_train_full")

    all_samples = sorted([d for d in data_dir.iterdir() if d.is_dir() and (d / "image.npy").exists()])
    if not all_samples:
        raise FileNotFoundError(f"No samples found in {data_dir}")

    if args.sample_name:
        chosen_samples = [data_dir / args.sample_name]
    else:
        chosen_samples = all_samples[:args.num_samples]

    for chosen_sample in chosen_samples:
        print(f"\n=======================================================")
        print(f"Processing sample: {chosen_sample.name} ({args.dataset_type}) [smooth={args.smooth}, smoothing={args.smoothing_factor}]")
        print(f"=======================================================")
        image = np.load(chosen_sample / "image.npy")
        mask = np.load(chosen_sample / "mask.npy")

        smooth_tag = "smooth_on" if args.smooth else "smooth_off"
        full_canvas_out = output_dir / f"{args.dataset_type}_{chosen_sample.name}_eikonal_{smooth_tag}_full.png"
        plot_intermediate_steps_full_canvas(
            image=image,
            instance_mask=mask,
            output_path=full_canvas_out,
            title_prefix=f"{args.dataset_type.upper()} ({chosen_sample.name}) [{smooth_tag.replace('_', ' ').title()}]",
            smooth=args.smooth,
            smoothing_factor=args.smoothing_factor,
        )

        # Plot instance zoom for the largest instance in this sample
        unique_ids, counts = np.unique(mask[mask > 0], return_counts=True)
        if len(unique_ids) > 0:
            largest_id = unique_ids[np.argmax(counts)]
            inst_zoom_out = output_dir / f"{args.dataset_type}_{chosen_sample.name}_eikonal_{smooth_tag}_instance_{largest_id}.png"
            plot_single_instance_zoom(
                image=image,
                instance_mask=mask,
                inst_id=int(largest_id),
                output_path=inst_zoom_out,
                title_prefix=f"{args.dataset_type.upper()} ({chosen_sample.name}) [{smooth_tag.replace('_', ' ').title()}]",
                smooth=args.smooth,
                smoothing_factor=args.smoothing_factor,
            )


if __name__ == "__main__":
    main()
