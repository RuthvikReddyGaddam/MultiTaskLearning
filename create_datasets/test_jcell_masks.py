#!/usr/bin/env python3
"""
create_datasets/test_jcell_masks.py

Test and compare JCell library (inst2sem) for generating 3-class and 4-class semantic masks
from instance mask ground truth for GLaS (gland segmentation) and MoNuSeg (nuclei segmentation).

J4 Semantic Classes:
  0: Background
  1: Cell / Gland Interior Core
  2: Touching (physical contact interface between distinct instances)
  3: Gap (narrow background valleys / crevices between instances)

Produces:
  - Quantitative class distributions and comparison against existing project targets
  - High-resolution visual comparison figures (Original RGB, Instance IDs, Existing Targets, JCell Targets)
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import tifffile

try:
    from jcell import jcell_inst2sem2D
except ImportError:
    print("Error: jcell not found in current Python environment.")
    print("Run with: ../newimp/sdenet-mmcv-loc/bin/python create_datasets/test_jcell_masks.py")
    sys.exit(1)


# Color Palettes
# 0: Background (Black)
# 1: Interior   (Emerald Green)
# 2: Touching   (Royal Blue)
# 3: Gap        (Crimson Red)
PALETTE_4CLASS = np.array([
    [0, 0, 0],          # 0: Background
    [46, 204, 113],     # 1: Interior
    [41, 128, 185],     # 2: Touching
    [231, 76, 60],      # 3: Gap
], dtype=np.uint8)

PALETTE_3CLASS = np.array([
    [0, 0, 0],          # 0: Background
    [46, 204, 113],     # 1: Interior
    [41, 128, 185],     # 2: Touching
], dtype=np.uint8)


def colorize_semantic(mask: np.ndarray, num_classes: int = 4) -> np.ndarray:
    """Map integer class indices to RGB colors."""
    palette = PALETTE_4CLASS if num_classes == 4 else PALETTE_3CLASS
    h, w = mask.shape[:2]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for c in range(min(num_classes, len(palette))):
        rgb[mask == c] = palette[c]
    return rgb


def colorize_instances(inst_mask: np.ndarray) -> np.ndarray:
    """Colorize instance mask with distinct pseudo-random colors."""
    h, w = inst_mask.shape[:2]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    unique_ids = np.unique(inst_mask)
    unique_ids = unique_ids[unique_ids > 0]
    if len(unique_ids) == 0:
        return rgb
    
    np.random.seed(42)
    colors = np.random.randint(50, 255, size=(len(unique_ids), 3), dtype=np.uint8)
    for idx, inst_id in enumerate(unique_ids):
        rgb[inst_mask == inst_id] = colors[idx]
    return rgb


def run_jcell_conversion(
    instance_mask: np.ndarray,
    se1_radius: int = 0,
    se2_radius: int = 7,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes 3-class and 4-class semantic masks using jcell.
    se1_radius: disk radius for touching class dilation (0 = contact seam only)
    se2_radius: disk radius for gap class closing residue (0 = disabled, >0 = gap class enabled)
    """
    # 3-class mask (0: bg, 1: cell, 2: touching)
    mask_3c = jcell_inst2sem2D(instance_mask, se1_radius=se1_radius, se2_radius=0)
    
    # 4-class mask (0: bg, 1: cell, 2: touching, 3: gap)
    mask_4c = jcell_inst2sem2D(instance_mask, se1_radius=se1_radius, se2_radius=se2_radius)
    
    return mask_3c, mask_4c


def process_dataset_samples(
    dataset_name: str,
    full_data_dir: Path,
    output_dir: Path,
    num_samples: int = 5,
    se1_radius: int = 0,
    se2_radius: int = 7,
) -> List[Dict]:
    """Process and compare samples for a given dataset."""
    sample_dirs = sorted([d for d in full_data_dir.iterdir() if d.is_dir()])[:num_samples]
    results = []

    print(f"\n{'='*75}")
    print(f" Processing {dataset_name} ({len(sample_dirs)} samples, se1={se1_radius}, se2={se2_radius})")
    print(f"{'='*75}")

    for s_idx, sample_dir in enumerate(sample_dirs, 1):
        sample_name = sample_dir.name
        img_path = sample_dir / "image.npy"
        mask_path = sample_dir / "mask.npy"
        t3_path = sample_dir / "target_3class.npy"
        t4_path = sample_dir / "target_4class.npy"

        if not mask_path.exists():
            print(f"  [Skipping] {sample_name}: mask.npy not found")
            continue

        inst_mask = np.load(mask_path)
        image = np.load(img_path) if img_path.exists() else None
        existing_t3 = np.load(t3_path) if t3_path.exists() else None
        existing_t4 = np.load(t4_path) if t4_path.exists() else None

        # Execute Jcell conversion
        jcell_3c, jcell_4c = run_jcell_conversion(
            inst_mask,
            se1_radius=se1_radius,
            se2_radius=se2_radius,
        )

        # Validation Checks
        assert jcell_3c.shape == inst_mask.shape, f"Shape mismatch in 3c: {jcell_3c.shape} vs {inst_mask.shape}"
        assert jcell_4c.shape == inst_mask.shape, f"Shape mismatch in 4c: {jcell_4c.shape} vs {inst_mask.shape}"
        assert set(np.unique(jcell_3c)).issubset({0, 1, 2}), f"Invalid classes in 3c: {np.unique(jcell_3c)}"
        assert set(np.unique(jcell_4c)).issubset({0, 1, 2, 3}), f"Invalid classes in 4c: {np.unique(jcell_4c)}"

        # Class counts
        num_instances = len(np.unique(inst_mask)) - 1
        j3_counts = {int(k): int(v) for k, v in zip(*np.unique(jcell_3c, return_counts=True))}
        j4_counts = {int(k): int(v) for k, v in zip(*np.unique(jcell_4c, return_counts=True))}
        ex3_counts = {int(k): int(v) for k, v in zip(*np.unique(existing_t3, return_counts=True))} if existing_t3 is not None else {}
        ex4_counts = {int(k): int(v) for k, v in zip(*np.unique(existing_t4, return_counts=True))} if existing_t4 is not None else {}

        sample_res = {
            "dataset": dataset_name,
            "sample": sample_name,
            "shape": inst_mask.shape,
            "instances": num_instances,
            "jcell_3c": j3_counts,
            "jcell_4c": j4_counts,
            "existing_3c": ex3_counts,
            "existing_4c": ex4_counts,
        }
        results.append(sample_res)

        print(f"[{s_idx}/{len(sample_dirs)}] {sample_name} (instances: {num_instances})")
        print(f"   JCell 3-Class: {j3_counts}")
        print(f"   JCell 4-Class: {j4_counts}")
        if existing_t4 is not None:
            print(f"   Exist 4-Class: {ex4_counts}")

        # Save visual comparison
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        # Top Row
        if image is not None:
            axes[0, 0].imshow(image)
            axes[0, 0].set_title(f"{dataset_name} RGB: {sample_name}")
        else:
            axes[0, 0].text(0.5, 0.5, "No Image", ha="center")
        axes[0, 0].axis("off")

        axes[0, 1].imshow(colorize_instances(inst_mask))
        axes[0, 1].set_title(f"Instance Ground Truth ({num_instances} objs)")
        axes[0, 1].axis("off")

        if existing_t3 is not None:
            axes[0, 2].imshow(colorize_semantic(existing_t3, 3))
            axes[0, 2].set_title(f"Existing 3-Class (Touch: {ex3_counts.get(2, 0):,})")
        else:
            axes[0, 2].axis("off")
        axes[0, 2].axis("off")

        # Bottom Row
        axes[1, 0].imshow(colorize_semantic(jcell_3c, 3))
        axes[1, 0].set_title(f"JCell 3-Class (Touch: {j3_counts.get(2, 0):,})")
        axes[1, 0].axis("off")

        if existing_t4 is not None:
            axes[1, 1].imshow(colorize_semantic(existing_t4, 4))
            axes[1, 1].set_title(f"Existing 4-Class (Gap: {ex4_counts.get(3, 0):,})")
        else:
            axes[1, 1].axis("off")
        axes[1, 1].axis("off")

        axes[1, 2].imshow(colorize_semantic(jcell_4c, 4))
        axes[1, 2].set_title(f"JCell 4-Class (Gap: {j4_counts.get(3, 0):,})")
        axes[1, 2].axis("off")

        plt.suptitle(
            f"{dataset_name} - {sample_name} | JCell Parameters: se1={se1_radius}, se2={se2_radius}\n"
            "Colors: Black=BG (0), Green=Interior (1), Blue=Touching (2), Red=Gap (3)",
            fontsize=12,
        )
        plt.tight_layout()

        out_img_path = output_dir / f"{dataset_name}_{sample_name}_jcell_comparison.png"
        plt.savefig(out_img_path, dpi=150, bbox_inches="tight")
        plt.close()

    return results


def main():
    parser = argparse.ArgumentParser(description="Test JCell 3-class and 4-class mask calculation on GLaS and MoNuSeg.")
    parser.add_argument("--glas_dir", type=Path, default=Path("data/glas_train_full"))
    parser.add_argument("--monuseg_dir", type=Path, default=Path("data/monuseg_train_full"))
    parser.add_argument("--output_dir", type=Path, default=Path("eval_results/jcell_comparison"))
    parser.add_argument("--num_samples", type=int, default=5, help="Number of samples per dataset to evaluate.")
    parser.add_argument("--monuseg_se1", type=int, default=0, help="MoNuSeg touching dilation radius.")
    parser.add_argument("--monuseg_se2", type=int, default=7, help="MoNuSeg gap closing radius.")
    parser.add_argument("--glas_se1", type=int, default=0, help="GLaS touching dilation radius.")
    parser.add_argument("--glas_se2", type=int, default=15, help="GLaS gap closing radius (macro gland structures).")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Test MoNuSeg
    monuseg_results = process_dataset_samples(
        dataset_name="MoNuSeg",
        full_data_dir=args.monuseg_dir,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        se1_radius=args.monuseg_se1,
        se2_radius=args.monuseg_se2,
    )

    # 2. Test GLaS
    glas_results = process_dataset_samples(
        dataset_name="GLaS",
        full_data_dir=args.glas_dir,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
        se1_radius=args.glas_se1,
        se2_radius=args.glas_se2,
    )

    # Summary Report
    print(f"\n{'='*75}")
    print("                     JCELL EVALUATION SUMMARY REPORT")
    print(f"{'='*75}")
    print(f"JCell Version: 0.0.4")
    print(f"Output Directory: {args.output_dir.resolve()}")
    print("-" * 75)
    print(f"{'Dataset':<10} | {'Sample':<22} | {'Instances':<9} | {'J3 Touching':<11} | {'J4 Gap':<10} | {'Exist Gap':<10}")
    print("-" * 75)
    for r in monuseg_results + glas_results:
        exist_gap = r["existing_4c"].get(3, 0)
        j_touch = r["jcell_3c"].get(2, 0)
        j_gap = r["jcell_4c"].get(3, 0)
        print(f"{r['dataset']:<10} | {r['sample']:<22} | {r['instances']:<9} | {j_touch:<11} | {j_gap:<10} | {exist_gap:<10}")
    print(f"{'='*75}\n")


if __name__ == "__main__":
    main()

