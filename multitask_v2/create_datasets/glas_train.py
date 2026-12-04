# create_datasets/glas_train.py
import argparse
from pathlib import Path
import sys

import re
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from create_datasets.utils import (
    read_image,
    read_mask,
    compute_instance_sdf,
    compute_instance_boundary_maps,
    compute_hv_maps,
    compute_3class_target,
    compute_4class_target,
    save_full_sample,
)

# Deterministic patient-isolated validation split for GLaS (Patients 3, 5, 7):
# 16 validation images (8 benign, 8 malignant: 50% / 50% balanced)
# 69 training images (29 benign, 40 malignant)
GLAS_VAL_PATIENTS = (3, 5, 7)
GLAS_VAL_IMAGES = (
    "train_17", "train_19", "train_2", "train_21", "train_34", "train_35",
    "train_4", "train_47", "train_48", "train_49", "train_52", "train_55",
    "train_58", "train_6", "train_75", "train_76"
)


def create_glas_dataset(
    raw_dir: Path,
    output_dir: Path,
    val_output_dir: Optional[Path] = None,
    se1_radius: int = 0,
    se2_radius: int = 15,
    flow_pad: int = 1,
    flow_per_instance: bool = True,
    flow_smooth: bool = False,
    flow_normalize: bool = True,
    flow_use_gpu: bool = False,
    flow_gaussian_sigma: float = 1.5,
    use_full_boundary: bool = True,
    boundary_thickness: int = 1,
) -> None:
    data_source = raw_dir / "Warwick_QU_Dataset" if (raw_dir / "Warwick_QU_Dataset").is_dir() else raw_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if val_output_dir is not None:
        val_output_dir = val_output_dir.resolve()
        val_output_dir.mkdir(parents=True, exist_ok=True)

    all_image_files = sorted([f for f in data_source.glob("train_*.bmp") if "_anno" not in f.stem])
    val_set = set(GLAS_VAL_IMAGES)

    if val_output_dir is not None:
        train_image_files = [f for f in all_image_files if f.stem not in val_set]
        val_image_files = [f for f in all_image_files if f.stem in val_set]
    else:
        train_image_files = all_image_files
        val_image_files = []

    print(f"Found {len(train_image_files)} training images and {len(val_image_files)} validation images in {data_source}")

    def _process_image_list(img_list, target_dir, split_name):
        counts_3c = {0: 0, 1: 0, 2: 0}
        counts_4c = {0: 0, 1: 0, 2: 0, 3: 0}

        for idx, img_path in enumerate(img_list, start=1):
            mask_path = data_source / f"{img_path.stem}_anno.bmp"
            image = read_image(img_path)
            mask = read_mask(mask_path)

            sdf = compute_instance_sdf(mask)
            boundary_map = compute_instance_boundary_maps(mask, thickness=boundary_thickness)
            hv_map = compute_hv_maps(
                mask,
                pad=flow_pad,
                per_instance=flow_per_instance,
                smooth=flow_smooth,
                normalize=flow_normalize,
                use_gpu=flow_use_gpu,
                gaussian_sigma=flow_gaussian_sigma,
            )
            t3 = compute_3class_target(
                mask,
                se1_radius=se1_radius,
                use_full_boundary=use_full_boundary,
                boundary_thickness=boundary_thickness,
            )
            t4 = compute_4class_target(
                mask,
                se1_radius=se1_radius,
                se2_radius=se2_radius,
                use_full_boundary=use_full_boundary,
                boundary_thickness=boundary_thickness,
            )

            for c in counts_3c:
                counts_3c[c] += int((t3 == c).sum())
            for c in counts_4c:
                counts_4c[c] += int((t4 == c).sum())

            save_full_sample(
                target_dir / img_path.stem,
                image=image,
                mask=mask,
                sdf=sdf,
                hv_map=hv_map,
                target_3class=t3,
                target_4class=t4,
                boundary_map=boundary_map,
            )
            print(f"[{split_name}] [{idx}/{len(img_list)}] Processed {img_path.stem}")

        total_px_3c = sum(counts_3c.values())
        total_px_4c = sum(counts_4c.values())
        print("\n" + "=" * 60)
        print(f"GLaS {split_name} Dataset - JCell Target Pixel Summary:")
        print("=" * 60)
        print(f"3-Class Targets (Total pixels: {total_px_3c:,}):")
        print(f"  Class 0 (Background):  {counts_3c[0]:>12,} ({counts_3c[0] / max(1, total_px_3c) * 100:>6.2f}%)")
        print(f"  Class 1 (Interior):    {counts_3c[1]:>12,} ({counts_3c[1] / max(1, total_px_3c) * 100:>6.2f}%)")
        c2_label = "Full Boundary" if use_full_boundary else "Touching"
        print(f"  Class 2 ({c2_label}):  {counts_3c[2]:>12,} ({counts_3c[2] / max(1, total_px_3c) * 100:>6.2f}%)")
        print("-" * 60)
        print(f"4-Class Targets (Total pixels: {total_px_4c:,}):")
        print(f"  Class 0 (Background):  {counts_4c[0]:>12,} ({counts_4c[0] / max(1, total_px_4c) * 100:>6.2f}%)")
        print(f"  Class 1 (Interior):    {counts_4c[1]:>12,} ({counts_4c[1] / max(1, total_px_4c) * 100:>6.2f}%)")
        print(f"  Class 2 ({c2_label}):  {counts_4c[2]:>12,} ({counts_4c[2] / max(1, total_px_4c) * 100:>6.2f}%)")
        print(f"  Class 3 (Gap):         {counts_4c[3]:>12,} ({counts_4c[3] / max(1, total_px_4c) * 100:>6.2f}%)")
        print("=" * 60 + "\n")

    _process_image_list(train_image_files, output_dir, "Train")
    if val_output_dir is not None and val_image_files:
        _process_image_list(val_image_files, val_output_dir, "Validation")

    print(f"Successfully created GLaS dataset at {output_dir}")
    if val_output_dir is not None:
        print(f"Successfully created GLaS validation dataset at {val_output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Create GLaS train and validation dataset full-size representations.")
    parser.add_argument("--raw_dir", type=Path, default=PROJECT_ROOT / "data" / "glas")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "glas_train_full")
    parser.add_argument("--val_output_dir", type=Path, default=PROJECT_ROOT / "data" / "glas_val_full", help="Optional validation output directory.")
    parser.add_argument("--se1_radius", type=int, default=0, help="JCell SE1 radius for touching/interior boundary structuring element.")
    parser.add_argument("--se2_radius", type=int, default=15, help="JCell SE2 closing radius for inter-instance gap detection.")
    parser.add_argument("--flow_pad", type=int, default=1, help="Omnipose distance-field padding.")
    parser.add_argument("--flow_per_instance", action="store_true", default=True, help="Compute Omnipose flows per instance (default: True).")
    parser.add_argument("--no_flow_per_instance", action="store_false", dest="flow_per_instance", help="Disable per-instance Omnipose flow computation.")
    parser.add_argument("--flow_smooth", action="store_true", default=False, help="Smooth Omnipose distance field before gradient computation.")
    parser.add_argument("--flow_normalize", action="store_true", default=True, help="Normalize Omnipose flow vectors to unit length (default: True).")
    parser.add_argument("--no_flow_normalize", action="store_false", dest="flow_normalize", help="Disable unit-length normalization for Omnipose flow vectors.")
    parser.add_argument("--flow_use_gpu", action="store_true", default=False, help="Use GPU acceleration for Omnipose flow computation.")
    parser.add_argument("--flow_gaussian_sigma", type=float, default=1.5, help="Sigma for single-step Gaussian smoothing on Eikonal distance field.")
    parser.add_argument("--use_full_boundary", action="store_true", default=True, help="Use full per-instance gland boundaries as J-Reg Class 2 instead of touching regions (default: True).")
    parser.add_argument("--no_use_full_boundary", action="store_false", dest="use_full_boundary", help="Use JCell touching regions as Class 2 instead of full gland boundaries.")
    parser.add_argument("--boundary_thickness", type=int, default=1, help="Pixel thickness for per-instance boundary maps (default: 1).")
    args = parser.parse_args()
    create_glas_dataset(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        val_output_dir=args.val_output_dir,
        se1_radius=args.se1_radius,
        se2_radius=args.se2_radius,
        flow_pad=args.flow_pad,
        flow_per_instance=args.flow_per_instance,
        flow_smooth=args.flow_smooth,
        flow_normalize=args.flow_normalize,
        flow_use_gpu=args.flow_use_gpu,
        flow_gaussian_sigma=args.flow_gaussian_sigma,
        use_full_boundary=args.use_full_boundary,
        boundary_thickness=args.boundary_thickness,
    )


if __name__ == "__main__":
    main()
