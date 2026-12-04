# create_datasets/monusac_train.py
import argparse
from pathlib import Path
import sys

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

# Deterministic patient-isolated validation split for MoNuSAC (8 validation patients across organ sites)
# Strictly disjoint from MoNuSAC Testing Data (replaced TCGA-A2-A0ES & TCGA-MP-A4T7 which overlap test)
# 38 training patients, 8 validation patients
MONUSAC_VAL_PATIENTS = (
    "TCGA-55-1594-01Z-00-DX1",  # Lung
    "TCGA-69-7760-01Z-00-DX1",  # Lung
    "TCGA-A2-A0CV-01Z-00-DX1",  # Breast (disjoint from test)
    "TCGA-B6-A0WZ-01Z-00-DX1",  # Kidney
    "TCGA-EJ-5505-01Z-00-DX1",  # Bladder
    "TCGA-KK-A59X-01Z-00-DX1",  # Kidney
    "TCGA-5P-A9K0-01Z-00-DX1",  # Kidney/Prostate (disjoint from test)
    "TCGA-UZ-A9PO-01Z-00-DX1",  # Bladder
)


def create_monusac_dataset(
    raw_dir: Path,
    output_dir: Path,
    val_output_dir: Optional[Path] = None,
    se1_radius: int = 0,
    se2_radius: int = 7,
    flow_pad: int = 1,
    flow_per_instance: bool = True,
    flow_smooth: bool = False,
    flow_normalize: bool = True,
    flow_use_gpu: bool = False,
    flow_gaussian_sigma: float = 1.5,
) -> None:
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if val_output_dir is not None:
        val_output_dir = val_output_dir.resolve()
        val_output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve raw training directory if subfolders exist
    for cand in ["MoNuSAC_Training_Data", "Training_Data", "train", "training"]:
        if (raw_dir / cand).is_dir():
            raw_dir = raw_dir / cand
            break

    patient_dirs = sorted([
        d for d in raw_dir.iterdir()
        if d.is_dir() and not any(k in d.name.lower() for k in ["test", "testing", "preview", "patch"])
    ])
    val_patients_set = set(MONUSAC_VAL_PATIENTS)

    if val_output_dir is not None:
        train_patient_dirs = [d for d in patient_dirs if d.name not in val_patients_set]
        val_patient_dirs = [d for d in patient_dirs if d.name in val_patients_set]
    else:
        train_patient_dirs = patient_dirs
        val_patient_dirs = []

    print(f"Found {len(train_patient_dirs)} training patient dirs and {len(val_patient_dirs)} validation patient dirs in {raw_dir}")

    def _process_patient_list(p_dirs, target_dir, split_name):
        counts_3c = {0: 0, 1: 0, 2: 0}
        counts_4c = {0: 0, 1: 0, 2: 0, 3: 0}
        total_subimages = 0

        for p_idx, p_dir in enumerate(p_dirs, start=1):
            patient_name = p_dir.name
            xml_files = sorted(p_dir.glob("*.xml"))

            for xml_path in xml_files:
                sub_name = xml_path.stem
                tif_path = p_dir / f"{sub_name}.tif"
                img_path = tif_path if tif_path.exists() else (p_dir / f"{sub_name}.svs")
                if not img_path.exists():
                    continue

                image = read_image(img_path)
                mask_4ch = read_mask(xml_path, shape=image.shape[:2])

                sdf = compute_instance_sdf(mask_4ch)
                boundary_map = compute_instance_boundary_maps(mask_4ch)
                hv_map = compute_hv_maps(
                    mask_4ch,
                    pad=flow_pad,
                    per_instance=flow_per_instance,
                    smooth=flow_smooth,
                    normalize=flow_normalize,
                    use_gpu=flow_use_gpu,
                    gaussian_sigma=flow_gaussian_sigma,
                )
                t3 = compute_3class_target(mask_4ch, se1_radius=se1_radius)
                t4 = compute_4class_target(mask_4ch, se1_radius=se1_radius, se2_radius=se2_radius)

                for c in counts_3c:
                    counts_3c[c] += int((t3 == c).sum())
                for c in counts_4c:
                    counts_4c[c] += int((t4 == c).sum())

                save_full_sample(
                    target_dir / patient_name / sub_name,
                    image=image,
                    mask=mask_4ch,
                    sdf=sdf,
                    hv_map=hv_map,
                    target_3class=t3,
                    target_4class=t4,
                    boundary_map=boundary_map,
                )
                total_subimages += 1

            print(f"[{split_name}] [{p_idx}/{len(p_dirs)}] Processed patient {patient_name} ({len(xml_files)} sub-images)")

        total_px_3c = sum(counts_3c.values())
        total_px_4c = sum(counts_4c.values())
        print("\n" + "=" * 60)
        print(f"MoNuSAC {split_name} Dataset - JCell Target Pixel Summary:")
        print("=" * 60)
        print(f"3-Class Targets (Total pixels: {total_px_3c:,}):")
        print(f"  Class 0 (Background):  {counts_3c[0]:>12,} ({counts_3c[0] / max(1, total_px_3c) * 100:>6.2f}%)")
        print(f"  Class 1 (Interior):    {counts_3c[1]:>12,} ({counts_3c[1] / max(1, total_px_3c) * 100:>6.2f}%)")
        print(f"  Class 2 (Touching):    {counts_3c[2]:>12,} ({counts_3c[2] / max(1, total_px_3c) * 100:>6.2f}%)")
        print("-" * 60)
        print(f"4-Class Targets (Total pixels: {total_px_4c:,}):")
        print(f"  Class 0 (Background):  {counts_4c[0]:>12,} ({counts_4c[0] / max(1, total_px_4c) * 100:>6.2f}%)")
        print(f"  Class 1 (Interior):    {counts_4c[1]:>12,} ({counts_4c[1] / max(1, total_px_4c) * 100:>6.2f}%)")
        print(f"  Class 2 (Touching):    {counts_4c[2]:>12,} ({counts_4c[2] / max(1, total_px_4c) * 100:>6.2f}%)")
        print(f"  Class 3 (Gap):         {counts_4c[3]:>12,} ({counts_4c[3] / max(1, total_px_4c) * 100:>6.2f}%)")
        print("=" * 60 + "\n")
        return total_subimages

    train_count = _process_patient_list(train_patient_dirs, output_dir, "Train")
    val_count = 0
    if val_output_dir is not None and val_patient_dirs:
        val_count = _process_patient_list(val_patient_dirs, val_output_dir, "Validation")

    print(f"Successfully created MoNuSAC train dataset at {output_dir} ({train_count} sub-images)")
    if val_output_dir is not None:
        print(f"Successfully created MoNuSAC validation dataset at {val_output_dir} ({val_count} sub-images)")


def main():
    parser = argparse.ArgumentParser(description="Create MoNuSAC train and validation dataset full-size representations.")
    default_raw = (
        PROJECT_ROOT / "data" / "MoNuSAC_images_and_annotations"
    )
    parser.add_argument("--raw_dir", type=Path, default=default_raw)
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "monusac_train_full")
    parser.add_argument("--val_output_dir", type=Path, default=PROJECT_ROOT / "data" / "monusac_val_full", help="Optional validation output directory.")
    parser.add_argument("--se1_radius", type=int, default=0, help="JCell SE1 radius for touching/interior boundary structuring element.")
    parser.add_argument("--se2_radius", type=int, default=7, help="JCell SE2 closing radius for inter-instance gap detection.")
    parser.add_argument("--flow_pad", type=int, default=1, help="Omnipose distance-field padding.")
    parser.add_argument("--flow_per_instance", action="store_true", default=True, help="Compute Omnipose flows per instance (default: True).")
    parser.add_argument("--no_flow_per_instance", action="store_false", dest="flow_per_instance", help="Disable per-instance Omnipose flow computation.")
    parser.add_argument("--flow_smooth", action="store_true", default=False, help="Smooth Omnipose distance field before gradient computation.")
    parser.add_argument("--flow_normalize", action="store_true", default=True, help="Normalize Omnipose flow vectors to unit length (default: True).")
    parser.add_argument("--no_flow_normalize", action="store_false", dest="flow_normalize", help="Disable unit-length normalization for Omnipose flow vectors.")
    parser.add_argument("--flow_use_gpu", action="store_true", default=False, help="Use GPU acceleration for Omnipose flow computation.")
    parser.add_argument("--flow_gaussian_sigma", type=float, default=1.5, help="Sigma for single-step Gaussian smoothing on Eikonal distance field.")
    args = parser.parse_args()
    create_monusac_dataset(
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
    )


if __name__ == "__main__":
    main()
