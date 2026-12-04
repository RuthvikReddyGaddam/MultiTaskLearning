# create_datasets/monuseg_train.py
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

MONUSEG_TRAIN_PATIENTS = (
    "TCGA-A7-A13E-01Z-00-DX1",
    "TCGA-A7-A13F-01Z-00-DX1",
    "TCGA-AR-A1AK-01Z-00-DX1",
    "TCGA-AR-A1AS-01Z-00-DX1",
    "TCGA-E2-A1B5-01Z-00-DX1",
    "TCGA-E2-A14V-01Z-00-DX1",
    "TCGA-B0-5711-01Z-00-DX1",
    "TCGA-HE-7128-01Z-00-DX1",
    "TCGA-HE-7129-01Z-00-DX1",
    "TCGA-HE-7130-01Z-00-DX1",
    "TCGA-B0-5710-01Z-00-DX1",
    "TCGA-B0-5698-01Z-00-DX1",
    "TCGA-18-5592-01Z-00-DX1",
    "TCGA-38-6178-01Z-00-DX1",
    "TCGA-49-4488-01Z-00-DX1",
    "TCGA-50-5931-01Z-00-DX1",
    "TCGA-21-5784-01Z-00-DX1",
    "TCGA-21-5786-01Z-00-DX1",
    "TCGA-G9-6336-01Z-00-DX1",
    "TCGA-G9-6348-01Z-00-DX1",
    "TCGA-G9-6356-01Z-00-DX1",
    "TCGA-G9-6363-01Z-00-DX1",
    "TCGA-CH-5767-01Z-00-DX1",
    "TCGA-G9-6362-01Z-00-DX1",
    "TCGA-DK-A2I6-01A-01-TS1",
    "TCGA-G2-A2EK-01A-02-TSB",
    "TCGA-AY-A8YK-01A-01-TS1",
    "TCGA-NH-A8F7-01A-01-TS1",
    "TCGA-KB-A93J-01A-01-TS1",
    "TCGA-RD-A8N9-01A-01-TS1",
)

MONUSEG_VAL_PATIENTS = (
    "TCGA-BC-A217-01Z-00-DX1",
    "TCGA-F9-A8NY-01Z-00-DX1",
    "TCGA-FG-A87N-01Z-00-DX1",
    "TCGA-MH-A561-01Z-00-DX1",
    "TCGA-UZ-A9PJ-01Z-00-DX1",
    "TCGA-UZ-A9PN-01Z-00-DX1",
    "TCGA-XS-A8TJ-01Z-00-DX1",
)


def create_monuseg_dataset(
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

    image_dir = raw_dir / "Tissue Images"
    xml_dir = raw_dir / "Annotations"

    all_image_files = sorted(image_dir.glob("*.tif"))
    train_ids = set(MONUSEG_TRAIN_PATIENTS)
    val_ids = set(MONUSEG_VAL_PATIENTS)

    train_image_files = [f for f in all_image_files if any(vid in f.stem for vid in train_ids)]
    val_image_files = [f for f in all_image_files if any(vid in f.stem for vid in val_ids)]
    print(f"Found {len(train_image_files)} training images and {len(val_image_files)} validation images in {image_dir}")

    def _process_image_list(img_list, out_dir, split_name):
        counts_3c = {0: 0, 1: 0, 2: 0}
        counts_4c = {0: 0, 1: 0, 2: 0, 3: 0}
        for idx, img_path in enumerate(img_list, start=1):
            patient_name = img_path.stem
            # Match patient name cleanly
            all_known = train_ids | val_ids
            for cand in all_known:
                if cand in img_path.stem:
                    patient_name = cand
                    break

            xml_path = xml_dir / f"{patient_name}.xml"
            if not xml_path.exists():
                xml_candidates = list(xml_dir.glob(f"*{patient_name}*.xml"))
                if xml_candidates:
                    xml_path = xml_candidates[0]

            image = read_image(img_path)
            mask = read_mask(xml_path, shape=image.shape[:2])

            sdf = compute_instance_sdf(mask)
            boundary_map = compute_instance_boundary_maps(mask)
            hv_map = compute_hv_maps(
                mask,
                pad=flow_pad,
                per_instance=flow_per_instance,
                smooth=flow_smooth,
                normalize=flow_normalize,
                use_gpu=flow_use_gpu,
                gaussian_sigma=flow_gaussian_sigma,
            )
            t3 = compute_3class_target(mask, se1_radius=se1_radius)
            t4 = compute_4class_target(mask, se1_radius=se1_radius, se2_radius=se2_radius)

            for c in counts_3c:
                counts_3c[c] += int((t3 == c).sum())
            for c in counts_4c:
                counts_4c[c] += int((t4 == c).sum())

            save_full_sample(
                out_dir / patient_name,
                image=image,
                mask=mask,
                sdf=sdf,
                hv_map=hv_map,
                target_3class=t3,
                target_4class=t4,
                boundary_map=boundary_map,
            )
            print(f"[{split_name} {idx}/{len(img_list)}] Processed {patient_name}")

        return counts_3c, counts_4c

    # 1. Process 30 training images
    counts_3c_train, counts_4c_train = _process_image_list(train_image_files, output_dir, "Train")

    # 2. Process 7 validation images if val_output_dir provided
    if val_output_dir is not None and val_image_files:
        _process_image_list(val_image_files, val_output_dir, "Val")

    total_px_3c = sum(counts_3c_train.values())
    total_px_4c = sum(counts_4c_train.values())
    print("\n" + "=" * 60)
    print("MoNuSeg Training Dataset - JCell Target Pixel Summary:")
    print("=" * 60)
    print(f"3-Class Targets (Total pixels: {total_px_3c:,}):")
    print(f"  Class 0 (Background):  {counts_3c_train[0]:>12,} ({counts_3c_train[0] / max(1, total_px_3c) * 100:>6.2f}%)")
    print(f"  Class 1 (Interior):    {counts_3c_train[1]:>12,} ({counts_3c_train[1] / max(1, total_px_3c) * 100:>6.2f}%)")
    print(f"  Class 2 (Touching):    {counts_3c_train[2]:>12,} ({counts_3c_train[2] / max(1, total_px_3c) * 100:>6.2f}%)")
    print("-" * 60)
    print(f"4-Class Targets (Total pixels: {total_px_4c:,}):")
    print(f"  Class 0 (Background):  {counts_4c_train[0]:>12,} ({counts_4c_train[0] / max(1, total_px_4c) * 100:>6.2f}%)")
    print(f"  Class 1 (Interior):    {counts_4c_train[1]:>12,} ({counts_4c_train[1] / max(1, total_px_4c) * 100:>6.2f}%)")
    print(f"  Class 2 (Touching):    {counts_4c_train[2]:>12,} ({counts_4c_train[2] / max(1, total_px_4c) * 100:>6.2f}%)")
    print(f"  Class 3 (Gap):         {counts_4c_train[3]:>12,} ({counts_4c_train[3] / max(1, total_px_4c) * 100:>6.2f}%)")
    print("=" * 60 + "\n")

    print(f"Successfully created MoNuSeg train dataset at {output_dir}")
    if val_output_dir is not None:
        print(f"Successfully created MoNuSeg val dataset at {val_output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Create MoNuSeg train dataset full-size representations.")
    parser.add_argument("--raw_dir", type=Path, default=PROJECT_ROOT / "data" / "MoNuSegTrain")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "monuseg_train_full")
    parser.add_argument("--val_output_dir", type=Path, default=PROJECT_ROOT / "data" / "monuseg_val_full")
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
    create_monuseg_dataset(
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
