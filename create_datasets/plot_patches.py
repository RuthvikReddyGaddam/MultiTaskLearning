# create_datasets/plot_patches.py
"""
Central CLI Plotting Tool for Dataset Ground Truth Previews.
Generates multi-panel inspection figures for precomputed full images or extracted patches.
"""

import argparse
from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from create_datasets.utils import load_full_sample
from create_datasets.plot_utils import save_full_image_preview


def plot_dataset_previews(
    data_dir: Path,
    output_dir: Path,
    num_samples: int = 10,
    se1_radius: int = 0,
    se2_radius: int = 7,
    flow_pad: int = 1,
    flow_per_instance: bool = True,
    flow_smooth: bool = False,
    flow_normalize: bool = True,
    flow_use_gpu: bool = False,
    flow_gaussian_sigma: float = 1.5,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check for sample directories (full size)
    sample_dirs = sorted([d for d in data_dir.glob("**/") if (d / "image.npy").exists()])

    if sample_dirs:
        print(f"Found {len(sample_dirs)} full image samples in {data_dir}. Generating previews for up to {num_samples}...")
        for idx, s_dir in enumerate(sample_dirs[:num_samples], start=1):
            sample_name = s_dir.name
            data = load_full_sample(s_dir)
            out_file = output_dir / f"{sample_name}_preview.png"
            save_full_image_preview(
                out_file,
                image=data["image"],
                mask=data["mask"],
                sdf=data["sdf"],
                hv_map=data["hv_map"],
                target_3class=data["target_3class"],
                target_4class=data["target_4class"],
                title=sample_name,
                se1_radius=se1_radius,
                se2_radius=se2_radius,
                flow_pad=flow_pad,
                flow_per_instance=flow_per_instance,
                flow_smooth=flow_smooth,
                flow_normalize=flow_normalize,
                flow_use_gpu=flow_use_gpu,
                flow_gaussian_sigma=flow_gaussian_sigma,
            )
            print(f"[{idx}/{min(len(sample_dirs), num_samples)}] Saved preview to {out_file}")
        return

    # Check for flat patch directory
    img_dir = data_dir / "images"
    mask_dir = data_dir / "instance_masks"
    if img_dir.is_dir() and any(img_dir.glob("*.npy")):
        patch_files = sorted(list(img_dir.glob("*.npy")))[:num_samples]
        print(f"Found patches in {data_dir}. Generating previews for up to {len(patch_files)}...")
        for idx, p_path in enumerate(patch_files, start=1):
            p_name = p_path.stem
            image = np.load(p_path)
            mask = np.load(mask_dir / f"{p_name}.npy") if (mask_dir / f"{p_name}.npy").exists() else None
            if mask is None:
                continue

            sdf_p = data_dir / "sdfs" / f"{p_name}.npy"
            hv_p = data_dir / "hv_maps" / f"{p_name}.npy"
            t3_p = data_dir / "targets_3class" / f"{p_name}.npy"
            t4_p = data_dir / "targets_4class" / f"{p_name}.npy"

            sdf = np.load(sdf_p) if sdf_p.exists() else None
            hv_map = np.load(hv_p) if hv_p.exists() else None
            t3 = np.load(t3_p) if t3_p.exists() else None
            t4 = np.load(t4_p) if t4_p.exists() else None

            out_file = output_dir / f"{p_name}_preview.png"
            save_full_image_preview(
                out_file,
                image=image,
                mask=mask,
                sdf=sdf,
                hv_map=hv_map,
                target_3class=t3,
                target_4class=t4,
                title=p_name,
                se1_radius=se1_radius,
                se2_radius=se2_radius,
                flow_pad=flow_pad,
                flow_per_instance=flow_per_instance,
                flow_smooth=flow_smooth,
                flow_normalize=flow_normalize,
                flow_use_gpu=flow_use_gpu,
                flow_gaussian_sigma=flow_gaussian_sigma,
            )
            print(f"[{idx}/{len(patch_files)}] Saved patch preview to {out_file}")
        return

    print(f"No valid image samples or patches found in {data_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate visual previews of full-size or patch ground truths.")
    parser.add_argument("--data_dir", type=Path, required=True, help="Path to full-size dataset or patch directory.")
    parser.add_argument("--output_dir", type=Path, default=PROJECT_ROOT / "data" / "previews")
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--se1_radius", type=int, default=0, help="JCell se1_radius for instance erosion before touching detection.")
    parser.add_argument("--se2_radius", type=int, default=7, help="JCell se2_radius for closing-residue gap detection.")
    parser.add_argument("--flow_pad", type=int, default=1, help="Omnipose flow bounding-box padding.")
    parser.add_argument("--flow_per_instance", action="store_true", dest="flow_per_instance", default=True, help="Compute Omnipose flow per instance (default: True).")
    parser.add_argument("--no_flow_per_instance", action="store_false", dest="flow_per_instance", help="Disable per-instance Omnipose flow computation.")
    parser.add_argument("--flow_smooth", action="store_true", default=False, help="Apply Omnipose flow smoothing.")
    parser.add_argument("--flow_normalize", action="store_true", dest="flow_normalize", default=True, help="Normalize Omnipose flow vectors (default: True).")
    parser.add_argument("--no_flow_normalize", action="store_false", dest="flow_normalize", help="Disable Omnipose flow normalization.")
    parser.add_argument("--flow_use_gpu", action="store_true", default=False, help="Use GPU for Omnipose flow computation.")
    parser.add_argument("--flow_gaussian_sigma", type=float, default=1.5, help="Sigma for single-step Gaussian smoothing on Eikonal distance field.")
    args = parser.parse_args()

    plot_dataset_previews(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_samples=args.num_samples,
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

