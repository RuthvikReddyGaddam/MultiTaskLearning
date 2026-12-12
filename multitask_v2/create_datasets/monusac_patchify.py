# create_datasets/monusac_patchify.py
import argparse
from pathlib import Path
import sys
from typing import Optional
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from create_datasets.utils import (
    load_full_sample,
    get_patch_starts,
    pad_patch_reflect,
    pad_and_recalculate_gt_if_needed,
    save_patch,
)
from create_datasets.plot_utils import save_full_image_preview


def patchify_monusac_dataset(
    data_dir: Path,
    output_dir: Path,
    patch_size: int = 512,
    stride: Optional[int] = None,
    save_previews: bool = True,
    preview_dir: Optional[Path] = None,
    se1_radius: int = 0,
    se2_radius: int = 7,
    flow_pad: int = 1,
    flow_per_instance: bool = True,
    flow_smooth: bool = False,
    flow_normalize: bool = True,
    flow_use_gpu: bool = False,
    flow_gaussian_sigma: float = 1.5,
    min_valid_fraction: float = 0.0,
) -> None:
    dirs = {
        "images": output_dir / "images",
        "instance_masks": output_dir / "instance_masks",
        "binary_masks": output_dir / "binary_masks",
        "boundary_masks": output_dir / "boundary_masks",
        "sdfs": output_dir / "sdfs",
        "hv_maps": output_dir / "hv_maps",
        "targets_3class": output_dir / "targets_3class",
        "targets_4class": output_dir / "targets_4class",
        "loss_masks": output_dir / "loss_masks",
        "valid_masks": output_dir / "valid_masks",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    if save_previews:
        preview_dir = preview_dir or (data_dir.parent / "previews" / "monusac")
        preview_dir.mkdir(parents=True, exist_ok=True)

    # Find all sub-image directories containing image.npy
    sub_dirs = sorted([p.parent for p in data_dir.rglob("image.npy")])
    print(f"Found {len(sub_dirs)} sub-images in {data_dir}")

    total_patches = 0
    skipped_low_valid = 0
    for idx, s_dir in enumerate(sub_dirs, start=1):
        sub_name = s_dir.name
        data = load_full_sample(s_dir)

        image = data["image"]
        mask = data["mask"]  # [4, H, W]
        sdf = data["sdf"]
        hv_map = data["hv_map"]
        t3 = data["target_3class"]
        t4 = data["target_4class"]
        boundary_map = data.get("boundary_map")
        if boundary_map is None and mask is not None:
            from create_datasets.utils import compute_instance_boundary_maps
            boundary_map = compute_instance_boundary_maps(mask)

        if save_previews and preview_dir is not None:
            save_full_image_preview(
                preview_dir / f"{sub_name}.png",
                image=image,
                mask=mask,
                sdf=sdf,
                hv_map=hv_map,
                target_3class=t3,
                target_4class=t4,
                boundary_map=boundary_map,
                title=sub_name,
                se1_radius=se1_radius,
                se2_radius=se2_radius,
                flow_pad=flow_pad,
                flow_per_instance=flow_per_instance,
                flow_smooth=flow_smooth,
                flow_normalize=flow_normalize,
                flow_use_gpu=flow_use_gpu,
                flow_gaussian_sigma=flow_gaussian_sigma,
            )

        # If image is smaller than patch_size, reflect-pad and recalculate all GT on the padded canvas
        image, mask, sdf, hv_map, t3, t4, boundary_map, loss_mask = pad_and_recalculate_gt_if_needed(
            image=image,
            mask=mask,
            patch_size=patch_size,
            sdf=sdf,
            hv_map=hv_map,
            target_3class=t3,
            target_4class=t4,
            boundary_map=boundary_map,
            se1_radius=se1_radius,
            se2_radius=se2_radius,
            flow_pad=flow_pad,
            flow_per_instance=flow_per_instance,
            flow_smooth=flow_smooth,
            flow_normalize=flow_normalize,
            flow_use_gpu=flow_use_gpu,
            flow_gaussian_sigma=flow_gaussian_sigma,
        )

        h, w = image.shape[:2]
        y_starts = get_patch_starts(h, patch_size, stride)
        x_starts = get_patch_starts(w, patch_size, stride)

        for y in y_starts:
            for x in x_starts:
                patch_name = f"{sub_name}_y{y}_x{x}"
                img_p = image[y : y + patch_size, x : x + patch_size]
                mask_p = mask[:, y : y + patch_size, x : x + patch_size]
                sdf_p = sdf[y : y + patch_size, x : x + patch_size] if sdf is not None else None
                hv_p = hv_map[:, y : y + patch_size, x : x + patch_size] if hv_map is not None else None
                t3_p = t3[y : y + patch_size, x : x + patch_size] if t3 is not None else None
                t4_p = t4[y : y + patch_size, x : x + patch_size] if t4 is not None else None
                bound_p = boundary_map[:, y : y + patch_size, x : x + patch_size] if boundary_map is not None else None
                loss_p = loss_mask[y : y + patch_size, x : x + patch_size] if loss_mask is not None else None

                img_p, mask_p, sdf_p, hv_p, t3_p, t4_p, bound_p, loss_p = pad_patch_reflect(
                    image=img_p,
                    mask=mask_p,
                    patch_size=patch_size,
                    sdf=sdf_p,
                    hv_map=hv_p,
                    target_3class=t3_p,
                    target_4class=t4_p,
                    boundary_map=bound_p,
                    loss_mask=loss_p,
                )

                if loss_p is not None:
                    valid_frac = float(loss_p.mean())
                    if min_valid_fraction > 0.0 and valid_frac < min_valid_fraction:
                        skipped_low_valid += 1
                        continue
                    if valid_frac < 0.05:
                        print(f"[Warning] Low valid tissue fraction ({valid_frac:.4f}) in MoNuSAC patch {patch_name}")

                save_patch(dirs, patch_name, img_p, mask_p, sdf_p, hv_p, t3_p, t4_p, boundary_map=bound_p, loss_mask=loss_p)
                total_patches += 1

        print(f"[{idx}/{len(sub_dirs)}] Processed {sub_name}")

    print(f"Finished patchifying MoNuSAC: saved {total_patches} patches to {output_dir} (skipped_low_valid={skipped_low_valid})")


def main():
    parser = argparse.ArgumentParser(description="Patchify MoNuSAC precomputed full representations.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config path.")
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--patch_size", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None, help="Optional fixed stride. If omitted, uses adaptive stride (minimum patches with evenly distributed overlap).")
    parser.add_argument("--save_previews", action="store_true", default=True, help="Save full-size previews in data folder (default: True).")
    parser.add_argument("--no_previews", action="store_false", dest="save_previews", help="Disable preview generation.")
    parser.add_argument("--preview_dir", type=Path, default=None, help="Directory to save full-size previews (defaults to data/previews/monusac).")
    parser.add_argument("--se1_radius", type=int, default=0, help="JCell structuring element 1 radius (default: 0).")
    parser.add_argument("--se2_radius", type=int, default=7, help="JCell structuring element 2 radius (default: 7).")
    parser.add_argument("--flow_pad", type=int, default=1, help="Omnipose flow computation padding (default: 1).")
    parser.add_argument("--flow_per_instance", action="store_true", default=True, help="Compute Omnipose flows per instance (default: True).")
    parser.add_argument("--no_flow_per_instance", action="store_false", dest="flow_per_instance", help="Disable per-instance Omnipose flow computation.")
    parser.add_argument("--flow_smooth", action="store_true", default=False, help="Smooth Omnipose flow fields (default: False).")
    parser.add_argument("--flow_normalize", action="store_true", default=True, help="Normalize Omnipose flow fields (default: True).")
    parser.add_argument("--no_flow_normalize", action="store_false", dest="flow_normalize", help="Disable Omnipose flow normalization.")
    parser.add_argument("--flow_use_gpu", action="store_true", default=False, help="Use GPU for Omnipose flow computation (default: False).")
    parser.add_argument("--flow_gaussian_sigma", type=float, default=1.5, help="Sigma for single-step Gaussian smoothing on Eikonal distance field.")
    parser.add_argument("--min_valid_fraction", type=float, default=0.0, help="Skip patches whose valid unpadded loss_mask fraction is below this threshold (default: 0.0).")
    args = parser.parse_args()

    data_dir = args.data_dir
    output_dir = args.output_dir
    patch_size = args.patch_size

    if args.config and args.config.exists():
        import yaml
        with open(args.config) as f:
            cfg = yaml.safe_load(f)
        ds_cfg = cfg.get("dataset", {})
        if patch_size is None:
            patch_size = ds_cfg.get("patch_size", 512)
        if output_dir is None and "data_dir" in ds_cfg:
            output_dir = Path(ds_cfg["data_dir"])
        elif output_dir is None and "monusac_dir" in ds_cfg:
            output_dir = Path(ds_cfg["monusac_dir"])

    data_dir = data_dir or (PROJECT_ROOT / "data" / "monusac_train_full")
    patch_size = patch_size or 512
    output_dir = output_dir or (PROJECT_ROOT / "data" / f"monusac_train_patch_{patch_size}")

    patchify_monusac_dataset(
        data_dir=data_dir,
        output_dir=output_dir,
        patch_size=patch_size,
        stride=args.stride,
        save_previews=args.save_previews,
        preview_dir=args.preview_dir,
        se1_radius=args.se1_radius,
        se2_radius=args.se2_radius,
        flow_pad=args.flow_pad,
        flow_per_instance=args.flow_per_instance,
        flow_smooth=args.flow_smooth,
        flow_normalize=args.flow_normalize,
        flow_use_gpu=args.flow_use_gpu,
        flow_gaussian_sigma=args.flow_gaussian_sigma,
        min_valid_fraction=args.min_valid_fraction,
    )


if __name__ == "__main__":
    main()
