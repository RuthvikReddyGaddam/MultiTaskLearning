# utils/test_dataset_utils.py
"""
Utilities for discovering and loading test datasets (GLaS, MoNuSeg, and MoNuSAC)
from their raw or preprocessed storage locations.

Provides uniform discovery of full-size test images and corresponding ground-truth
annotations across single-task and multi-task evaluation workflows.
"""

from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import numpy as np

from create_datasets.utils import (
    read_image,
    read_mask,
    read_ambiguous_mask,
    MONUSAC_CLASS_TO_IDX,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CANONICAL_TEST_PATHS = {
    "glas": [
        PROJECT_ROOT / "data" / "glas_test",
        PROJECT_ROOT / "data" / "glas" / "Warwick_QU_Dataset",
        PROJECT_ROOT / "data" / "glas",
    ],
    "monuseg": [
        PROJECT_ROOT / "data" / "monuseg_test",
        PROJECT_ROOT / "data" / "MoNuSegTestData",
    ],
    "monusac": [
        PROJECT_ROOT / "data" / "monusac_test",
        PROJECT_ROOT / "data" / "MoNuSAC Testing Data and Annotations",
    ],
    "tnbc": [
        PROJECT_ROOT / "data" / "TNBC_NucleiSegmentation",
        PROJECT_ROOT / "data" / "tnbc",
        PROJECT_ROOT / "data" / "TNBC",
        PROJECT_ROOT / "data" / "tnbc_test",
        PROJECT_ROOT / "data" / "TNBC_test",
        PROJECT_ROOT / "data" / "tnbc_patches",
        PROJECT_ROOT / "data" / "TNBC_patches",
        PROJECT_ROOT / "data" / "TNBC_Test",
        PROJECT_ROOT / "data" / "TNBC_dataset",
        Path("/cluster/VAST/civalab/users/rgnm9/newimp/data/TNBC_NucleiSegmentation"),
        Path("/cluster/VAST/civalab/users/rgnm9/newimp/data/tnbc"),
        Path("/cluster/VAST/civalab/users/rgnm9/newimp/data/TNBC"),
    ],
}


def normalize_dataset_name(dataset: str) -> str:
    """Normalize aliases for dataset names to canonical keys: 'glas', 'monuseg', 'monusac', 'tnbc'."""
    d = str(dataset).strip().lower()
    if d in ("glas", "gland", "warwick"):
        return "glas"
    elif d in ("monuseg", "cell", "nuclei"):
        return "monuseg"
    elif d in ("monusac", "phenotype", "multiclass"):
        return "monusac"
    elif d in ("tnbc", "triple_negative", "tnbc_patches", "tnbc_test", "tnbc_dataset"):
        return "tnbc"
    return d


def resolve_test_dir(dataset_name: str, candidate_dir: Optional[Union[str, Path]] = None) -> Optional[Path]:
    """
    Resolve test directory: checks candidate_dir first, then checks canonical paths.
    """
    dataset_name = normalize_dataset_name(dataset_name)

    if candidate_dir:
        cand_p = Path(candidate_dir).resolve()
        if cand_p.is_dir():
            return cand_p

    for default_p in CANONICAL_TEST_PATHS.get(dataset_name, []):
        cand_p = Path(default_p).resolve()
        if cand_p.is_dir():
            return cand_p

    return None


def resolve_eval_save_dir(
    save_dir_override: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    default_technique: str = "evaluation",
    dataset: str = "dataset",
    checkpoint_path: Optional[str] = None,
) -> Path:
    """
    Resolves the evaluation results directory following the standard hierarchy:
        <root> / <technique> / <dataset> / <model_name>

    Args:
        save_dir_override: Explicit CLI --save_dir if passed by user.
        config: Loaded experiment YAML configuration dictionary.
        default_technique: Canonical technique name (e.g. 'flow', 'binary', '4class_j', '3class_j', 'phenotype', 'multitask').
        dataset: Dataset being evaluated ('glas', 'monuseg', 'monusac', 'tnbc').
        checkpoint_path: Optional model checkpoint path used to infer model/run name if not in config.

    Returns:
        Path: Path object pointing to <root>/<technique>/<dataset>/<model_name>
    """
    cfg = config or {}

    # 1. Determine model / experiment name
    exp_name = (
        (cfg.get("experiment") or {}).get("name")
        or (cfg.get("model") or {}).get("name")
    )
    if not exp_name and checkpoint_path:
        chk_p = Path(checkpoint_path)
        exp_name = chk_p.parent.name if chk_p.name in ("best.pt", "last.pt") else chk_p.stem
    if not exp_name:
        exp_name = "default_model"

    # 2. Determine technique (prefer canonical default_technique)
    technique = default_technique or (cfg.get("model") or {}).get("approach") or "evaluation"

    # 3. Determine base root directory
    raw_save = save_dir_override or (cfg.get("test") or {}).get("save_dir") or "eval_results"
    p = Path(raw_save)
    parts = list(p.parts)

    # Strip known suffixes from p so we never produce nested/redundant paths
    idx = len(parts)
    if idx > 0 and parts[idx - 1].lower() == exp_name.lower():
        idx -= 1
    if idx > 0 and parts[idx - 1].lower() in ("glas", "monuseg", "monusac", "tnbc", dataset.lower()):
        idx -= 1
    if idx > 0 and parts[idx - 1].lower() in (
        technique.lower(), "flow", "binary", "4class_j", "3class_j", "phenotype", "multitask"
    ):
        idx -= 1

    root = Path(*parts[:idx]) if idx > 0 else Path("eval_results")

    # Construct clean: root / technique / dataset / model_name
    return root / technique / dataset / exp_name


def discover_test_dataset(
    dataset_name: str,
    data_dir: Optional[Union[str, Path]] = None,
) -> List[Dict[str, Any]]:
    """
    Discovers all test samples (image path, mask path, and sample metadata) for a dataset.

    Args:
        dataset_name: One of 'glas', 'monuseg', 'monusac' (or aliases).
        data_dir: Optional override path for dataset root.

    Returns:
        List of dicts: [
            {
                "id": str,
                "image_path": Path,
                "mask_path": Path,
                "dataset": str,
            }, ...
        ]
    """
    ds = normalize_dataset_name(dataset_name)
    resolved_dir = resolve_test_dir(ds, data_dir)
    if resolved_dir is None:
        raise FileNotFoundError(
            f"Could not resolve test directory for dataset '{dataset_name}'. "
            f"Checked provided '{data_dir}' and standard paths: {CANONICAL_TEST_PATHS.get(ds, [])}"
        )

    samples: List[Dict[str, Any]] = []

    if ds == "glas":
        # Look for testA_*.bmp and testB_*.bmp (excluding *_anno*)
        image_files = sorted([
            f for f in resolved_dir.glob("test*.bmp")
            if "_anno" not in f.stem
        ])
        if not image_files:
            # Fallback to any bmp or png image without anno
            image_files = sorted([
                f for f in resolved_dir.glob("*.bmp")
                if "_anno" not in f.stem and not f.stem.startswith("train_")
            ]) or sorted([
                f for f in resolved_dir.glob("*.png")
                if "_anno" not in f.stem and not f.stem.startswith("train_")
            ])

        for img_path in image_files:
            # Mask naming: {stem}_anno.bmp or {stem}_anno.png
            mask_path = img_path.parent / f"{img_path.stem}_anno{img_path.suffix}"
            if not mask_path.exists():
                mask_cand = img_path.parent / f"{img_path.stem}_anno.bmp"
                if mask_cand.exists():
                    mask_path = mask_cand
                else:
                    mask_cand = img_path.parent / f"{img_path.stem}_anno.png"
                    if mask_cand.exists():
                        mask_path = mask_cand

            samples.append({
                "id": img_path.stem,
                "image_path": img_path,
                "mask_path": mask_path if mask_path.exists() else None,
                "dataset": "glas",
            })

    elif ds == "monuseg":
        # Look for *.tif images (excluding masks)
        image_files = sorted([
            f for f in resolved_dir.glob("*.tif")
            if not f.stem.endswith("_anno") and not f.name.startswith(".")
        ])
        if not image_files:
            image_files = sorted([
                f for f in resolved_dir.glob("*.png")
                if not f.stem.endswith("_anno") and "mask" not in f.stem.lower()
            ])

        for img_path in image_files:
            # Mask can be .xml, or masks/{stem}.png, or instance_masks/{stem}.npy
            mask_path = img_path.with_suffix(".xml")
            if not mask_path.exists():
                alt_png = resolved_dir / "masks" / f"{img_path.stem}.png"
                if alt_png.exists():
                    mask_path = alt_png
                else:
                    alt_npy = resolved_dir / "instance_masks" / f"{img_path.stem}.npy"
                    if alt_npy.exists():
                        mask_path = alt_npy

            samples.append({
                "id": img_path.stem,
                "image_path": img_path,
                "mask_path": mask_path if mask_path.exists() else None,
                "dataset": "monuseg",
            })

    elif ds == "monusac":
        # Prefer .svs over .tif for MoNuSAC:
        # 1) All 101 test samples have .svs + .xml (16 have no .tif at all).
        # 2) MoNuSAC test .tif files are BGR-swapped whereas .svs files are true RGB.
        def _collect_monusac_images(patterns_svs, patterns_tif):
            by_key = {}
            for p in sorted(patterns_tif):
                if p.stem.endswith("_anno") or p.name.startswith("."):
                    continue
                by_key[(p.parent, p.stem)] = p
            for p in sorted(patterns_svs):
                if p.stem.endswith("_anno") or p.name.startswith("."):
                    continue
                by_key[(p.parent, p.stem)] = p
            return [by_key[k] for k in sorted(by_key.keys())]

        image_files = _collect_monusac_images(
            resolved_dir.glob("*/*.svs"),
            resolved_dir.glob("*/*.tif"),
        )
        if not image_files:
            image_files = _collect_monusac_images(
                resolved_dir.glob("*.svs"),
                resolved_dir.glob("*.tif"),
            )

        for img_path in image_files:
            mask_path = img_path.with_suffix(".xml")
            sample_id = f"{img_path.parent.name}_{img_path.stem}" if img_path.parent != resolved_dir else img_path.stem
            samples.append({
                "id": sample_id,
                "image_path": img_path,
                "mask_path": mask_path if mask_path.exists() else None,
                "dataset": "monusac",
            })

    elif ds == "tnbc":
        # Look for TNBC patches/images recursively (*.png, *.tif, *.tiff, *.bmp, *.jpg)
        image_candidates = sorted(
            list(resolved_dir.rglob("*.png"))
            + list(resolved_dir.rglob("*.tif"))
            + list(resolved_dir.rglob("*.tiff"))
            + list(resolved_dir.rglob("*.bmp"))
            + list(resolved_dir.rglob("*.jpg"))
        )
        # Exclude ground truth / annotation files and GT folders from candidate images
        image_files = [
            f for f in image_candidates
            if not any(k in f.stem.lower() for k in ("_mask", "_anno", "_label", "_gt", "_seg", "ground_truth", "labels", "masks"))
            and not f.name.startswith(".")
            and "mask" not in f.parent.name.lower()
            and "label" not in f.parent.name.lower()
            and not f.parent.name.lower().startswith("gt")
            and f.parent.name.lower() != "gt"
        ]
        if not image_files:
            image_files = [
                f for f in image_candidates
                if not any(k in f.stem.lower() for k in ("_mask", "_anno", "mask"))
                and not f.name.startswith(".")
                and not f.parent.name.lower().startswith("gt")
            ]

        for img_path in image_files:
            mask_path = None
            parent_name = img_path.parent.name

            # Check Slide_XX -> GT_XX structure (standard for TNBC_NucleiSegmentation)
            if parent_name.lower().startswith("slide") and img_path.parent != resolved_dir:
                gt_folder_name = parent_name.replace("Slide", "GT").replace("slide", "gt")
                cand_gt = img_path.parent.parent / gt_folder_name / img_path.name
                if cand_gt.exists():
                    mask_path = cand_gt
                else:
                    for sfx in (".png", ".tif", ".tiff", ".bmp", ".mat"):
                        cand_gt_sfx = img_path.parent.parent / gt_folder_name / f"{img_path.stem}{sfx}"
                        if cand_gt_sfx.exists():
                            mask_path = cand_gt_sfx
                            break

            # Check adjacent candidate mask files
            if mask_path is None:
                for sfx in (img_path.suffix, ".png", ".tif", ".tiff", ".bmp", ".mat", ".npy"):
                    cand1 = img_path.parent / f"{img_path.stem}_mask{sfx}"
                    cand2 = img_path.parent / f"{img_path.stem}_anno{sfx}"
                    cand3 = img_path.parent / f"{img_path.stem}_label{sfx}"
                    for c in (cand1, cand2, cand3):
                        if c.exists() and c != img_path:
                            mask_path = c
                            break
                    if mask_path:
                        break

            # Check parallel masks/ or labels/ subfolders
            if mask_path is None:
                for subfolder in ("masks", "labels", "ground_truth", "annotations", "gt"):
                    for sfx in (img_path.suffix, ".png", ".tif", ".mat", ".npy"):
                        c = resolved_dir / subfolder / f"{img_path.stem}{sfx}"
                        if c.exists():
                            mask_path = c
                            break
                        if img_path.parent != resolved_dir:
                            c2 = img_path.parent.parent / subfolder / f"{img_path.stem}{sfx}"
                            if c2.exists():
                                mask_path = c2
                                break
                    if mask_path:
                        break

            # Check .mat file with same stem
            if mask_path is None:
                mat_cand = img_path.with_suffix(".mat")
                if mat_cand.exists():
                    mask_path = mat_cand

            sample_id = f"{img_path.parent.name}_{img_path.stem}" if img_path.parent != resolved_dir and img_path.parent.name.lower() not in ("images", "patches") else img_path.stem
            samples.append({
                "id": sample_id,
                "image_path": img_path,
                "mask_path": mask_path,
                "dataset": "tnbc",
            })

    return samples


def load_test_sample(sample_info: Dict[str, Any]) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """
    Loads full-size test image and ground truth annotations from a sample dict.

    Returns:
        image_rgb: [H, W, 3] uint8 numpy array.
        mask_raw: Raw ground truth mask array (2D or 3D) or None if no mask.
        meta: Dictionary containing standardized ground truth representations:
            - 'gt_binary': [H, W] uint8 (0 or 1)
            - 'gt_instance': [H, W] int32 with unique positive IDs (1..N) per instance
            - 'dataset': 'glas', 'monuseg', or 'monusac'
            - 'gt_class_masks': [4, H, W] uint8 (for MoNuSAC)
            - 'gt_class_instances': [4, H, W] int32 (for MoNuSAC)
    """
    img_path = Path(sample_info["image_path"])
    mask_path = Path(sample_info["mask_path"]) if sample_info.get("mask_path") else None
    dataset = normalize_dataset_name(sample_info.get("dataset", "glas"))

    image_rgb = read_image(img_path)
    h, w = image_rgb.shape[:2]

    meta: Dict[str, Any] = {
        "id": sample_info.get("id", img_path.stem),
        "dataset": dataset,
        "image_path": img_path,
        "mask_path": mask_path,
        "height": h,
        "width": w,
    }

    if mask_path is None or not mask_path.exists():
        meta["gt_binary"] = np.zeros((h, w), dtype=np.uint8)
        meta["gt_instance"] = np.zeros((h, w), dtype=np.int32)
        return image_rgb, None, meta

    # Handle .npy instance masks (for MoNuSeg instance_masks)
    if mask_path.suffix.lower() == ".npy":
        raw_mask = np.load(mask_path).astype(np.int32)
    elif mask_path.suffix.lower() == ".mat":
        import scipy.io as sio
        mat = sio.loadmat(mask_path)
        raw_mask = None
        for k in ("inst_map", "instance_map", "mask", "labels", "label", "truth"):
            if k in mat:
                raw_mask = mat[k]
                break
        if raw_mask is None:
            for v in mat.values():
                if isinstance(v, np.ndarray) and v.ndim == 2:
                    raw_mask = v
                    break
        if raw_mask is None:
            raw_mask = np.zeros((h, w), dtype=np.int32)
        raw_mask = raw_mask.astype(np.int32)
    else:
        raw_mask = read_mask(mask_path, shape=(h, w))

    if dataset in ("glas", "monuseg", "tnbc"):
        # raw_mask is [H, W] instance mask or binary mask
        if raw_mask.ndim == 3:
            raw_mask = raw_mask[..., 0]
        inst_mask = raw_mask.astype(np.int32)
        # If the ground truth is purely binary (values {0, 1} or {0, 255}),
        # convert connected components into distinct instance labels (1..N)
        unique_vals = np.unique(inst_mask)
        if len(unique_vals) <= 2 and np.max(inst_mask) > 0:
            from scipy.ndimage import label
            inst_mask, _ = label(inst_mask > 0)
        bin_mask = (inst_mask > 0).astype(np.uint8)
        meta["gt_binary"] = bin_mask
        meta["gt_instance"] = inst_mask.astype(np.int32)

    elif dataset == "monusac":
        meta["ambiguous_mask"] = read_ambiguous_mask(mask_path, shape=(h, w))

        # raw_mask is [4, H, W] instance mask (Epithelial, Lymphocyte, Neutrophil, Macrophage)
        if raw_mask.ndim == 2:
            # Fallback if 2D
            inst_mask = raw_mask.astype(np.int32)
            bin_mask = (inst_mask > 0).astype(np.uint8)
            meta["gt_binary"] = bin_mask
            meta["gt_instance"] = inst_mask
            meta["gt_class_masks"] = np.stack([bin_mask] + [np.zeros_like(bin_mask)] * 3, axis=0)
            meta["gt_class_instances"] = np.stack([inst_mask] + [np.zeros_like(inst_mask)] * 3, axis=0)
        else:
            meta["gt_class_instances"] = raw_mask.astype(np.int32)
            meta["gt_class_masks"] = (raw_mask > 0).astype(np.uint8)
            meta["gt_binary"] = (raw_mask.sum(axis=0) > 0).astype(np.uint8)

            # Build single [H, W] instance mask with unique instance IDs across classes
            combined_inst = np.zeros((h, w), dtype=np.int32)
            next_id = 1
            for c in range(raw_mask.shape[0]):
                c_mask = raw_mask[c]
                uids = np.unique(c_mask)
                for uid in uids:
                    if uid > 0:
                        combined_inst[c_mask == uid] = next_id
                        next_id += 1
            meta["gt_instance"] = combined_inst

    return image_rgb, raw_mask, meta

