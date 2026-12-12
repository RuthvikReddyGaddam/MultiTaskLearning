# utils/test_utils.py
"""
Common testing utilities for no-dataloader full-image patch inference,
coordinate generation, sliding-window stitching, and metric evaluation
(Dice, IoU, AJI, PQ) across MoNuSeg, GlaS, and MoNuSAC.
"""

import os
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

from metrics.aji import compute_aji, remap_label
from metrics.pq import (
    Panoptic_quality,
    panoptic_quality_components,
    compute_pq_from_components,
    exclude_ambiguous_instances,
)
from metrics.tnbc_metrics import compute_tnbc_metrics, print_tnbc_metric_explanations
from scripts.build_models import build_model, MODEL_BUILDERS
from utils.checkpoint import load_checkpoint
from utils.config import load_config
from utils.device import get_device
from utils.flow_postprocessing import (
    flow_marching_instances,
    flow_directional_cut_instances,
    flow_cut_instances,
)
from utils.test_dataset_utils import (
    discover_test_dataset,
    load_test_sample,
    normalize_dataset_name,
    resolve_test_dir,
    resolve_eval_save_dir,
    CANONICAL_TEST_PATHS,
)

Image.MAX_IMAGE_PIXELS = None

MODEL_REGISTRY = dict(MODEL_BUILDERS)
MONUSAC_CELL_NAMES = ["Epithelial", "Lymphocyte", "Neutrophil", "Macrophage"]


def get_patch_starts(
    length: int,
    patch_size: int,
    stride: Optional[int] = None,
    overlap: Optional[float] = None,
) -> List[int]:
    """
    Generate starting indices along a 1D dimension.
    Options:
      1. Explicit stride (>0): Steps by stride, ensuring last patch ends at length.
      2. Explicit overlap (>0.0 and <1.0): Computes step = patch_size * (1 - overlap).
      3. No stride and no overlap (default): Generates evenly spaced patch starting
         coordinates spanning the dimension with minimal uniform overlap.
    """
    if length <= patch_size:
        return [0]

    max_start = length - patch_size

    # 1. Explicit stride
    if stride is not None and stride > 0:
        starts = list(range(0, max_start + 1, int(stride)))
        if starts[-1] != max_start:
            starts.append(max_start)
        return sorted(list(dict.fromkeys(starts)))

    # 2. Explicit overlap fraction (e.g. 0.5)
    if overlap is not None and overlap > 0.0:
        if not (0.0 < overlap < 1.0):
            overlap = 0.5
        step = max(1, int(round(patch_size * (1.0 - overlap))))
        starts = list(range(0, max_start + 1, step))
        if starts[-1] != max_start:
            starts.append(max_start)
        return sorted(list(dict.fromkeys(starts)))

    # 3. No stride or overlap: minimal uniform overlap evenly spaced patches
    n = int(np.ceil(length / patch_size))
    if n <= 1:
        return [0]
    step = (length - patch_size) / (n - 1)
    starts = [int(round(i * step)) for i in range(n)]
    return sorted(list(dict.fromkeys(starts)))


def pad_image(
    image: np.ndarray,
    patch_size: int,
    pad_val: int = 255,
    pad_mode: str = "reflect",
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
    """
    Pad image to at least patch_size in both dimensions.
    Uses reflect padding by default to match training patch creation (create_datasets/utils.py).
    Returns (padded_image, original_shape, padded_shape).
    """
    h, w = image.shape[:2]
    orig_shape = (h, w)
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)

    if pad_h == 0 and pad_w == 0:
        return image, orig_shape, (h, w)

    mode = str(pad_mode).lower().strip()
    if mode == "reflect" and h > 1 and w > 1:
        pad_width = ((0, pad_h), (0, pad_w), (0, 0)) if image.ndim == 3 else ((0, pad_h), (0, pad_w))
        padded = np.pad(image, pad_width, mode="reflect")
    elif mode == "edge" or (mode == "reflect" and (h <= 1 or w <= 1)):
        pad_width = ((0, pad_h), (0, pad_w), (0, 0)) if image.ndim == 3 else ((0, pad_h), (0, pad_w))
        padded = np.pad(image, pad_width, mode="edge")
    else:
        if image.ndim == 3:
            padded = np.full((h + pad_h, w + pad_w, image.shape[2]), pad_val, dtype=image.dtype)
            padded[:h, :w, :] = image
        else:
            padded = np.full((h + pad_h, w + pad_w), pad_val, dtype=image.dtype)
            padded[:h, :w] = image

    return padded, orig_shape, (h + pad_h, w + pad_w)


def patchify_image(
    image: np.ndarray,
    patch_size: int = 256,
    stride: Optional[int] = None,
    overlap: Optional[float] = None,
    pad_mode: str = "reflect",
) -> Tuple[torch.Tensor, List[Tuple[int, int, int, int]], Tuple[int, int], Tuple[int, int]]:
    """
    Split a full-size image into patches without a dataloader.
    """
    # Ensure RGB [H, W, 3]
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)

    # Reflect-pad to match training patch creation without artificial white border edges
    padded_np, orig_shape, padded_shape = pad_image(image, patch_size=patch_size, pad_val=255, pad_mode=pad_mode)
    pad_h, pad_w = padded_shape

    y_starts = get_patch_starts(pad_h, patch_size, stride=stride, overlap=overlap)
    x_starts = get_patch_starts(pad_w, patch_size, stride=stride, overlap=overlap)

    patch_list = []
    coordinates = []

    for y in y_starts:
        for x in x_starts:
            y1, y2 = y, y + patch_size
            x1, x2 = x, x + patch_size
            p = np.array(padded_np[y1:y2, x1:x2], copy=True)

            # Convert to [3, patch_size, patch_size] float in [0, 1]
            if p.dtype == np.uint8:
                p_t = torch.from_numpy(p).permute(2, 0, 1).float() / 255.0
            else:
                p_t = torch.from_numpy(p).permute(2, 0, 1).float()
                if p_t.max() > 1.0:
                    p_t = p_t / 255.0

            patch_list.append(p_t)
            coordinates.append((y1, y2, x1, x2))

    patches_tensor = torch.stack(patch_list, dim=0)
    return patches_tensor, coordinates, orig_shape, padded_shape


def stitch_probability_map(
    patch_probs: List[np.ndarray],
    coordinates: List[Tuple[int, int, int, int]],
    orig_shape: Tuple[int, int],
    padded_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Reconstruct full-size 2D probability map [orig_h, orig_w] from patch probabilities
    using uniform averaging over overlapping regions.
    """
    padded_h, padded_w = padded_shape
    orig_h, orig_w = orig_shape

    canvas = np.zeros((padded_h, padded_w), dtype=np.float32)
    count = np.zeros((padded_h, padded_w), dtype=np.float32)

    for patch, (y1, y2, x1, x2) in zip(patch_probs, coordinates):
        p = np.asarray(patch).squeeze().astype(np.float32)
        canvas[y1:y2, x1:x2] += p
        count[y1:y2, x1:x2] += 1.0

    count = np.maximum(count, 1e-8)
    full_prob = canvas / count
    full_prob = np.nan_to_num(full_prob, nan=0.0, posinf=1.0, neginf=0.0)
    return full_prob[:orig_h, :orig_w]


def stitch_flow_map(
    patch_flows: List[np.ndarray],
    coordinates: List[Tuple[int, int, int, int]],
    orig_shape: Tuple[int, int],
    padded_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Reconstruct full-size 2D flow field [2, orig_h, orig_w] from patch flows.
    For overlapping regions between patches, retains the flow vector with the maximum
    vector magnitude (L2 norm) rather than averaging, preventing boundary smearing
    and light flow artifacts.
    """
    padded_h, padded_w = padded_shape
    orig_h, orig_w = orig_shape

    full_flow = np.zeros((2, padded_h, padded_w), dtype=np.float32)
    max_mag = np.full((padded_h, padded_w), -1.0, dtype=np.float32)

    for patch, (y1, y2, x1, x2) in zip(patch_flows, coordinates):
        p = np.asarray(patch, dtype=np.float32)
        if p.ndim == 2:
            p = np.expand_dims(p, 0)
        if p.shape[0] != 2:
            continue

        p_mag = np.hypot(p[0], p[1])
        update_mask = p_mag > max_mag[y1:y2, x1:x2]

        cur_fx = full_flow[0, y1:y2, x1:x2]
        cur_fy = full_flow[1, y1:y2, x1:x2]
        cur_fx[update_mask] = p[0][update_mask]
        cur_fy[update_mask] = p[1][update_mask]

        max_mag[y1:y2, x1:x2] = np.maximum(max_mag[y1:y2, x1:x2], p_mag)

    full_flow = np.nan_to_num(full_flow, nan=0.0)
    return full_flow[:, :orig_h, :orig_w]


def stitch_multiclass_probability_map(
    patch_probs: List[np.ndarray],
    coordinates: List[Tuple[int, int, int, int]],
    orig_shape: Tuple[int, int],
    padded_shape: Tuple[int, int],
) -> np.ndarray:
    """
    Reconstruct full-size multi-class probability map [num_classes, orig_h, orig_w]
    from patch probabilities using uniform count averaging.
    """
    padded_h, padded_w = padded_shape
    orig_h, orig_w = orig_shape
    num_classes = patch_probs[0].shape[0] if len(patch_probs) > 0 else 5

    canvas = np.zeros((num_classes, padded_h, padded_w), dtype=np.float32)
    count = np.zeros((padded_h, padded_w), dtype=np.float32)

    for patch, (y1, y2, x1, x2) in zip(patch_probs, coordinates):
        p = np.asarray(patch).astype(np.float32)
        canvas[:, y1:y2, x1:x2] += p
        count[y1:y2, x1:x2] += 1.0

    count = np.maximum(count, 1e-8)
    full_cls_prob = canvas / count[None, :, :]
    full_cls_prob = np.nan_to_num(full_cls_prob, nan=0.0, posinf=1.0, neginf=0.0)
    return full_cls_prob[:, :orig_h, :orig_w]


def binary_to_instances(binary_mask: np.ndarray, min_size: int = 10) -> np.ndarray:
    """
    Convert a 2D binary mask into an integer instance mask (0=bg, 1..N=instances)
    using 8-connected components, filtering instances smaller than min_size.
    """
    bin_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
    instance_map = np.zeros_like(labels, dtype=np.int32)
    new_id = 1
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_size:
            instance_map[labels == label_id] = new_id
            new_id += 1
    return instance_map


def remove_small_specs(binary_mask: np.ndarray, min_size: int = 30) -> np.ndarray:
    """
    Removes very small specs / noise artifacts from a 2D binary mask.
    Only connected components with area >= min_size are retained.
    """
    bin_u8 = (np.asarray(binary_mask) > 0).astype(np.uint8)
    if not bin_u8.any() or min_size <= 1:
        return bin_u8
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_u8, connectivity=8)
    clean_bin = np.zeros_like(bin_u8, dtype=np.uint8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_size:
            clean_bin[labels == i] = 1
    return clean_bin


def filter_small_instances(instance_mask: np.ndarray, min_size: int = 30) -> np.ndarray:
    """
    Filters out instances from an integer instance mask that are smaller than min_size.
    Renumbers surviving instances sequentially 1..K.
    """
    inst = np.asarray(instance_mask, dtype=np.int32).copy()
    if inst.max() == 0 or min_size <= 1:
        return inst
    uids, counts = np.unique(inst, return_counts=True)
    clean_inst = np.zeros_like(inst, dtype=np.int32)
    next_id = 1
    for uid, count in zip(uids, counts):
        if uid == 0:
            continue
        if count >= min_size:
            clean_inst[inst == uid] = next_id
            next_id += 1
    return clean_inst


def resolve_min_instance_size(dataset_name: str, config: Optional[Dict[str, Any]] = None, default: Optional[int] = None) -> int:
    """
    Resolves the minimum instance / foreground size threshold.
    For MoNuSeg (and cell nuclei tasks like TNBC):
      Nuclei are typically >= 50 pixels (median 331 px, min 53 px in test set).
      Specks < 30 pixels are artifacts/noise and are filtered out of both instance
      and binary predictions.
    Can be explicitly overridden via config['test']['min_size'] or config['test']['min_instance_size'].
    """
    if config:
        test_cfg = config.get("test", {})
        if "min_size" in test_cfg:
            return int(test_cfg["min_size"])
        if "min_instance_size" in test_cfg:
            return int(test_cfg["min_instance_size"])
    if default is not None:
        return default
    ds = normalize_dataset_name(dataset_name) if dataset_name else ""
    if ds in ("monuseg", "cell", "nuclei", "tnbc"):
        return 30
    if ds in ("monusac", "phenotype"):
        return 20
    if ds in ("glas", "gland"):
        return 50
    return 10


def compute_binary_metrics(
    pred_binary: np.ndarray,
    gt_binary: np.ndarray,
    pred_instance: Optional[np.ndarray] = None,
    gt_instance: Optional[np.ndarray] = None,
    min_instance_size: int = 10,
    smooth: float = 1e-6,
) -> Dict[str, float]:
    """
    Compute binary Dice, IoU, AJI, and PQ on full-size images.
    """
    p_bin = (np.asarray(pred_binary) > 0).astype(np.float32)
    g_bin = (np.asarray(gt_binary) > 0).astype(np.float32)

    intersection = float(np.sum(p_bin * g_bin))
    pred_area = float(np.sum(p_bin))
    gt_area = float(np.sum(g_bin))
    union = pred_area + gt_area - intersection

    if (pred_area + gt_area) == 0:
        dice = 1.0
        iou = 1.0
    else:
        dice = (2.0 * intersection + smooth) / (pred_area + gt_area + smooth)
        iou = (intersection + smooth) / (union + smooth) if union > 0 else 1.0

    # Ensure instance masks for AJI and PQ
    if pred_instance is None:
        p_inst = binary_to_instances(pred_binary, min_size=min_instance_size)
    else:
        p_inst = np.asarray(pred_instance, dtype=np.int32)

    if gt_instance is None:
        g_inst = binary_to_instances(gt_binary, min_size=min_instance_size)
    else:
        g_inst = np.asarray(gt_instance, dtype=np.int32)

    aji = float(compute_aji(g_inst, p_inst))
    pq = float(Panoptic_quality(g_inst, p_inst, match_iou_threshold=0.5))

    return {
        "Dice": float(dice),
        "IoU": float(iou),
        "AJI": float(aji),
        "Binary_PQ": float(pq),
        "Class_PQ": float(pq),
        "PQ": float(pq),
    }


def compute_monusac_cell_metrics(
    pred_class_masks: np.ndarray,
    gt_class_masks: np.ndarray,
    gt_class_instances: Optional[np.ndarray] = None,
    min_instance_size: int = 10,
) -> Dict[str, float]:
    """
    Compute per-class Dice, IoU, AJI, and PQ for MoNuSAC 4 cell classes:
    Epithelial, Lymphocyte, Neutrophil, Macrophage.
    """
    metrics = {}
    dices, ious, ajis, pqs = [], [], [], []

    for c_idx, c_name in enumerate(MONUSAC_CELL_NAMES):
        tag = c_name.lower()
        p_c = pred_class_masks[c_idx] > 0
        g_c = (gt_class_masks[c_idx] > 0) if c_idx < gt_class_masks.shape[0] else np.zeros_like(p_c)

        if gt_class_instances is not None and c_idx < gt_class_instances.shape[0]:
            g_inst_c = gt_class_instances[c_idx]
        else:
            g_inst_c = binary_to_instances(g_c, min_size=min_instance_size)

        p_inst_c = binary_to_instances(p_c, min_size=min_instance_size)

        c_scores = compute_binary_metrics(
            pred_binary=p_c,
            gt_binary=g_c,
            pred_instance=p_inst_c,
            gt_instance=g_inst_c,
            min_instance_size=min_instance_size,
        )

        metrics[f"dice_{tag}"] = c_scores["Dice"]
        metrics[f"iou_{tag}"] = c_scores["IoU"]
        metrics[f"aji_{tag}"] = c_scores["AJI"]
        metrics[f"pq_{tag}"] = c_scores["PQ"]

        dices.append(c_scores["Dice"])
        ious.append(c_scores["IoU"])
        ajis.append(c_scores["AJI"])
        pqs.append(c_scores["PQ"])

    metrics["mean_class_dice"] = float(np.mean(dices))
    metrics["mean_class_iou"] = float(np.mean(ious))
    metrics["mean_class_aji"] = float(np.mean(ajis))
    metrics["mean_class_pq"] = float(np.mean(pqs))

    return metrics


def _get_first(d: dict, keys: list):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def extract_model_outputs(
    outputs: Any,
    task: Optional[str] = None,
    return_flow: bool = False,
) -> Union[Tuple[torch.Tensor, Optional[torch.Tensor]], Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]]:
    """
    Extract segmentation logits, optional classification logits, and optional flow from model output.
    Supports both traditional tuple/dict returns and multi-task dictionary outputs.
    """
    seg = None
    cls_ = None
    flow = None

    if isinstance(outputs, torch.Tensor):
        seg = outputs
    elif isinstance(outputs, (tuple, list)):
        seg = outputs[0]
        if len(outputs) == 2:
            out1 = outputs[1]
            if out1 is not None and getattr(out1, "ndim", 0) == 4 and out1.shape[1] == 2:
                flow = out1
            else:
                cls_ = out1
        elif len(outputs) >= 3:
            out1, out2 = outputs[1], outputs[2]
            if (
                out1 is not None
                and getattr(out1, "ndim", 0) == 4
                and out1.shape[1] == 2
                and (out2 is None or getattr(out2, "ndim", 0) != 4 or out2.shape[1] != 2)
            ):
                flow = out1
                cls_ = out2
            else:
                cls_ = out1
                flow = out2
    elif isinstance(outputs, dict):
        # 1. Resolve task-specific keys if task is explicitly specified
        if task in ("glas", "gland"):
            seg = _get_first(outputs, ["gland_seg", "glas_seg", "gland_binary", "glas_binary"])
            flow = _get_first(outputs, ["gland_flow", "glas_flow"])
            cls_ = None
        elif task in ("monuseg", "cell", "nuclei"):
            seg = _get_first(outputs, ["cell_seg", "monuseg_seg", "cell_binary", "monuseg_binary"])
            flow = _get_first(outputs, ["cell_flow", "monuseg_flow"])
            cls_ = None
        elif task == "monusac":
            seg = _get_first(outputs, ["cell_seg", "monusac_seg", "cell_binary", "monusac_binary"])
            flow = _get_first(outputs, ["cell_flow", "monusac_flow"])
            cls_ = _get_first(outputs, ["cell_class", "monusac_class"])

        # 2. General fallback resolution
        if seg is None:
            seg = _get_first(outputs, [
                "cell_seg", "gland_seg", "segmentation", "cell_binary",
                "gland_binary", "monusac_binary", "monuseg_binary", "glas_binary", "logits"
            ])
        if cls_ is None:
            cls_ = _get_first(outputs, ["classification", "cell_class", "monusac_class"])
        if flow is None:
            flow = _get_first(outputs, [
                "flow", "cell_flow", "gland_flow", "monusac_flow", "monuseg_flow", "glas_flow"
            ])

    if return_flow:
        return seg, cls_, flow
    return seg, cls_


from utils.j4_utils import (
    j4_reconstruct_instances,
    class4_to_instances,
    separate_instances_4class_j,
    postprocess_4class_outputs,
    colorize_4class_map,
    visualize_4channel_probabilities,
    create_j4_summary_panel,
    save_j4_visualizations,
    DEFAULT_4CLASS_PALETTE,
)

# Backward compatibility alias
class3_to_instances = class4_to_instances


def flow_to_instances(
    binary_mask: np.ndarray,
    flow_vector: Optional[np.ndarray] = None,
    min_size: int = 10,
    method: str = "flow_cut",
    prob_thresh: float = 0.5,
    **kwargs,
) -> np.ndarray:
    """
    Converts 4-class/3-class segmentation map, binary mask, probability map, or flow field into separated instance labels.
    If 4-class or 3-class segmentation is provided (or flow_vector is None and values include 2 or 3),
    uses class4_to_instances to extract instances cleanly separated by the bottom-hat gap class.
    For floating-point probability maps, thresholds at prob_thresh (default 0.5).
    """
    mask_np = np.asarray(binary_mask)
    if (mask_np.ndim == 3 and mask_np.shape[0] in (3, 4)) or (flow_vector is None and np.max(mask_np) in (2, 3)):
        return class4_to_instances(mask_np, min_size=min_size, **kwargs)

    if np.issubdtype(mask_np.dtype, np.floating) or (mask_np.max() <= 1.0 and np.any((mask_np > 0.0) & (mask_np < 1.0))):
        bin_u8 = (mask_np > prob_thresh).astype(np.uint8)
    else:
        bin_u8 = (mask_np > 0).astype(np.uint8)

    if min_size > 1:
        bin_u8 = remove_small_specs(bin_u8, min_size=min_size)

    if not bin_u8.any():
        return np.zeros_like(bin_u8, dtype=np.int32)

    if flow_vector is None:
        return binary_to_instances(bin_u8, min_size=min_size)

    from utils.flow_postprocessing import (
        flow_marching_instances,
        flow_directional_cut_instances,
        flow_cut_instances,
    )

    if method in ("directional_cut", "flow_cut"):
        inst = flow_directional_cut_instances(
            bin_u8,
            flow_vector=flow_vector,
            min_size=min_size,
            cos_thresh=kwargs.get("cos_thresh", 0.0),
            oppose_margin=kwargs.get("oppose_margin", 0.20),
            refine_step=kwargs.get("refine_step", 1.5),
            prob_thresh=prob_thresh,
        )
    else:  # default 'flow_marching'
        inst = flow_marching_instances(
            bin_u8,
            flow_vector=flow_vector,
            min_size=min_size,
            n_iter=kwargs.get("n_iter", 100),
            step=kwargs.get("step", 1.0),
            peak_min_dist=kwargs.get("peak_min_dist", 7),
            prob_thresh=prob_thresh,
            oppose_margin=kwargs.get("oppose_margin", 0.20),
        )
    inst[bin_u8 == 0] = 0
    if min_size > 1:
        inst = filter_small_instances(inst, min_size=min_size)
    return inst


def load_model_for_evaluation(
    config: Dict[str, Any],
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> torch.nn.Module:
    """
    Instantiate model from config and load trained checkpoint weights, or load
    a self-contained standalone TorchScript model directly without requiring the model class code.
    """
    if device is None:
        device = get_device()

    # Resolve checkpoint
    chk = checkpoint_path
    if not chk:
        exp_name = config.get("experiment", {}).get("name", "")
        chk_dir = config.get("checkpoint", {}).get("path", "checkpoints")
        cand_best_standalone = os.path.join(chk_dir, exp_name, "best_standalone.pt")
        cand_best = os.path.join(chk_dir, exp_name, "best.pt")
        cand_latest_standalone = os.path.join(chk_dir, exp_name, "latest_standalone.pt")
        cand_latest = os.path.join(chk_dir, exp_name, "latest.pt")
        if os.path.exists(cand_best_standalone):
            chk = cand_best_standalone
        elif os.path.exists(cand_best):
            chk = cand_best
        elif os.path.exists(cand_latest_standalone):
            chk = cand_latest_standalone
        elif os.path.exists(cand_latest):
            chk = cand_latest

    # Check if checkpoint is a self-contained TorchScript model
    if chk and os.path.exists(chk):
        try:
            # Test if it can be loaded directly as a standalone TorchScript model
            model = torch.jit.load(chk, map_location=device)
            print(f"Loaded self-contained standalone model from: {chk} (no model class code needed)")
            model.to(device)
            model.eval()
            return model
        except Exception:
            # Fall back to standard checkpoint state_dict loading
            pass

    model = build_model(config)
    model.to(device)

    if chk and os.path.exists(chk):
        print(f"Loading checkpoint weights from: {chk}")
        load_checkpoint(model=model, path=chk, device=device)
    else:
        print(f"[Warning] No checkpoint found at '{chk}'. Evaluating with initial weights.")

    model.eval()
    return model


def colorize_instance_mask(
    instance_mask: np.ndarray,
    seed: int = 42,
    show_labels: bool = False,
) -> np.ndarray:
    """
    Convert an integer instance mask (0=background, 1..N=instances)
    into a colorful RGB image where each instance has a distinct color.
    When `show_labels=True`, overlays each instance's integer ID at its interior center.
    """
    inst = np.asarray(instance_mask, dtype=np.int32)
    h, w = inst.shape[:2]
    max_id = int(inst.max()) if inst.size > 0 else 0
    if max_id <= 0:
        return np.zeros((h, w, 3), dtype=np.uint8)

    rng = np.random.RandomState(seed)
    colors = rng.randint(60, 255, size=(max_id + 1, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # Background is black

    rgb = colors[inst]
    if show_labels:
        return overlay_instance_labels(inst, image_rgb=rgb, seed=seed)
    return rgb


def _extract_instance_label_anchors(
    instance_mask: np.ndarray,
) -> List[Tuple[int, float, float, float, float, float]]:
    """
    Computes interior label anchor `(uid, cy, cx, max_radius, box_h, box_w)` for each
    predicted instance using the distance-transform pole of inaccessibility inside its
    bounding box, so concave instances receive labels inside foreground tissue.
    """
    from scipy.ndimage import find_objects

    inst = np.asarray(instance_mask, dtype=np.int32)
    if inst.size == 0 or int(inst.max()) <= 0:
        return []

    slices = find_objects(inst)
    anchors: List[Tuple[int, float, float, float, float, float]] = []
    for uid, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        sub = (inst[sl] == uid).astype(np.uint8)
        if not np.any(sub):
            continue
        padded = np.pad(sub, 1, mode="constant", constant_values=0)
        dt = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
        ly, lx = np.unravel_index(int(np.argmax(dt)), dt.shape)
        r_max = float(dt[ly, lx])
        cy = float(sl[0].start + ly) + 0.5
        cx = float(sl[1].start + lx) + 0.5
        box_h = float(sl[0].stop - sl[0].start)
        box_w = float(sl[1].stop - sl[1].start)
        anchors.append((uid, cy, cx, r_max, box_h, box_w))
    return anchors


def _draw_instance_label_anchors(
    canvas_rgb: np.ndarray,
    anchors: List[Tuple[int, float, float, float, float, float]],
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    font_scale: Optional[float] = None,
    text_color: Optional[Tuple[int, int, int]] = None,
    outline_color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Renders high-contrast instance ID text onto `canvas_rgb` at scaled anchor positions."""
    out = _ensure_rgb_uint8(canvas_rgb).copy()
    h, w = out.shape[:2]
    if not anchors or h == 0 or w == 0:
        return out

    font = cv2.FONT_HERSHEY_SIMPLEX
    fg_col = text_color if text_color is not None else (255, 255, 255)
    rad_scale = min(scale_x, scale_y)
    is_dense_thumb = (rad_scale < 0.85) and (len(anchors) > 80)

    for uid, cy, cx, r_max, box_h, box_w in anchors:
        txt = str(int(uid))
        bw = box_w * scale_x
        bh = box_h * scale_y
        if font_scale is not None:
            sc = float(font_scale)
        else:
            (tw1, th1), _ = cv2.getTextSize(txt, font, 1.0, 1)
            s_rad = r_max * rad_scale
            max_w = max(8.0, min(bw * 0.72, s_rad * 2.4))
            max_h = max(6.0, min(bh * 0.65, s_rad * 1.45))
            sc = min(max_w / max(1.0, float(tw1)), max_h / max(1.0, float(th1)))
            sc = max(0.24, min(0.90, sc))

        th = 2 if sc >= 0.52 else 1
        outline_th = (th + 2) if sc >= 0.40 else (th + 1)
        (tw, th_px), _ = cv2.getTextSize(txt, font, sc, th)
        if is_dense_thumb and (tw > max(12.0, bw * 1.3) or th_px > max(8.0, bh * 1.3)):
            continue
        tx = int(round(cx * scale_x - tw / 2.0))
        ty = int(round(cy * scale_y + th_px / 2.0))
        tx = max(1, min(max(1, w - tw - 1), tx))
        ty = max(th_px + 1, min(max(th_px + 1, h - 1), ty))

        cv2.putText(out, txt, (tx, ty), font, sc, outline_color, outline_th, cv2.LINE_AA)
        cv2.putText(out, txt, (tx, ty), font, sc, fg_col, th, cv2.LINE_AA)

    return out


def overlay_instance_labels(
    instance_mask: np.ndarray,
    image_rgb: Optional[np.ndarray] = None,
    seed: int = 42,
    font_scale: Optional[float] = None,
    text_color: Optional[Tuple[int, int, int]] = None,
    outline_color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """
    Overlays predicted instance ID numbers (1..N) onto an RGB image (or freshly
    colorized instance mask when `image_rgb` is None).
    """
    inst = np.asarray(instance_mask, dtype=np.int32)
    out = colorize_instance_mask(inst, seed=seed) if image_rgb is None else _ensure_rgb_uint8(image_rgb)
    anchors = _extract_instance_label_anchors(inst)
    return _draw_instance_label_anchors(
        out,
        anchors,
        scale_x=1.0,
        scale_y=1.0,
        font_scale=font_scale,
        text_color=text_color,
        outline_color=outline_color,
    )


def _render_labeled_instance_tile(
    instance_mask: np.ndarray,
    tile_width: int,
    orig_shape: Tuple[int, int],
    seed: int = 42,
) -> np.ndarray:
    """
    Renders a panel-sized instance tile matching `create_unified_evaluation_panel` dimensions
    with crisp nearest-neighbor instance colors and 1:1 display-resolution instance ID labels.
    """
    orig_h, orig_w = max(1, int(orig_shape[0])), max(1, int(orig_shape[1]))
    tile_w = max(320, int(tile_width))
    tile_h = max(210, min(480, int(round(orig_h * (tile_w / float(orig_w))))))
    inst_rgb = colorize_instance_mask(instance_mask, seed=seed)
    if inst_rgb.shape[1] != tile_w or inst_rgb.shape[0] != tile_h:
        inst_rgb = cv2.resize(inst_rgb, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
    anchors = _extract_instance_label_anchors(instance_mask)
    return _draw_instance_label_anchors(
        inst_rgb,
        anchors,
        scale_x=tile_w / float(orig_w),
        scale_y=tile_h / float(orig_h),
    )


def colorize_multiclass_mask(
    class_masks: np.ndarray,
    colors: Optional[List[Tuple[int, int, int]]] = None,
) -> np.ndarray:
    """
    Convert a 4-channel binary stack [4, H, W] or 1-channel argmax map [H, W]
    into a distinct RGB map for the 4 MoNuSAC cell classes:
      0: Epithelial  -> Red    [230, 40, 40]
      1: Lymphocyte  -> Blue   [30, 144, 255]
      2: Neutrophil  -> Green  [50, 205, 50]
      3: Macrophage  -> Yellow [255, 215, 0]
    """
    if colors is None:
        colors = [
            (230, 40, 40),    # Epithelial: Red
            (30, 144, 255),   # Lymphocyte: Dodger Blue
            (50, 205, 50),    # Neutrophil: Lime Green
            (255, 215, 0),    # Macrophage: Gold/Yellow
        ]

    arr = np.asarray(class_masks)
    if arr.ndim == 3 and arr.shape[0] == 4:
        h, w = arr.shape[1], arr.shape[2]
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        for c_idx in range(4):
            mask = arr[c_idx] > 0
            rgb[mask] = colors[c_idx]
        return rgb
    elif arr.ndim == 2:
        h, w = arr.shape
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        for c_idx in range(4):
            mask = (arr == (c_idx + 1)) | (arr == c_idx)
            rgb[mask] = colors[c_idx]
        return rgb
    return np.zeros((arr.shape[-2], arr.shape[-1], 3), dtype=np.uint8)


def colorize_probability_map(prob: np.ndarray) -> np.ndarray:
    """
    Converts 2D probability [H, W] in [0, 1] into an RGB JET heatmap.
    """
    p = np.clip(np.asarray(prob) * 255.0, 0, 255).astype(np.uint8)
    bgr = cv2.applyColorMap(p, cv2.COLORMAP_JET)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def colorize_flow_field(flow: np.ndarray, bg_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Converts 2D flow [2, H, W] in (y, x) convention (flow[0]=Fy, flow[1]=Fx)
    into an RGB HSV color-wheel representation.
    Zeros out background regions so that background is clean black (no rainbow speckles).
    """
    flow_np = np.asarray(flow, dtype=np.float32)
    if flow_np.ndim != 3 or flow_np.shape[0] != 2:
        h, w = flow_np.shape[-2:]
        return np.zeros((h, w, 3), dtype=np.uint8)

    fy = flow_np[0].copy()
    fx = flow_np[1].copy()

    if bg_mask is not None:
        bg_bool = np.asarray(bg_mask, dtype=bool)
        fx[bg_bool] = 0.0
        fy[bg_bool] = 0.0

    h, w = fx.shape
    mag, ang = cv2.cartToPolar(fx, fy)

    hsv = np.zeros((h, w, 3), dtype=np.uint8)
    nonzero = mag > 1e-4
    if np.any(nonzero):
        hsv[nonzero, 0] = (ang[nonzero] * 180.0 / np.pi / 2.0).astype(np.uint8)
        hsv[nonzero, 1] = 255  # only saturate true non-zero vectors

        max_mag = float(mag[nonzero].max()) if np.any(nonzero) else 0.0
        if max_mag > 1e-6:
            hsv[nonzero, 2] = np.clip((mag[nonzero] / max_mag) * 255.0, 1, 255).astype(np.uint8)

    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def assign_instance_classes_by_majority_vote(
    instances: np.ndarray,
    cls_prob: np.ndarray,
    num_classes: int = 4,
    binary_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, int]]:
    """
    Decide the phenotype class of each segmented cell instance via majority voting
    over all pixels belonging to that instance, ensuring the entire instance has a
    single uniform class instead of a direct pixel-wise overlay.

    Args:
        instances: [H, W] integer instance mask (0=bg, 1..N=cell instances).
        cls_prob: [C, H, W] probability map from phenotype head:
                  - Either 5 channels: [0: bg, 1: epi, 2: lym, 3: neu, 4: mac]
                  - Or 4 channels: [0: epi, 1: lym, 2: neu, 3: mac]
        num_classes: Number of foreground cell phenotype classes (default 4 for MoNuSAC).
        binary_mask: Optional [H, W] binary mask to recover any orphan foreground pixels.

    Returns:
        pred_class_masks: [num_classes, H, W] uint8 masks where each instance belongs to exactly one class.
        pred_classes_color: [H, W, 3] uint8 RGB image where each instance is painted with its class color.
        instance_to_class: Dict mapping instance_id -> class_id (0..num_classes-1).
    """
    from scipy.ndimage import label

    inst = np.asarray(instances, dtype=np.int32).copy()
    h, w = inst.shape[-2:]

    # Fallback if instances are empty but binary mask has foreground
    if inst.max() == 0 and binary_mask is not None and binary_mask.max() > 0:
        inst, _ = label((binary_mask > 0).astype(np.uint8))
    elif binary_mask is not None and binary_mask.max() > 0:
        # Check if there are orphan foreground pixels in binary_mask not in instances
        orphan_mask = (binary_mask > 0) & (inst == 0)
        if orphan_mask.any():
            orphan_labeled, num_orphans = label(orphan_mask.astype(np.uint8))
            if num_orphans > 0:
                max_id = int(inst.max())
                inst[orphan_mask] = orphan_labeled[orphan_mask] + max_id

    pred_class_masks = np.zeros((num_classes, h, w), dtype=np.uint8)
    instance_to_class: Dict[int, int] = {}

    if cls_prob is None or inst.max() == 0:
        colorized = colorize_multiclass_mask(pred_class_masks)
        return pred_class_masks, colorized, instance_to_class

    # Extract foreground phenotype probabilities
    if cls_prob.shape[0] >= num_classes + 1:
        # 5-channel output: slice channels 1..num_classes
        fg_probs = cls_prob[1 : num_classes + 1]
    else:
        fg_probs = cls_prob[:num_classes]

    # Pixel-wise foreground argmax
    fg_argmax = np.argmax(fg_probs, axis=0)  # [H, W] in 0..num_classes-1

    inst_ids = np.unique(inst)
    inst_ids = inst_ids[inst_ids > 0]

    for inst_id in inst_ids:
        inst_mask = (inst == inst_id)
        # Count pixel votes for each phenotype within this instance
        votes = np.bincount(fg_argmax[inst_mask], minlength=num_classes)
        max_votes = votes.max()
        candidate_classes = np.where(votes == max_votes)[0]

        if len(candidate_classes) == 1:
            winner = int(candidate_classes[0])
        else:
            # Tie-break using average class probability across instance pixels
            mean_probs = fg_probs[:, inst_mask].mean(axis=1)
            winner = int(candidate_classes[np.argmax(mean_probs[candidate_classes])])

        instance_to_class[int(inst_id)] = winner
        pred_class_masks[winner, inst_mask] = 1

    colorized = colorize_multiclass_mask(pred_class_masks)
    return pred_class_masks, colorized, instance_to_class


# colorize_4class_map is imported from utils.j4_utils


def create_tp_fp_fn_overlay(
    image: np.ndarray,
    gt_binary: np.ndarray,
    pred_binary: np.ndarray,
    alpha: float = 0.5,
    add_legend: bool = True,
) -> np.ndarray:
    """
    Create a pixel-level error overlay on the original RGB image:
      - True Positive (TP):  Green  [0, 255, 0]   (Correctly identified nucleus/gland)
      - False Positive (FP): Red    [255, 0, 0]   (False alarm / extra prediction)
      - False Negative (FN): Yellow [255, 220, 0] (Missed ground truth)

    Args:
        image: RGB uint8 image [H, W, 3].
        gt_binary: Ground truth binary mask [H, W] in {0, 1}.
        pred_binary: Predicted binary mask [H, W] in {0, 1}.
        alpha: Blending transparency factor.
        add_legend: If True, prepends an informative top legend banner.

    Returns:
        RGB uint8 image with TP/FP/FN colored overlay.
    """
    h, w = image.shape[:2]
    gt_bin = (np.asarray(gt_binary) > 0)
    pred_bin = (np.asarray(pred_binary) > 0)

    tp = gt_bin & pred_bin
    fp = (~gt_bin) & pred_bin
    fn = gt_bin & (~pred_bin)

    overlay = image.astype(np.float32).copy()

    # Colors in RGB format
    TP_COLOR = np.array([0, 255, 0], dtype=np.float32)       # Green
    FP_COLOR = np.array([255, 0, 0], dtype=np.float32)       # Red
    FN_COLOR = np.array([255, 220, 0], dtype=np.float32)     # Yellow

    if np.any(tp):
        overlay[tp] = (1.0 - alpha) * overlay[tp] + alpha * TP_COLOR
    if np.any(fp):
        overlay[fp] = (1.0 - alpha) * overlay[fp] + alpha * FP_COLOR
    if np.any(fn):
        overlay[fn] = (1.0 - alpha) * overlay[fn] + alpha * FN_COLOR

    overlay = np.clip(overlay, 0, 255).astype(np.uint8)

    if not add_legend:
        return overlay

    # Create top banner with legend
    banner_h = max(36, int(round(h * 0.045)))
    banner = np.full((banner_h, w, 3), 32, dtype=np.uint8)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(0.75, w / 1500.0))
    thickness = 1 if font_scale < 0.65 else 2

    legend_items = [
        ("TP: Hit", (0, 255, 0)),
        ("FP: False Alarm", (255, 0, 0)),
        ("FN: Missed", (255, 220, 0)),
    ]

    box_size = max(14, int(round(banner_h * 0.45)))
    spacing = w // len(legend_items)
    y_center = banner_h // 2

    for idx, (label, color) in enumerate(legend_items):
        x_start = idx * spacing + max(10, int(w * 0.02))
        y1 = y_center - box_size // 2
        y2 = y_center + box_size // 2
        x1 = x_start
        x2 = x_start + box_size

        # Swatch
        banner[y1:y2, x1:x2] = color
        cv2.rectangle(banner, (x1, y1), (x2, y2), (255, 255, 255), 1)

        # Text label
        text_x = x2 + 8
        text_size = cv2.getTextSize(label, font, font_scale, thickness)[0]
        text_y = y_center + text_size[1] // 2
        cv2.putText(banner, label, (text_x, text_y), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)

    return np.vstack([banner, overlay])


def create_comparison_panel(
    image: np.ndarray,
    gt_binary: np.ndarray,
    pred_binary: np.ndarray,
    overlay: np.ndarray,
    max_dim: int = 1024,
) -> np.ndarray:
    """
    Create a clean 2x2 comparison panel:
      Top-Left: Original Image      | Top-Right: TP/FP/FN Overlay
      Bottom-Left: Ground Truth Mask | Bottom-Right: Prediction Mask
    """
    h, w = image.shape[:2]

    # Convert binary masks to 3-channel RGB for tiling
    gt_rgb = np.stack([(gt_binary > 0).astype(np.uint8) * 255] * 3, axis=-1)
    pred_rgb = np.stack([(pred_binary > 0).astype(np.uint8) * 255] * 3, axis=-1)

    if overlay.shape[0] != h:
        overlay_crop = overlay[-h:, :w]
    else:
        overlay_crop = overlay[:h, :w]

    def add_label(img: np.ndarray, text: str) -> np.ndarray:
        out = img.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.5, min(1.0, w / 1000.0))
        th = 2
        bh = max(30, int(round(h * 0.045)))
        out[:bh, :, :] = (out[:bh, :, :] * 0.3).astype(np.uint8)
        cv2.putText(out, text, (10, bh - 8), font, scale, (255, 255, 255), th, cv2.LINE_AA)
        return out

    p1 = add_label(image, "Original Image")
    p2 = add_label(overlay_crop, "TP (Green) | FP (Red) | FN (Yellow)")
    p3 = add_label(gt_rgb, "Ground Truth Mask")
    p4 = add_label(pred_rgb, "Predicted Mask")

    row1 = np.hstack([p1, p2])
    row2 = np.hstack([p3, p4])
    grid = np.vstack([row1, row2])

    if max(grid.shape[:2]) > max_dim:
        scale = max_dim / float(max(grid.shape[:2]))
        new_w = int(round(grid.shape[1] * scale))
        new_h = int(round(grid.shape[0] * scale))
        grid = cv2.resize(grid, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return grid


def _ensure_rgb_uint8(img: np.ndarray) -> np.ndarray:
    """Normalizes 2D/3D grayscale, bool, or float arrays to [H, W, 3] uint8 RGB."""
    arr = np.asarray(img)
    if arr.ndim == 2:
        if arr.dtype == bool or (arr.max() <= 1 and arr.min() >= 0 and np.issubdtype(arr.dtype, np.integer)):
            arr = arr.astype(np.uint8) * 255
        elif np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(arr * (255.0 if arr.max() <= 1.0 else 1.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return np.stack([arr, arr, arr], axis=-1)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return _ensure_rgb_uint8(arr[..., 0])
    if np.issubdtype(arr.dtype, np.floating):
        scale = 255.0 if arr.max() <= 1.0 else 1.0
        return np.clip(arr[..., :3] * scale, 0, 255).astype(np.uint8)
    return np.clip(arr[..., :3], 0, 255).astype(np.uint8)


def _draw_instance_contours(
    image_rgb: np.ndarray,
    instance_mask: np.ndarray,
    color: Tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Overlays crisp predicted instance boundaries onto an RGB histology image."""
    out = _ensure_rgb_uint8(image_rgb).copy()
    inst = np.asarray(instance_mask, dtype=np.int32)
    if inst.size == 0 or inst.max() <= 0:
        return out
    fg = inst > 0
    up = np.pad(inst[1:, :], ((0, 1), (0, 0)), constant_values=0)
    dn = np.pad(inst[:-1, :], ((1, 0), (0, 0)), constant_values=0)
    lf = np.pad(inst[:, 1:], ((0, 0), (0, 1)), constant_values=0)
    rt = np.pad(inst[:, :-1], ((0, 0), (1, 0)), constant_values=0)
    edge = fg & ((inst != up) | (inst != dn) | (inst != lf) | (inst != rt))
    if thickness > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
        edge = cv2.dilate(edge.astype(np.uint8), k) > 0
    out[edge] = color
    return out


def _compute_gt_j_target(
    gt_instance: np.ndarray,
    num_classes: int = 4,
    is_gland: bool = False,
    use_full_boundary: bool = False,
    boundary_thickness: Optional[int] = None,
) -> np.ndarray:
    """Computes semantic 3-class or 4-class J target from an instance mask for panel visualization."""
    inst = np.asarray(gt_instance, dtype=np.int32)
    se1 = 0 if is_gland else 1
    se2 = 15 if is_gland else 7
    bdry_th = int(boundary_thickness) if boundary_thickness is not None else (2 if is_gland else 1)
    try:
        from create_datasets.utils import compute_3class_target as _ds_j3, compute_4class_target as _ds_j4
        if num_classes == 3:
            return _ds_j3(inst, se1_radius=se1, use_full_boundary=use_full_boundary, boundary_thickness=bdry_th)
        return _ds_j4(inst, se1_radius=se1, se2_radius=se2, use_full_boundary=use_full_boundary, boundary_thickness=bdry_th)
    except Exception:
        from datasets.multitask_collate import compute_3class_target as _pt_j3, compute_4class_target as _pt_j4
        t = torch.from_numpy(inst).unsqueeze(0)
        if num_classes == 3:
            return _pt_j3(t).squeeze(0).numpy()
        out = _pt_j4(t).squeeze(0).numpy()
        if use_full_boundary and inst.max() > 0:
            fg = inst > 0
            up = np.pad(inst[1:, :], ((0, 1), (0, 0)), constant_values=0)
            dn = np.pad(inst[:-1, :], ((1, 0), (0, 0)), constant_values=0)
            lf = np.pad(inst[:, 1:], ((0, 0), (0, 1)), constant_values=0)
            rt = np.pad(inst[:, :-1], ((0, 0), (1, 0)), constant_values=0)
            bdry = fg & ((inst != up) | (inst != dn) | (inst != lf) | (inst != rt))
            out[fg & (~bdry)] = 1
            out[bdry] = 2
        return out


def _compute_semantic_class_metrics(
    gt_map: np.ndarray,
    pred_map: np.ndarray,
    class_names: Tuple[str, ...],
    smooth: float = 1e-6,
) -> List[Dict[str, Any]]:
    """Computes per-class Dice, IoU, and pixel presence for integer semantic maps."""
    gt_arr = np.asarray(gt_map, dtype=np.int64)
    pr_arr = np.asarray(pred_map, dtype=np.int64)
    total = max(1, int(gt_arr.size))
    rows: List[Dict[str, Any]] = []
    for cid, cname in enumerate(class_names):
        g = gt_arr == cid
        p = pr_arr == cid
        ga = int(g.sum())
        pa = int(p.sum())
        inter = int((g & p).sum())
        union = ga + pa - inter
        if ga + pa == 0:
            dice, iou, present = 1.0, 1.0, False
        else:
            dice = (2.0 * inter + smooth) / (ga + pa + smooth)
            iou = (inter + smooth) / (union + smooth) if union > 0 else 1.0
            present = True
        rows.append({
            "class_id": cid,
            "name": cname,
            "dice": float(dice),
            "iou": float(iou),
            "gt_pct": 100.0 * ga / total,
            "pred_pct": 100.0 * pa / total,
            "present": present,
        })
    return rows


def _put_fitted_text_lines(
    canvas: np.ndarray,
    lines: List[Tuple[str, float, Tuple[int, int, int], int]],
    margin_x: int = 16,
    start_y: int = 12,
    line_gap: int = 8,
) -> int:
    """
    Renders text lines onto `canvas`, automatically wrapping at ' | ' or shrinking
    font_scale so long image names and per-class metric strings never clip off-screen.
    Returns final y coordinate below the last rendered line.
    """
    h_max, w_max = canvas.shape[:2]
    max_text_w = max(80, w_max - 2 * margin_x)
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = start_y

    def _fit_single(txt: str, base_scale: float, thickness: int) -> Tuple[float, int, Tuple[int, int]]:
        sc = base_scale
        while sc > 0.30:
            sz = cv2.getTextSize(txt, font, sc, thickness)[0]
            if sz[0] <= max_text_w:
                return sc, thickness, sz
            sc -= 0.04
        th = 1
        while sc > 0.24:
            sz = cv2.getTextSize(txt, font, sc, th)[0]
            if sz[0] <= max_text_w:
                return sc, th, sz
            sc -= 0.02
        return 0.24, 1, cv2.getTextSize(txt, font, 0.24, 1)[0]

    for raw_txt, base_sc, color, base_th in lines:
        sz_base = cv2.getTextSize(raw_txt, font, base_sc, base_th)[0]
        chunks = [raw_txt]
        if sz_base[0] > max_text_w and " | " in raw_txt:
            parts = raw_txt.split(" | ")
            if len(parts) >= 2:
                mid = len(parts) // 2
                chunks = [" | ".join(parts[:mid]), "   " + " | ".join(parts[mid:])]
        for chunk in chunks:
            sc, th, (tw, th_px) = _fit_single(chunk, base_sc, base_th)
            baseline_y = y + th_px
            if baseline_y + 4 < h_max:
                cv2.putText(canvas, chunk, (margin_x, baseline_y), font, sc, color, th, cv2.LINE_AA)
            y += th_px + line_gap
    return y


def create_unified_evaluation_panel(
    image_name: str,
    dataset_name: str,
    orig_shape: Tuple[int, int],
    tiles: List[Tuple[np.ndarray, str, bool]],
    header_lines: List[str],
    legend_items: Optional[List[Tuple[str, Tuple[int, int, int]]]] = None,
    cols: int = 4,
    tile_width: int = 380,
) -> np.ndarray:
    """
    Creates a unified multi-row evaluation visualization panel containing:
      - Top header banner with image title, dimensions, overall metrics, and per-class metrics
      - Color swatch legend strip
      - Grid of GT + all corresponding predicted maps, with per-tile labels and crisp dividers
    Each entry in `tiles` is `(img_array, title, is_discrete)`.
    """
    orig_h, orig_w = max(1, int(orig_shape[0])), max(1, int(orig_shape[1]))
    cols = max(1, int(cols))
    tile_w = max(320, int(tile_width))
    # Keep aspect ratio while preventing ultra-short or ultra-tall tiles
    tile_h = int(round(orig_h * (tile_w / float(orig_w))))
    tile_h = max(210, min(480, tile_h))

    tile_bar_h = 30
    pad_px = 3
    cell_w = tile_w + 2 * pad_px
    cell_h = tile_h + tile_bar_h + 2 * pad_px

    num_tiles = len(tiles)
    rows = max(1, int(np.ceil(num_tiles / float(cols))))

    grid_rows = []
    for r in range(rows):
        row_cells = []
        for c in range(cols):
            idx = r * cols + c
            cell = np.full((cell_h, cell_w, 3), 38, dtype=np.uint8)
            if idx < num_tiles:
                t_img, t_label, is_discrete = tiles[idx]
                rgb = _ensure_rgb_uint8(t_img)
                if rgb.shape[1] != tile_w or rgb.shape[0] != tile_h:
                    if is_discrete:
                        interp = cv2.INTER_NEAREST
                    elif rgb.shape[1] > tile_w or rgb.shape[0] > tile_h:
                        interp = cv2.INTER_AREA
                    else:
                        interp = cv2.INTER_LINEAR
                    rgb = cv2.resize(rgb, (tile_w, tile_h), interpolation=interp)

                bar = np.full((tile_bar_h, tile_w, 3), 24, dtype=np.uint8)
                font = cv2.FONT_HERSHEY_SIMPLEX
                sc = 0.50
                while sc > 0.28 and cv2.getTextSize(t_label, font, sc, 1)[0][0] > (tile_w - 14):
                    sc -= 0.03
                th_txt = 2 if sc >= 0.46 else 1
                sz = cv2.getTextSize(t_label, font, sc, th_txt)[0]
                ty = (tile_bar_h + sz[1]) // 2 - 1
                cv2.putText(bar, t_label, (8, ty), font, sc, (240, 244, 248), th_txt, cv2.LINE_AA)

                framed = np.vstack([bar, rgb])
                cell[pad_px : pad_px + tile_bar_h + tile_h, pad_px : pad_px + tile_w] = framed
            else:
                cell[:, :] = [18, 22, 30]
            row_cells.append(cell)
        grid_rows.append(np.hstack(row_cells))

    grid = np.vstack(grid_rows)
    canvas_w = grid.shape[1]

    # Build rich header banner with title, metrics, per-class metrics, and legend swatches
    ds_tag = str(dataset_name).upper()
    title_str = f"[{ds_tag}] {image_name}  ({orig_h}x{orig_w})"
    styled_lines: List[Tuple[str, float, Tuple[int, int, int], int]] = [
        (title_str, 0.70, (255, 255, 255), 2),
    ]
    for i, hline in enumerate(header_lines):
        if not hline:
            continue
        col = (140, 235, 190) if i == 0 else (210, 222, 235)
        styled_lines.append((hline, 0.52, col, 1))

    # Measure required banner height generously then crop exact height used
    max_banner_h = 80 + 44 * max(1, len(styled_lines)) + (38 if legend_items else 0)
    banner = np.full((max_banner_h, canvas_w, 3), 18, dtype=np.uint8)
    y_after = _put_fitted_text_lines(banner, styled_lines, margin_x=16, start_y=12, line_gap=9)

    if legend_items:
        y_leg = y_after + 6
        x_cur = 16
        box_sz = 14
        font = cv2.FONT_HERSHEY_SIMPLEX
        leg_scale = 0.44
        for leg_label, leg_rgb in legend_items:
            tw = cv2.getTextSize(leg_label, font, leg_scale, 1)[0][0]
            item_w = box_sz + 6 + tw + 18
            if x_cur + item_w > canvas_w - 12 and x_cur > 16:
                x_cur = 16
                y_leg += 22
            if y_leg + box_sz + 6 < max_banner_h:
                banner[y_leg : y_leg + box_sz, x_cur : x_cur + box_sz] = leg_rgb
                cv2.rectangle(banner, (x_cur, y_leg), (x_cur + box_sz, y_leg + box_sz), (200, 200, 200), 1)
                cv2.putText(banner, leg_label, (x_cur + box_sz + 6, y_leg + box_sz - 2), font, leg_scale, (225, 230, 238), 1, cv2.LINE_AA)
            x_cur += item_w
        y_after = y_leg + box_sz + 10
    else:
        y_after += 6

    banner_h = min(max_banner_h, max(48, y_after + 4))
    banner = banner[:banner_h, :, :]
    banner[-2:, :, :] = [70, 130, 180]  # subtle steel-blue separator line

    return np.vstack([banner, grid])


def create_all_heads_panel(
    image: np.ndarray,
    gland_inst: np.ndarray,
    cell_inst: np.ndarray,
    pheno_rgb: np.ndarray,
    max_dim: int = 1600,
    gland_prob: Optional[np.ndarray] = None,
    gland_4class_rgb: Optional[np.ndarray] = None,
    cell_prob: Optional[np.ndarray] = None,
    cell_flow_rgb: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> np.ndarray:
    """
    Creates a unified multi-head prediction panel combining all active decoder heads.
    When auxiliary flow/probability/4-class maps are supplied, renders a 2x4 panel;
    otherwise renders the classic 2x2 all-heads overview.
    """
    h, w = image.shape[:2]
    gland_rgb = colorize_instance_mask(gland_inst)
    gland_num_rgb = overlay_instance_labels(gland_inst)
    cell_rgb = colorize_instance_mask(cell_inst)
    cell_num_rgb = overlay_instance_labels(cell_inst)

    has_extras = any(x is not None for x in (gland_prob, gland_4class_rgb, cell_prob, cell_flow_rgb))
    if has_extras or title:
        gland_tile = _render_labeled_instance_tile(gland_inst, 380, (h, w))
        cell_tile = _render_labeled_instance_tile(cell_inst, 380, (h, w))
        tiles: List[Tuple[np.ndarray, str, bool]] = [
            (image, "Original Image", False),
            (gland_4class_rgb if gland_4class_rgb is not None else (colorize_probability_map(gland_prob) if gland_prob is not None else _draw_instance_contours(image, gland_inst, (0, 255, 255))), "Gland 4-Class / Prob" if gland_4class_rgb is not None or gland_prob is not None else "Gland Contours", gland_4class_rgb is not None),
            (gland_rgb, f"Gland Instances (n={int(gland_inst.max())})", True),
            (gland_tile, f"Gland Instances + IDs (n={int(gland_inst.max())})", True),
            (colorize_probability_map(cell_prob) if cell_prob is not None else _draw_instance_contours(image, cell_inst, (50, 255, 50)), "Cell Prob Heatmap" if cell_prob is not None else "Cell Contours", False),
            (cell_flow_rgb if cell_flow_rgb is not None else _ensure_rgb_uint8((cell_inst > 0).astype(np.uint8) * 255), "Cell Flow Field" if cell_flow_rgb is not None else "Cell Binary Mask", cell_flow_rgb is None),
            (cell_rgb, f"Cell Instances (n={int(cell_inst.max())})", True),
            (cell_tile, f"Cell Instances + IDs (n={int(cell_inst.max())})", True),
            (pheno_rgb, "MoNuSAC Phenotypes", True),
            (colorize_probability_map(gland_prob) if (gland_prob is not None and gland_4class_rgb is not None) else _draw_instance_contours(image, gland_inst, (0, 255, 255)), "Gland Prob Heatmap" if (gland_prob is not None and gland_4class_rgb is not None) else "Gland Contours on H&E", False),
        ]
        panel = create_unified_evaluation_panel(
            image_name=title or "Multi-Task Inference",
            dataset_name="ALL-HEADS",
            orig_shape=(h, w),
            tiles=tiles,
            header_lines=[
                f"Detected Glands: {int(gland_inst.max())} | Detected Cell Nuclei: {int(cell_inst.max())}",
            ],
            legend_items=[
                ("Epithelial", (230, 40, 40)),
                ("Lymphocyte", (30, 144, 255)),
                ("Neutrophil", (50, 205, 50)),
                ("Macrophage", (255, 215, 0)),
            ],
            cols=4,
        )
        if max(panel.shape[:2]) > max_dim:
            sc = max_dim / float(max(panel.shape[:2]))
            panel = cv2.resize(panel, (int(round(panel.shape[1] * sc)), int(round(panel.shape[0] * sc))), interpolation=cv2.INTER_AREA)
        return panel

    def add_label(img: np.ndarray, text: str) -> np.ndarray:
        out = img.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.42, min(0.85, w / 1100.0))
        th = 2
        bh = max(32, int(round(h * 0.05)))
        out[:bh, :, :] = (out[:bh, :, :] * 0.25).astype(np.uint8)
        cv2.putText(out, text, (10, bh - 9), font, scale, (255, 255, 255), th, cv2.LINE_AA)
        return out

    p1 = add_label(image, "Original Image")
    p2 = add_label(gland_num_rgb, "GLaS Gland Head (Instances + IDs)")
    p3 = add_label(cell_num_rgb, "Shared Cell Nuclei Head (Instances + IDs)")
    p4 = add_label(pheno_rgb, "MoNuSAC Phenotype Head (Classes)")

    row1 = np.hstack([p1, p2])
    row2 = np.hstack([p3, p4])
    grid = np.vstack([row1, row2])

    if max(grid.shape[:2]) > max_dim:
        scale = max_dim / float(max(grid.shape[:2]))
        new_w = int(round(grid.shape[1] * scale))
        new_h = int(round(grid.shape[0] * scale))
        grid = cv2.resize(grid, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return grid


def create_dataset_panel(
    image: np.ndarray,
    gt_inst: np.ndarray,
    pred_inst: np.ndarray,
    overlay: np.ndarray,
    max_dim: int = 1024,
) -> np.ndarray:
    """
    Creates a 2x2 dataset-specific comparison panel:
      Top-Left: Original Image                 | Top-Right: TP/FP/FN Error Overlay
      Bottom-Left: Ground Truth Instances      | Bottom-Right: Predicted Instances
    """
    h, w = image.shape[:2]
    gt_rgb = colorize_instance_mask(gt_inst)
    pred_rgb = overlay_instance_labels(pred_inst)

    if overlay.shape[0] != h:
        overlay_crop = overlay[-h:, :w]
    else:
        overlay_crop = overlay[:h, :w]

    def add_label(img: np.ndarray, text: str) -> np.ndarray:
        out = img.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.42, min(0.85, w / 1100.0))
        th = 2
        bh = max(32, int(round(h * 0.05)))
        out[:bh, :, :] = (out[:bh, :, :] * 0.25).astype(np.uint8)
        cv2.putText(out, text, (10, bh - 9), font, scale, (255, 255, 255), th, cv2.LINE_AA)
        return out

    p1 = add_label(image, "Original Image")
    p2 = add_label(overlay_crop, "TP (Green) | FP (Red) | FN (Yellow)")
    p3 = add_label(gt_rgb, "Ground Truth Instances")
    p4 = add_label(pred_rgb, "Predicted Instances")

    row1 = np.hstack([p1, p2])
    row2 = np.hstack([p3, p4])
    grid = np.vstack([row1, row2])

    if max(grid.shape[:2]) > max_dim:
        scale = max_dim / float(max(grid.shape[:2]))
        new_w = int(round(grid.shape[1] * scale))
        new_h = int(round(grid.shape[0] * scale))
        grid = cv2.resize(grid, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return grid


def create_monusac_dataset_panel(
    image: np.ndarray,
    gt_inst: np.ndarray,
    pred_inst: np.ndarray,
    overlay: np.ndarray,
    gt_pheno_rgb: np.ndarray,
    pred_pheno_rgb: np.ndarray,
    max_dim: int = 1200,
) -> np.ndarray:
    """
    Creates a 2x3 dataset-specific comparison panel for MoNuSAC:
      Top Row:    Original Image | Ground Truth Instances | Predicted Instances
      Bottom Row: TP/FP/FN Error Overlay | GT Phenotypes | Predicted Phenotypes
    """
    h, w = image.shape[:2]
    gt_rgb = colorize_instance_mask(gt_inst)
    pred_rgb = overlay_instance_labels(pred_inst)

    if overlay.shape[0] != h:
        overlay_crop = overlay[-h:, :w]
    else:
        overlay_crop = overlay[:h, :w]

    def add_label(img: np.ndarray, text: str) -> np.ndarray:
        out = img.copy()
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.42, min(0.85, w / 1100.0))
        th = 2
        bh = max(32, int(round(h * 0.05)))
        out[:bh, :, :] = (out[:bh, :, :] * 0.25).astype(np.uint8)
        cv2.putText(out, text, (10, bh - 9), font, scale, (255, 255, 255), th, cv2.LINE_AA)
        return out

    p1 = add_label(image, "Original Image")
    p2 = add_label(gt_rgb, "Ground Truth Instances")
    p3 = add_label(pred_rgb, "Predicted Instances")
    p4 = add_label(overlay_crop, "TP (Grn) | FP (Red) | FN (Yel)")
    p5 = add_label(gt_pheno_rgb, "Ground Truth Phenotypes")
    p6 = add_label(pred_pheno_rgb, "Predicted Phenotypes")

    row1 = np.hstack([p1, p2, p3])
    row2 = np.hstack([p4, p5, p6])
    grid = np.vstack([row1, row2])

    if max(grid.shape[:2]) > max_dim:
        scale = max_dim / float(max(grid.shape[:2]))
        new_w = int(round(grid.shape[1] * scale))
        new_h = int(round(grid.shape[0] * scale))
        grid = cv2.resize(grid, (new_w, new_h), interpolation=cv2.INTER_AREA)

    return grid


def predict_whole_image_multitask(
    model: torch.nn.Module,
    image_rgb: np.ndarray,
    device: torch.device,
    config: Optional[Dict[str, Any]] = None,
    patch_size: Optional[int] = None,
    stride: Optional[int] = None,
    overlap: Optional[float] = None,
    patch_batch_size: int = 4,
    min_instance_size: Optional[int] = None,
    glas_patch_size: Optional[int] = None,
    cell_patch_size: Optional[int] = None,
    glas_stride: Optional[int] = None,
    cell_stride: Optional[int] = None,
    flow_method: Optional[str] = None,
    branches: Tuple[str, ...] = ("gland", "cell"),
    require_explicit_branch_keys: bool = False,
) -> Dict[str, Any]:
    """
    Config-driven simultaneous multi-task sliding-window inference across a full-size image.
    Dynamically adapts to the model configuration:
      - Resolution: supports both mixed-resolution (e.g. 512px GLaS / 256px Cells) via dual
        resolution-matched passes and uniform-resolution via a single shared pass.
      - Gland head: supports 1-ch binary, 2-ch softmax, 3-ch J, or 4-ch J outputs.
      - Cell head: supports 1-ch/2-ch binary + 2-ch (Fy, Fx) flow separation (`flow_cut` /
        `flow_marching`), 3-ch J, 4-ch J, or plain binary outputs.
      - Phenotype head: 5-ch (bg + 4 cell classes) majority-vote assignment per separated nucleus.

    Returns:
      Dictionary containing stitched full-resolution numpy arrays for 'gland', 'cell', and 'phenotype'.
    """
    orig_h, orig_w = image_rgb.shape[:2]

    cfg = config or {}
    data_cfg = cfg.get("dataset", cfg.get("data", {}))
    test_cfg = cfg.get("test", {})
    model_cfg = cfg.get("model", {})

    g_patch = int(
        glas_patch_size
        or test_cfg.get("glas_patch_size", data_cfg.get("glas_patch_size", test_cfg.get("patch_size", patch_size or 512)))
    )
    c_patch = int(
        cell_patch_size
        or test_cfg.get("cell_patch_size", data_cfg.get("cell_patch_size", test_cfg.get("patch_size", patch_size or g_patch)))
    )
    g_stride = None if overlap is not None else int(glas_stride or test_cfg.get("glas_stride", stride or (g_patch // 2)))
    c_stride = None if overlap is not None else int(cell_stride or test_cfg.get("cell_stride", stride or (c_patch // 2)))

    approach = str(model_cfg.get("approach", "")).lower().strip()
    enable_cell_flow = bool(model_cfg.get("enable_cell_flow", False)) or ("flow" in approach)
    active_flow_method = flow_method or test_cfg.get("flow_method") or "flow_cut"
    num_cls_total = int(model_cfg.get("heads", {}).get("classification", {}).get("num_classes", 5))
    num_fg_classes = max(1, num_cls_total - 1)

    def _to_probs(logits: torch.Tensor, target_hw: Tuple[int, int]) -> np.ndarray:
        if logits.ndim == 3:
            logits = logits.unsqueeze(1)
        if logits.shape[-2:] != target_hw:
            logits = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
        if logits.shape[1] > 1:
            return F.softmax(logits, dim=1).detach().cpu().numpy()
        return torch.sigmoid(logits).detach().cpu().numpy()

    def _run_pass(p_size: int, p_stride: Optional[int], task_arg: Optional[str]):
        patches, coords, orig_shape, padded_shape = patchify_image(
            image=image_rgb,
            patch_size=p_size,
            stride=p_stride,
            overlap=overlap,
        )
        g_probs, c_probs, c_flows, cls_probs = [], [], [], []
        model.eval()
        with torch.inference_mode():
            for i in range(0, len(patches), patch_batch_size):
                chunk = patches[i : i + patch_batch_size].to(device, non_blocking=True)
                target_hw = (chunk.shape[-2], chunk.shape[-1])
                if task_arg is not None:
                    try:
                        raw_out = model(chunk, task=task_arg)
                    except TypeError:
                        raw_out = model(chunk)
                else:
                    raw_out = model(chunk)

                if isinstance(raw_out, dict):
                    g_logits = _get_first(raw_out, ["gland_seg", "glas_seg", "gland_binary", "glas_binary"])
                    c_logits = _get_first(raw_out, ["cell_seg", "monuseg_seg", "monusac_seg", "cell_binary", "monuseg_binary"])
                    c_flow = _get_first(raw_out, ["cell_flow", "monuseg_flow", "monusac_flow", "flow"])
                    cls_logits = _get_first(raw_out, ["cell_class", "monusac_class", "classification"])
                elif require_explicit_branch_keys:
                    g_logits = None
                    c_logits = None
                    c_flow = None
                    cls_logits = None
                elif isinstance(raw_out, (tuple, list)):
                    g_logits = raw_out[0]
                    c_logits = raw_out[0]
                    c_flow = None
                    cls_logits = None
                    if len(raw_out) >= 3:
                        c_flow = raw_out[1] if (raw_out[1] is not None and raw_out[1].shape[1] == 2) else raw_out[2]
                        cls_logits = raw_out[2] if c_flow is raw_out[1] else raw_out[1]
                    elif len(raw_out) == 2 and raw_out[1] is not None:
                        if raw_out[1].shape[1] == 2:
                            c_flow = raw_out[1]
                        else:
                            cls_logits = raw_out[1]
                else:
                    g_logits = raw_out
                    c_logits = raw_out
                    c_flow = None
                    cls_logits = None

                if g_logits is not None:
                    g_probs.extend(_to_probs(g_logits, target_hw))
                if c_logits is not None:
                    c_probs.extend(_to_probs(c_logits, target_hw))
                if c_flow is not None:
                    if c_flow.shape[-2:] != target_hw:
                        c_flow = F.interpolate(c_flow, size=target_hw, mode="bilinear", align_corners=False)
                    c_flows.extend(c_flow.detach().cpu().numpy())
                if cls_logits is not None:
                    if cls_logits.shape[-2:] != target_hw:
                        cls_logits = F.interpolate(cls_logits, size=target_hw, mode="bilinear", align_corners=False)
                    cls_probs.extend(F.softmax(cls_logits, dim=1).detach().cpu().numpy())

        return {
            "coords": coords,
            "orig_shape": orig_shape,
            "padded_shape": padded_shape,
            "gland_probs": g_probs,
            "cell_probs": c_probs,
            "cell_flows": c_flows,
            "class_probs": cls_probs,
        }

    want_gland = "gland" in branches
    want_cell = "cell" in branches
    empty_pass: Dict[str, Any] = {"coords": [], "orig_shape": (orig_h, orig_w), "padded_shape": (orig_h, orig_w), "gland_probs": [], "cell_probs": [], "cell_flows": [], "class_probs": []}

    # Run single shared pass when both branches share resolution/stride, else only requested branches
    if want_gland and want_cell and g_patch == c_patch and g_stride == c_stride:
        shared = _run_pass(g_patch, g_stride, task_arg=None)
        g_pass = shared
        c_pass = shared
    else:
        g_pass = _run_pass(g_patch, g_stride, task_arg="glas") if want_gland else empty_pass
        c_pass = _run_pass(c_patch, c_stride, task_arg="monusac") if want_cell else empty_pass

    results: Dict[str, Any] = {}

    # 1. Stitch & Reconstruct GLaS Gland Head
    if want_gland and len(g_pass["coords"]) > 0 and len(g_pass["gland_probs"]) == len(g_pass["coords"]):
        full_gland_prob = stitch_multiclass_probability_map(
            patch_probs=g_pass["gland_probs"],
            coordinates=g_pass["coords"],
            orig_shape=g_pass["orig_shape"],
            padded_shape=g_pass["padded_shape"],
        )
        gland_min_size = resolve_min_instance_size("glas", config=config, default=min_instance_size)
        g_ch = full_gland_prob.shape[0]
        if g_ch == 4:
            gland_inst = class4_to_instances(
                full_gland_prob,
                min_size=gland_min_size,
                is_gland=True,
                fill_lumen=True,
                close_kernel=25,
                original_rgb=image_rgb,
            )
            gland_prob_2d = full_gland_prob[1] + full_gland_prob[2]
            gland_class_map = np.argmax(full_gland_prob, axis=0)
        elif g_ch == 3:
            gland_inst = j3_reconstruct_instances(full_gland_prob, min_size=gland_min_size, is_gland=True)
            gland_prob_2d = full_gland_prob[1] + full_gland_prob[2]
            gland_class_map = np.argmax(full_gland_prob, axis=0)
        else:
            gland_prob_2d = full_gland_prob[1] if g_ch == 2 else full_gland_prob[0]
            gland_bin_raw = remove_small_specs((gland_prob_2d > 0.5).astype(np.uint8), min_size=gland_min_size)
            gland_inst = binary_to_instances(gland_bin_raw, min_size=gland_min_size)
            gland_class_map = (gland_inst > 0).astype(np.int64)

        gland_bin = (gland_inst > 0).astype(np.uint8)
        results["gland"] = {
            "instances": gland_inst,
            "binary_mask": gland_bin,
            "probability": gland_prob_2d,
            "full_prob": full_gland_prob,
            "colorized_instances": colorize_instance_mask(gland_inst),
            "colorized_instances_numbered": overlay_instance_labels(gland_inst),
            "class_map": gland_class_map,
        }
        if g_ch == 4:
            results["gland"]["class4_map"] = gland_class_map
            results["gland"]["colorized_4class"] = colorize_4class_map(gland_class_map)

    # 2. Stitch & Reconstruct Shared Cell Head (with dynamic flow separation when available)
    if want_cell and len(c_pass["coords"]) > 0 and len(c_pass["cell_probs"]) == len(c_pass["coords"]):
        full_cell_prob = stitch_multiclass_probability_map(
            patch_probs=c_pass["cell_probs"],
            coordinates=c_pass["coords"],
            orig_shape=c_pass["orig_shape"],
            padded_shape=c_pass["padded_shape"],
        )
        cell_min_size = resolve_min_instance_size("monuseg", config=config, default=min_instance_size)
        c_ch = full_cell_prob.shape[0]
        full_flow = None
        clean_flow = None

        if c_ch == 4:
            cell_inst = class4_to_instances(full_cell_prob, min_size=cell_min_size)
            cell_inst = filter_small_instances(cell_inst, min_size=cell_min_size)
            cell_prob_2d = full_cell_prob[1] + full_cell_prob[2]
            cell_class_map = np.argmax(full_cell_prob, axis=0)
        elif c_ch == 3:
            cell_inst = j3_reconstruct_instances(full_cell_prob, min_size=cell_min_size, is_gland=False)
            cell_inst = filter_small_instances(cell_inst, min_size=cell_min_size)
            cell_prob_2d = full_cell_prob[1] + full_cell_prob[2]
            cell_class_map = np.argmax(full_cell_prob, axis=0)
        else:
            cell_prob_2d = full_cell_prob[1] if c_ch == 2 else full_cell_prob[0]
            cell_bin_raw = remove_small_specs((cell_prob_2d > 0.5).astype(np.uint8), min_size=cell_min_size)
            has_flow = len(c_pass["cell_flows"]) == len(c_pass["coords"]) and (enable_cell_flow or config is None)
            if has_flow:
                full_flow = stitch_flow_map(
                    c_pass["cell_flows"],
                    c_pass["coords"],
                    c_pass["orig_shape"],
                    c_pass["padded_shape"],
                )
                clean_flow = full_flow.copy()
                clean_flow[:, cell_bin_raw == 0] = 0.0
                cell_inst = flow_to_instances(cell_bin_raw, clean_flow, min_size=cell_min_size, method=active_flow_method)
                cell_inst[cell_bin_raw == 0] = 0
                cell_inst = filter_small_instances(cell_inst, min_size=cell_min_size)
            else:
                cell_inst = binary_to_instances(cell_bin_raw, min_size=cell_min_size)
            cell_class_map = (cell_inst > 0).astype(np.int64)

        cell_bin = (cell_inst > 0).astype(np.uint8)

        results["cell"] = {
            "instances": cell_inst,
            "binary_mask": cell_bin,
            "probability": cell_prob_2d,
            "full_prob": full_cell_prob,
            "colorized_instances": colorize_instance_mask(cell_inst),
            "colorized_instances_numbered": overlay_instance_labels(cell_inst),
            "class_map": cell_class_map,
        }
        if clean_flow is not None:
            results["cell"]["flow"] = clean_flow
            results["cell"]["full_flow"] = full_flow
            results["cell"]["colorized_flow"] = colorize_flow_field(clean_flow, bg_mask=(cell_bin == 0))
            results["cell"]["colorized_flow_all"] = colorize_flow_field(full_flow, bg_mask=None)
        if c_ch == 4:
            results["cell"]["class4_map"] = cell_class_map
            results["cell"]["colorized_4class"] = colorize_4class_map(cell_class_map)

    # 3. Stitch & Assign MoNuSAC Phenotype Classification Head
    if want_cell and len(c_pass["coords"]) > 0 and len(c_pass["class_probs"]) == len(c_pass["coords"]):
        full_cls_prob = stitch_multiclass_probability_map(
            patch_probs=c_pass["class_probs"],
            coordinates=c_pass["coords"],
            orig_shape=c_pass["orig_shape"],
            padded_shape=c_pass["padded_shape"],
        )
        cell_bin = results["cell"]["binary_mask"] if "cell" in results else np.ones((orig_h, orig_w), dtype=np.uint8)
        cell_inst = results["cell"]["instances"] if "cell" in results else np.zeros((orig_h, orig_w), dtype=np.int32)

        pred_class_masks, pheno_color, instance_to_class = assign_instance_classes_by_majority_vote(
            instances=cell_inst,
            cls_prob=full_cls_prob,
            num_classes=num_fg_classes,
            binary_mask=cell_bin,
        )

        results["phenotype"] = {
            "full_prob": full_cls_prob,
            "class_masks": pred_class_masks,
            "colorized_classes": pheno_color,
            "instance_to_class": instance_to_class,
        }

    return results


def _merge_legend_items(
    base_items: List[Tuple[str, Tuple[int, int, int]]],
    extra_items: List[Tuple[str, Tuple[int, int, int]]],
) -> List[Tuple[str, Tuple[int, int, int]]]:
    """Merges legend swatch items while preserving insertion order and removing duplicates."""
    seen = set()
    merged: List[Tuple[str, Tuple[int, int, int]]] = []
    for label, rgb in list(base_items) + list(extra_items):
        if label not in seen:
            seen.add(label)
            merged.append((label, rgb))
    return merged


def _build_all_heads_eval_tiles(
    model: torch.nn.Module,
    img_np: np.ndarray,
    device: torch.device,
    config: Optional[Dict[str, Any]],
    primary_branch: str,
    orig_shape: Tuple[int, int],
    patch_size: int,
    stride: Optional[int],
    batch_size: int,
    tile_width: int,
    cell_inst: Optional[np.ndarray] = None,
    cell_bin: Optional[np.ndarray] = None,
    precomputed_cell_cls: Optional[np.ndarray] = None,
) -> Tuple[List[Tuple[np.ndarray, str, bool]], List[Tuple[str, Tuple[int, int, int]]]]:
    """
    Runs any complementary decoder branches not evaluated in the primary pass (e.g., Cell + Flow +
    Phenotype heads during GLaS evaluation, or Gland head during MoNuSeg/TNBC/MoNuSAC evaluation)
    and returns formatted panel tiles + legend items so full panels show every prediction head.
    """
    extra_tiles: List[Tuple[np.ndarray, str, bool]] = []
    extra_legend: List[Tuple[str, Tuple[int, int, int]]] = []

    pheno_legend = [
        ("Epithelial", (230, 40, 40)),
        ("Lymphocyte", (30, 144, 255)),
        ("Neutrophil", (50, 205, 50)),
        ("Macrophage", (255, 215, 0)),
    ]

    # Render precomputed cell_class predictions when captured inside primary flow pass (MoNuSeg / TNBC)
    if precomputed_cell_cls is not None and cell_inst is not None:
        num_fg = max(1, precomputed_cell_cls.shape[0] - 1) if precomputed_cell_cls.shape[0] >= 5 else precomputed_cell_cls.shape[0]
        _, pheno_rgb, _ = assign_instance_classes_by_majority_vote(
            instances=cell_inst,
            cls_prob=precomputed_cell_cls,
            num_classes=num_fg,
            binary_mask=cell_bin,
        )
        raw_am = np.argmax(precomputed_cell_cls, axis=0)
        raw_stack = np.stack([(raw_am == (c + 1)).astype(np.uint8) for c in range(min(4, num_fg))], axis=0)
        raw_pheno_rgb = colorize_multiclass_mask(raw_stack)
        extra_tiles.append((pheno_rgb, "Pheno Head: Inst Vote", True))
        extra_tiles.append((raw_pheno_rgb, "Pheno Head: Pixel Argmax", True))
        extra_legend.extend(pheno_legend)

    missing_branch = "cell" if primary_branch == "glas" else "gland"
    try:
        aux_res = predict_whole_image_multitask(
            model=model,
            image_rgb=img_np,
            device=device,
            config=config,
            patch_size=patch_size,
            stride=stride,
            patch_batch_size=batch_size,
            branches=(missing_branch,),
            require_explicit_branch_keys=True,
        )
    except Exception:
        return extra_tiles, extra_legend

    if missing_branch == "cell":
        if "cell" in aux_res:
            c_res = aux_res["cell"]
            c_inst = c_res["instances"]
            c_n = int(c_inst.max()) if c_inst.size > 0 else 0
            c_ch = c_res["full_prob"].shape[0]
            if c_ch == 4:
                extra_tiles.append((c_res["colorized_4class"], "Cell Head: 4-Class Map", True))
            elif c_ch == 3:
                extra_tiles.append((colorize_3class_map(c_res["class_map"]), "Cell Head: 3-Class Map", True))
            extra_tiles.append((colorize_probability_map(c_res["probability"]), "Cell Head: Seg Prob Heatmap", False))
            extra_tiles.append((c_res["binary_mask"], "Cell Head: Binary Mask", True))
            extra_tiles.append((c_res["colorized_instances"], f"Cell Head: Instances (n={c_n})", True))
            extra_tiles.append((_render_labeled_instance_tile(c_inst, tile_width, orig_shape), f"Cell Head: Instances + IDs (n={c_n})", True))
            if "colorized_flow" in c_res:
                extra_tiles.append((c_res["colorized_flow"], "Cell Head: Flow (FG Masked)", False))
            if "colorized_flow_all" in c_res:
                extra_tiles.append((c_res["colorized_flow_all"], "Cell Head: Flow (All Pixels)", False))

        if "phenotype" in aux_res:
            p_res = aux_res["phenotype"]
            full_cls_p = p_res["full_prob"]
            raw_am = np.argmax(full_cls_p, axis=0)
            num_fg = max(1, full_cls_p.shape[0] - 1) if full_cls_p.shape[0] >= 5 else full_cls_p.shape[0]
            raw_stack = np.stack([(raw_am == (c + 1)).astype(np.uint8) for c in range(min(4, num_fg))], axis=0)
            raw_pheno_rgb = colorize_multiclass_mask(raw_stack)
            extra_tiles.append((p_res["colorized_classes"], "Pheno Head: Inst Vote", True))
            extra_tiles.append((raw_pheno_rgb, "Pheno Head: Pixel Argmax", True))
            extra_legend.extend(pheno_legend)

    elif missing_branch == "gland" and "gland" in aux_res:
        g_res = aux_res["gland"]
        g_inst = g_res["instances"]
        g_n = int(g_inst.max()) if g_inst.size > 0 else 0
        g_ch = g_res["full_prob"].shape[0]
        if g_ch == 4:
            extra_tiles.append((g_res["colorized_4class"], "Gland Head: 4-Class Map", True))
            extra_legend.extend([
                ("0: Bg", (0, 0, 0)),
                ("1: Interior", (46, 204, 113)),
                ("2: Boundary", (41, 128, 185)),
                ("3: Gap", (231, 76, 60)),
            ])
        elif g_ch == 3:
            extra_tiles.append((colorize_3class_map(g_res["class_map"]), "Gland Head: 3-Class Map", True))
            extra_legend.extend([
                ("0: Bg", (0, 0, 0)),
                ("1: Interior", (46, 204, 113)),
                ("2: Boundary", (41, 128, 185)),
            ])
        extra_tiles.append((colorize_probability_map(g_res["probability"]), "Gland Head: Seg Prob Heatmap", False))
        extra_tiles.append((g_res["binary_mask"], "Gland Head: Binary Mask", True))
        extra_tiles.append((g_res["colorized_instances"], f"Gland Head: Instances (n={g_n})", True))
        extra_tiles.append((_render_labeled_instance_tile(g_inst, tile_width, orig_shape), f"Gland Head: Instances + IDs (n={g_n})", True))

    return extra_tiles, extra_legend


def save_image_safe(path: Union[str, Path], img: np.ndarray) -> None:
    """
    Save an image safely to disk, creating parent directories if needed.
    Correctly handles RGB vs BGR (expects RGB for 3D arrays), uint16 for instance IDs,
    and uint8/bool for binary masks.
    """
    path = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arr = np.asarray(img)

    if arr.ndim == 2:
        if arr.dtype == bool or (arr.dtype == np.uint8 and arr.max() <= 1):
            cv2.imwrite(path, (arr.astype(np.uint8) * 255))
        elif np.issubdtype(arr.dtype, np.integer) and arr.max() > 255:
            cv2.imwrite(path, arr.astype(np.uint16))
        else:
            cv2.imwrite(path, arr.astype(np.uint8))
    elif arr.ndim == 3:
        if arr.shape[2] == 3:
            bgr = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2BGR)
            cv2.imwrite(path, bgr)
        elif arr.shape[2] == 4:
            bgra = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGBA2BGRA)
            cv2.imwrite(path, bgra)
        else:
            Image.fromarray(arr).save(path)


def evaluate_binary_dataset(
    model: torch.nn.Module,
    dataset_name: str,
    device: torch.device,
    config: Optional[Dict[str, Any]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    patch_size: int = 512,
    stride: Optional[int] = None,
    batch_size: int = 4,
    save_dir: Optional[Union[str, Path]] = None,
    save_visuals: bool = True,
    task_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluates a binary segmentation model on a full-size dataset using
    sliding-window patch inference and unweighted uniform accumulation per-pixel average stitching.
    Reports per-image metrics and saves task-specific predictions to disk.
    """
    ds = normalize_dataset_name(dataset_name)
    samples = discover_test_dataset(ds, data_dir=data_dir)
    task_key = task_name or ds

    if save_dir is None:
        save_dir = Path("eval_results/binary") / ds
    save_path = Path(save_dir)
    pred_dir = save_path / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{ds.upper()}] Starting Binary Evaluation on {len(samples)} test images...")
    print(f"[{ds.upper()}] Predictions & reports will be saved to: {save_path.resolve()}\n")
    model.eval()

    sample_results = []
    with torch.no_grad():
        for idx, sample in enumerate(samples, start=1):
            img_np, gt_raw, meta = load_test_sample(sample)
            patches, coords, orig_shape, padded_shape = patchify_image(
                img_np, patch_size=patch_size, stride=stride
            )

            prob_patches = []
            for i in range(0, len(patches), batch_size):
                chunk = patches[i : i + batch_size].to(device)
                try:
                    raw_out = model(chunk, task=task_key)
                except TypeError:
                    raw_out = model(chunk)

                seg, _ = extract_model_outputs(raw_out, task=task_key)
                if seg.ndim == 3:
                    seg = seg.unsqueeze(1)
                if seg.shape[-2:] != chunk.shape[-2:]:
                    seg = F.interpolate(seg, size=chunk.shape[-2:], mode="bilinear", align_corners=False)

                if seg.shape[1] > 1:
                    probs = F.softmax(seg, dim=1)[:, 1:].sum(dim=1, keepdim=True).cpu().numpy()[:, 0]
                else:
                    probs = torch.sigmoid(seg).cpu().numpy()[:, 0]
                prob_patches.extend(probs)

            # Stitch full-size probability map using unweighted per-pixel averaging
            full_prob = stitch_probability_map(prob_patches, coords, orig_shape, padded_shape)
            min_inst_size = resolve_min_instance_size(ds, config=config)
            pred_bin = (full_prob > 0.5).astype(np.uint8)
            pred_bin = remove_small_specs(pred_bin, min_size=min_inst_size)
            pred_inst = binary_to_instances(pred_bin, min_size=min_inst_size)

            metrics = compute_binary_metrics(
                pred_binary=pred_bin,
                gt_binary=meta["gt_binary"],
                pred_instance=pred_inst,
                gt_instance=meta["gt_instance"],
            )
            gt_count = int(meta["gt_instance"].max()) if meta["gt_instance"].size > 0 else 0
            pred_count = int(pred_inst.max()) if pred_inst.size > 0 else 0
            sem_stats = _compute_semantic_class_metrics(
                meta["gt_binary"] > 0,
                pred_bin > 0,
                class_names=("Background", "Foreground"),
            )
            for st in sem_stats:
                cname = st["name"].lower()
                metrics[f"class_{cname}_dice"] = st["dice"]
                metrics[f"class_{cname}_iou"] = st["iou"]
            metrics["gt_instance_count"] = gt_count
            metrics["pred_instance_count"] = pred_count
            metrics["id"] = meta["id"]
            sample_results.append(metrics)

            # Save predictions & visual outputs based on binary training task
            if save_visuals:
                pred_inst_clean = colorize_instance_mask(pred_inst)
                pred_inst_numbered = overlay_instance_labels(pred_inst)
                save_image_safe(pred_dir / f"{meta['id']}_pred_binary.png", pred_bin * 255)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances.png", pred_inst_clean)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances_numbered.png", pred_inst_numbered)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances_raw.png", pred_inst.astype(np.uint16))
                prob_rgb = colorize_probability_map(full_prob)
                save_image_safe(pred_dir / f"{meta['id']}_prob_map.png", prob_rgb)

                overlay = create_tp_fp_fn_overlay(img_np, meta["gt_binary"], pred_bin)
                save_image_safe(pred_dir / f"{meta['id']}_overlay.png", overlay)
                overlay_crop = overlay[-orig_shape[0]:, :orig_shape[1]] if overlay.shape[0] != orig_shape[0] else overlay
                gt_inst_rgb = colorize_instance_mask(meta["gt_instance"])
                pred_inst_tile = _render_labeled_instance_tile(pred_inst, tile_width=380, orig_shape=orig_shape)
                contour_rgb = _draw_instance_contours(img_np, pred_inst, color=(0, 255, 255))

                per_cls_line = "Per-Class -> " + " | ".join(
                    f"{s['name']}: D={s['dice']:.4f} / IoU={s['iou']:.4f}" for s in sem_stats
                ) + f" | Instances: GT={gt_count}, Pred={pred_count}"
                metrics_line = (
                    f"Approach: Binary | Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                    f"AJI: {metrics['AJI']:.4f} | Binary_PQ: {metrics['Binary_PQ']:.4f} | Class_PQ: {metrics['Class_PQ']:.4f}"
                )
                primary_branch = "glas" if task_key in ("glas", "gland") else "cell"
                extra_tiles, extra_legend = _build_all_heads_eval_tiles(
                    model=model, img_np=img_np, device=device, config=config,
                    primary_branch=primary_branch, orig_shape=orig_shape,
                    patch_size=patch_size, stride=stride, batch_size=batch_size, tile_width=380,
                )
                base_tiles = [
                    (img_np, "Original Image", False),
                    (meta["gt_binary"], "GT Binary Mask", True),
                    (gt_inst_rgb, f"GT Instances (n={gt_count})", True),
                    (overlay_crop, "Error: TP / FP / FN", False),
                    (prob_rgb, "Pred Prob Heatmap", False),
                    (pred_bin, "Pred Binary Mask", True),
                    (pred_inst_clean, f"Pred Instances (n={pred_count})", True),
                    (pred_inst_tile, f"Pred Instances + IDs (n={pred_count})", True),
                    (contour_rgb, "Pred Contours on Image", False),
                ] + extra_tiles
                base_legend = _merge_legend_items([
                    ("TP: Hit", (0, 255, 0)),
                    ("FP: False Alarm", (255, 0, 0)),
                    ("FN: Missed", (255, 220, 0)),
                    ("Pred Contour", (0, 255, 255)),
                ], extra_legend)
                panel = create_unified_evaluation_panel(
                    image_name=meta["id"],
                    dataset_name=ds,
                    orig_shape=orig_shape,
                    tiles=base_tiles,
                    header_lines=[metrics_line, per_cls_line],
                    legend_items=base_legend,
                    cols=4,
                )
                save_image_safe(pred_dir / f"{meta['id']}_panel.png", panel)

            print(
                f"  [{idx:3d}/{len(samples)}] {meta['id']} ({orig_shape[0]}x{orig_shape[1]}) "
                f"-> Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                f"AJI: {metrics['AJI']:.4f} | Binary_PQ: {metrics['Binary_PQ']:.4f} | Class_PQ: {metrics['Class_PQ']:.4f}"
            )

    mean_bpq = float(np.mean([r["Binary_PQ"] for r in sample_results])) if sample_results else 0.0
    summary = {
        "dataset": ds,
        "num_samples": len(sample_results),
        "mean_dice": float(np.mean([r["Dice"] for r in sample_results])) if sample_results else 0.0,
        "mean_iou": float(np.mean([r["IoU"] for r in sample_results])) if sample_results else 0.0,
        "mean_aji": float(np.mean([r["AJI"] for r in sample_results])) if sample_results else 0.0,
        "mean_binary_pq": mean_bpq,
        "mean_class_pq": mean_bpq,
        "mean_pq": mean_bpq,
    }

    if sample_results:
        df = pd.DataFrame(sample_results)
        df.to_csv(save_path / "sample_metrics.csv", index=False)
        pd.DataFrame([summary]).to_csv(save_path / "summary_metrics.csv", index=False)

    print(f"\n[{ds.upper()}] Evaluation Complete ({summary['num_samples']} samples):")
    print(
        f"  Dice: {summary['mean_dice']:.4f} | IoU: {summary['mean_iou']:.4f} | "
        f"AJI: {summary['mean_aji']:.4f} | Binary_PQ: {summary['mean_binary_pq']:.4f} | Class_PQ: {summary['mean_class_pq']:.4f}"
    )
    print(f"  All prediction images saved to: {pred_dir.resolve()}\n")
    return {"samples": sample_results, "summary": summary}


DEFAULT_3CLASS_PALETTE = [
    [0, 0, 0],         # 0: Background (Black)
    [46, 204, 113],    # 1: Interior Core (Emerald Green)
    [241, 196, 15],    # 2: Touching Boundary (Sun Yellow)
]


def colorize_3class_map(class3_map: np.ndarray) -> np.ndarray:
    """Colorizes a 3-class segmentation map [3, H, W] or [H, W] into RGB."""
    if class3_map.ndim == 3 and class3_map.shape[0] == 3:
        class3_map = np.argmax(class3_map, axis=0)
    h, w = class3_map.shape[-2:]
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for c_idx, color in enumerate(DEFAULT_3CLASS_PALETTE):
        rgb[class3_map == c_idx] = color
    return rgb


def j3_reconstruct_instances(
    probs_or_logits: Union[np.ndarray, torch.Tensor],
    min_size: int = 10,
    is_gland: bool = False,
) -> np.ndarray:
    """
    Instance reconstruction for 3-Class J outputs:
      0: Background, 1: Interior Core, 2: Touching Boundary
    1. Seed instances from interior connected components (class 1).
    2. Touching boundary pixels (class 2) are assigned to the nearest interior seed via EDT.
    """
    import scipy.special
    from scipy.ndimage import distance_transform_edt

    if isinstance(probs_or_logits, torch.Tensor):
        probs = probs_or_logits.detach().cpu().numpy()
    else:
        probs = np.asarray(probs_or_logits, dtype=np.float32)

    if probs.ndim == 4:
        probs = probs[0]
    if probs.ndim == 3 and probs.shape[-1] == 3 and probs.shape[0] != 3:
        probs = np.transpose(probs, (2, 0, 1))

    if probs.ndim == 3 and probs.shape[0] == 3:
        p_min = float(probs.min())
        p_max = float(probs.max())
        if p_min < -1e-4 or p_max > 1.0 + 1e-4 or not np.allclose(np.sum(probs, axis=0), 1.0, atol=0.05):
            probs = scipy.special.softmax(probs, axis=0)
        map_h = np.argmax(probs, axis=0)
    elif probs.ndim == 2:
        map_h = probs.astype(np.int64).copy()
    else:
        raise ValueError(f"Expected 3-channel [3, H, W] or discrete map [H, W], got {probs.shape}")

    interior = (map_h == 1).astype(np.uint8)
    num_labels, labels = cv2.connectedComponents(interior)
    inst_mask = np.zeros_like(labels, dtype=np.int32)
    next_id = 1

    if num_labels > 1:
        unique_ids, counts = np.unique(labels, return_counts=True)
        for uid, count in zip(unique_ids, counts):
            if uid == 0:
                continue
            if count >= min_size:
                inst_mask[labels == uid] = next_id
                next_id += 1

    if next_id == 1:
        touching_seed = (map_h == 2).astype(np.uint8)
        fg_candidate = interior | touching_seed
        n_c, l_c = cv2.connectedComponents(fg_candidate)
        if n_c > 1:
            u_c, c_c = np.unique(l_c, return_counts=True)
            for uid, count in zip(u_c, c_c):
                if uid == 0:
                    continue
                if count >= min_size:
                    inst_mask[l_c == uid] = next_id
                    next_id += 1

    touching = (map_h == 2)
    if np.any(touching):
        has_labels = (inst_mask > 0)
        if np.any(has_labels):
            dists, (nearest_y, nearest_x) = distance_transform_edt(~has_labels, return_indices=True)
            close_touching = touching & (dists <= 10.0)
            inst_mask[close_touching] = inst_mask[nearest_y[close_touching], nearest_x[close_touching]]

    return inst_mask


def evaluate_3class_j_dataset(
    model: torch.nn.Module,
    dataset_name: str,
    device: torch.device,
    config: Optional[Dict[str, Any]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    patch_size: int = 512,
    stride: Optional[int] = None,
    batch_size: int = 4,
    save_dir: Optional[Union[str, Path]] = None,
    save_visuals: bool = True,
    task_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluates a 3-Class J-regularization model on a full-size dataset using
    sliding-window patch inference, unweighted uniform accumulation, and J3 reconstruction.
    """
    ds = normalize_dataset_name(dataset_name)
    samples = discover_test_dataset(ds, data_dir=data_dir)
    task_key = task_name or ds

    if save_dir is None:
        save_dir = Path("eval_results/3class_j") / ds
    save_path = Path(save_dir)
    pred_dir = save_path / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{ds.upper()}] Starting 3-Class J Evaluation on {len(samples)} test images...")
    print(f"[{ds.upper()}] Predictions & reports will be saved to: {save_path.resolve()}\n")
    model.eval()

    sample_results = []
    with torch.no_grad():
        for idx, sample in enumerate(samples, start=1):
            img_np, gt_raw, meta = load_test_sample(sample)
            patches, coords, orig_shape, padded_shape = patchify_image(
                img_np, patch_size=patch_size, stride=stride
            )

            prob_patches = []
            for i in range(0, len(patches), batch_size):
                chunk = patches[i : i + batch_size].to(device)
                try:
                    raw_out = model(chunk, task=task_key)
                except TypeError:
                    raw_out = model(chunk)

                seg, _ = extract_model_outputs(raw_out, task=task_key)
                if seg.shape[-2:] != chunk.shape[-2:]:
                    seg = F.interpolate(seg, size=chunk.shape[-2:], mode="bilinear", align_corners=False)

                if seg.shape[1] >= 3:
                    probs = F.softmax(seg[:, :3], dim=1).cpu().numpy()
                else:
                    p1 = torch.sigmoid(seg[:, :1]).cpu().numpy()
                    probs = np.concatenate([1.0 - p1, p1, np.zeros_like(p1)], axis=1)
                prob_patches.extend(probs)

            full_probs = stitch_multiclass_probability_map(prob_patches, coords, orig_shape, padded_shape)
            is_gland = (ds == "glas")
            min_inst_size = resolve_min_instance_size(ds, config=config)
            pred_inst = j3_reconstruct_instances(full_probs, min_size=min_inst_size, is_gland=is_gland)
            pred_inst = filter_small_instances(pred_inst, min_size=min_inst_size)
            pred_bin = (pred_inst > 0).astype(np.uint8)
            # Keep raw softmax argmax so boundary predictions outside post-processed instances stay visible
            discrete_3class = np.argmax(full_probs, axis=0)

            metrics = compute_binary_metrics(
                pred_binary=pred_bin,
                gt_binary=meta["gt_binary"],
                pred_instance=pred_inst,
                gt_instance=meta["gt_instance"],
            )
            use_full_bdry = bool(config.get("dataset", {}).get("glas_use_full_boundary", is_gland)) if config else is_gland
            bdry_th = int(config.get("dataset", {}).get("glas_boundary_thickness", 2)) if (is_gland and config) else (2 if is_gland else 1)
            gt_3class = _compute_gt_j_target(
                meta["gt_instance"],
                num_classes=3,
                is_gland=is_gland,
                use_full_boundary=use_full_bdry,
                boundary_thickness=bdry_th,
            )
            j3_names = ("Background", "Interior", "Boundary")
            sem_stats = _compute_semantic_class_metrics(gt_3class, discrete_3class, class_names=j3_names)
            for st in sem_stats:
                cname = st["name"].lower()
                metrics[f"class_{cname}_dice"] = st["dice"]
                metrics[f"class_{cname}_iou"] = st["iou"]
            gt_count = int(meta["gt_instance"].max()) if meta["gt_instance"].size > 0 else 0
            pred_count = int(pred_inst.max()) if pred_inst.size > 0 else 0
            metrics["gt_instance_count"] = gt_count
            metrics["pred_instance_count"] = pred_count
            metrics["id"] = meta["id"]
            sample_results.append(metrics)

            if save_visuals:
                gt_3c_rgb = colorize_3class_map(gt_3class)
                pred_3c_rgb = colorize_3class_map(discrete_3class)
                pred_inst_clean = colorize_instance_mask(pred_inst)
                pred_inst_numbered = overlay_instance_labels(pred_inst)
                pred_inst_tile = _render_labeled_instance_tile(pred_inst, tile_width=340, orig_shape=orig_shape)
                save_image_safe(pred_dir / f"{meta['id']}_3class_map.png", pred_3c_rgb)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances.png", pred_inst_clean)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances_numbered.png", pred_inst_numbered)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances_raw.png", pred_inst.astype(np.uint16))
                save_image_safe(pred_dir / f"{meta['id']}_pred_binary.png", pred_bin * 255)

                overlay = create_tp_fp_fn_overlay(img_np, meta["gt_binary"], pred_bin)
                save_image_safe(pred_dir / f"{meta['id']}_overlay.png", overlay)
                overlay_crop = overlay[-orig_shape[0]:, :orig_shape[1]] if overlay.shape[0] != orig_shape[0] else overlay

                metrics_line = (
                    f"Approach: 3-Class J | Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                    f"AJI: {metrics['AJI']:.4f} | Binary_PQ: {metrics['Binary_PQ']:.4f} | Class_PQ: {metrics['Class_PQ']:.4f}"
                )
                per_cls_line = "Per-Class -> " + " | ".join(
                    f"{s['name']}: D={s['dice']:.4f}/I={s['iou']:.4f}" for s in sem_stats
                ) + f" | Instances: GT={gt_count}, Pred={pred_count}"

                ch0_rgb = colorize_probability_map(full_probs[0])
                ch1_rgb = colorize_probability_map(full_probs[1])
                ch2_rgb = colorize_probability_map(full_probs[2] if full_probs.shape[0] > 2 else np.zeros_like(full_probs[0]))

                primary_branch = "glas" if task_key in ("glas", "gland") else "cell"
                extra_tiles, extra_legend = _build_all_heads_eval_tiles(
                    model=model, img_np=img_np, device=device, config=config,
                    primary_branch=primary_branch, orig_shape=orig_shape,
                    patch_size=patch_size, stride=stride, batch_size=batch_size, tile_width=340,
                )
                j3_tiles = [
                    (img_np, "Original Image", False),
                    (meta["gt_binary"], "GT Binary Mask", True),
                    (gt_3c_rgb, "GT 3-Class Map", True),
                    (colorize_instance_mask(meta["gt_instance"]), f"GT Instances (n={gt_count})", True),
                    (overlay_crop, "Error: TP / FP / FN", False),
                    (ch0_rgb, f"Prob Ch0: BG (D={sem_stats[0]['dice']:.3f})", False),
                    (ch1_rgb, f"Prob Ch1: Int (D={sem_stats[1]['dice']:.3f})", False),
                    (ch2_rgb, f"Prob Ch2: Bdry (D={sem_stats[2]['dice']:.3f})", False),
                    (pred_3c_rgb, "Pred 3-Class Map", True),
                    (pred_inst_clean, f"Pred Instances (n={pred_count})", True),
                    (pred_inst_tile, f"Pred Instances + IDs (n={pred_count})", True),
                ] + extra_tiles
                j3_legend = _merge_legend_items([
                    ("TP: Hit", (0, 255, 0)),
                    ("FP: False Alarm", (255, 0, 0)),
                    ("FN: Missed", (255, 220, 0)),
                    ("0: Bg", tuple(DEFAULT_3CLASS_PALETTE[0])),
                    ("1: Interior", tuple(DEFAULT_3CLASS_PALETTE[1])),
                    ("2: Boundary", tuple(DEFAULT_3CLASS_PALETTE[2])),
                ], extra_legend)
                panel = create_unified_evaluation_panel(
                    image_name=meta["id"],
                    dataset_name=ds,
                    orig_shape=orig_shape,
                    tiles=j3_tiles,
                    header_lines=[metrics_line, per_cls_line],
                    legend_items=j3_legend,
                    cols=5,
                    tile_width=340,
                )
                save_image_safe(pred_dir / f"{meta['id']}_panel.png", panel)

            print(
                f"  [{idx:3d}/{len(samples)}] {meta['id']} ({orig_shape[0]}x{orig_shape[1]}) "
                f"-> Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                f"AJI: {metrics['AJI']:.4f} | Binary_PQ: {metrics['Binary_PQ']:.4f} | Class_PQ: {metrics['Class_PQ']:.4f}"
            )

    mean_bpq = float(np.mean([r["Binary_PQ"] for r in sample_results])) if sample_results else 0.0
    summary = {
        "dataset": ds,
        "num_samples": len(sample_results),
        "mean_dice": float(np.mean([r["Dice"] for r in sample_results])) if sample_results else 0.0,
        "mean_iou": float(np.mean([r["IoU"] for r in sample_results])) if sample_results else 0.0,
        "mean_aji": float(np.mean([r["AJI"] for r in sample_results])) if sample_results else 0.0,
        "mean_binary_pq": mean_bpq,
        "mean_class_pq": mean_bpq,
        "mean_pq": mean_bpq,
    }

    if sample_results:
        df = pd.DataFrame(sample_results)
        df.to_csv(save_path / "sample_metrics.csv", index=False)
        pd.DataFrame([summary]).to_csv(save_path / "summary_metrics.csv", index=False)

    print(f"\n[{ds.upper()}] 3-Class J Evaluation Complete ({summary['num_samples']} samples):")
    print(
        f"  Dice: {summary['mean_dice']:.4f} | IoU: {summary['mean_iou']:.4f} | "
        f"AJI: {summary['mean_aji']:.4f} | Binary_PQ: {summary['mean_binary_pq']:.4f} | Class_PQ: {summary['mean_class_pq']:.4f}"
    )
    print(f"  All prediction images saved to: {pred_dir.resolve()}\n")
    return {"samples": sample_results, "summary": summary}


def evaluate_4class_j_dataset(
    model: torch.nn.Module,
    dataset_name: str,
    device: torch.device,
    config: Optional[Dict[str, Any]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    patch_size: int = 512,
    stride: Optional[int] = None,
    batch_size: int = 4,
    save_dir: Optional[Union[str, Path]] = None,
    save_visuals: bool = True,
    task_name: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluates a 4-Class J-regularization model on a full-size dataset using
    sliding-window patch inference, unweighted uniform accumulation, and J4 reconstruction.
    Reports per-image metrics and saves discrete 4-class maps, instances, binary masks, and overlays.
    """
    ds = normalize_dataset_name(dataset_name)
    samples = discover_test_dataset(ds, data_dir=data_dir)
    task_key = task_name or ds

    if save_dir is None:
        save_dir = Path("eval_results/4class_j") / ds
    save_path = Path(save_dir)
    pred_dir = save_path / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{ds.upper()}] Starting 4-Class J Evaluation on {len(samples)} test images...")
    print(f"[{ds.upper()}] Predictions & reports will be saved to: {save_path.resolve()}\n")
    model.eval()

    sample_results = []
    with torch.no_grad():
        for idx, sample in enumerate(samples, start=1):
            img_np, gt_raw, meta = load_test_sample(sample)
            patches, coords, orig_shape, padded_shape = patchify_image(
                img_np, patch_size=patch_size, stride=stride
            )

            prob_patches = []
            for i in range(0, len(patches), batch_size):
                chunk = patches[i : i + batch_size].to(device)
                try:
                    raw_out = model(chunk, task=task_key)
                except TypeError:
                    raw_out = model(chunk)

                seg, _ = extract_model_outputs(raw_out, task=task_key)
                if seg.shape[-2:] != chunk.shape[-2:]:
                    seg = F.interpolate(seg, size=chunk.shape[-2:], mode="bilinear", align_corners=False)

                if seg.shape[1] > 1:
                    probs = F.softmax(seg, dim=1).cpu().numpy()
                else:
                    # Fallback single channel
                    p1 = torch.sigmoid(seg).cpu().numpy()
                    probs = np.concatenate([1.0 - p1, p1, np.zeros_like(p1), np.zeros_like(p1)], axis=1)
                prob_patches.extend(probs)

            # Stitch 4-class probabilities using unweighted per-pixel averaging
            full_probs = stitch_multiclass_probability_map(prob_patches, coords, orig_shape, padded_shape)
            is_gland = (ds == "glas")
            min_inst_size = resolve_min_instance_size(ds, config=config)
            pred_inst = j4_reconstruct_instances(full_probs, min_size=min_inst_size, is_gland=is_gland)
            pred_inst = filter_small_instances(pred_inst, min_size=min_inst_size)
            pred_bin = (pred_inst > 0).astype(np.uint8)
            # Class 3 (Gap) lives in background between instances (excluded from pred_bin by j4_reconstruct_instances),
            # so preserve raw softmax argmax instead of zeroing pred_bin == 0 pixels.
            discrete_4class = np.argmax(full_probs, axis=0)

            metrics = compute_binary_metrics(
                pred_binary=pred_bin,
                gt_binary=meta["gt_binary"],
                pred_instance=pred_inst,
                gt_instance=meta["gt_instance"],
            )
            use_full_bdry = bool(config.get("dataset", {}).get("glas_use_full_boundary", is_gland)) if config else is_gland
            bdry_th = int(config.get("dataset", {}).get("glas_boundary_thickness", 2)) if (is_gland and config) else (2 if is_gland else 1)
            gt_4class = _compute_gt_j_target(
                meta["gt_instance"],
                num_classes=4,
                is_gland=is_gland,
                use_full_boundary=use_full_bdry,
                boundary_thickness=bdry_th,
            )
            j4_names = ("Background", "Interior", "Boundary", "Gap")
            sem_stats = _compute_semantic_class_metrics(gt_4class, discrete_4class, class_names=j4_names)
            for st in sem_stats:
                cname = st["name"].lower()
                metrics[f"class_{cname}_dice"] = st["dice"]
                metrics[f"class_{cname}_iou"] = st["iou"]
            gt_count = int(meta["gt_instance"].max()) if meta["gt_instance"].size > 0 else 0
            pred_count = int(pred_inst.max()) if pred_inst.size > 0 else 0
            metrics["gt_instance_count"] = gt_count
            metrics["pred_instance_count"] = pred_count
            metrics["id"] = meta["id"]
            sample_results.append(metrics)

            if save_visuals:
                gt_4c_rgb = colorize_4class_map(gt_4class)
                pred_4c_rgb = colorize_4class_map(discrete_4class)
                gt_inst_rgb = colorize_instance_mask(meta["gt_instance"])
                pred_inst_clean = colorize_instance_mask(pred_inst)
                pred_inst_numbered = overlay_instance_labels(pred_inst)
                pred_inst_tile = _render_labeled_instance_tile(pred_inst, tile_width=380, orig_shape=orig_shape)

                save_image_safe(pred_dir / f"{meta['id']}_4class_map.png", pred_4c_rgb)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances.png", pred_inst_clean)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances_numbered.png", pred_inst_numbered)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances_raw.png", pred_inst.astype(np.uint16))
                save_image_safe(pred_dir / f"{meta['id']}_pred_binary.png", pred_bin * 255)

                ch_panel = visualize_4channel_probabilities(full_probs)
                if full_probs.shape[0] >= 4:
                    save_image_safe(pred_dir / f"{meta['id']}_4channel_panel.png", ch_panel["four_channel_panel"])

                overlay = create_tp_fp_fn_overlay(img_np, meta["gt_binary"], pred_bin)
                save_image_safe(pred_dir / f"{meta['id']}_overlay.png", overlay)
                overlay_crop = overlay[-orig_shape[0]:, :orig_shape[1]] if overlay.shape[0] != orig_shape[0] else overlay

                metrics_line = (
                    f"Approach: 4-Class J | Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                    f"AJI: {metrics['AJI']:.4f} | Binary_PQ: {metrics['Binary_PQ']:.4f} | Class_PQ: {metrics['Class_PQ']:.4f}"
                )
                per_cls_line = "Per-Class -> " + " | ".join(
                    f"{s['name']}: D={s['dice']:.4f}/I={s['iou']:.4f}" for s in sem_stats
                ) + f" | Instances: GT={gt_count}, Pred={pred_count}"

                primary_branch = "glas" if task_key in ("glas", "gland") else "cell"
                extra_tiles, extra_legend = _build_all_heads_eval_tiles(
                    model=model, img_np=img_np, device=device, config=config,
                    primary_branch=primary_branch, orig_shape=orig_shape,
                    patch_size=patch_size, stride=stride, batch_size=batch_size, tile_width=380,
                )
                j4_tiles = [
                    (img_np, "Original Image", False),
                    (meta["gt_binary"], "GT Binary Mask", True),
                    (gt_4c_rgb, "GT 4-Class Map", True),
                    (gt_inst_rgb, f"GT Instances (n={gt_count})", True),
                    (overlay_crop, "Error: TP / FP / FN", False),
                    (pred_bin, "Pred Binary Mask", True),
                    (pred_4c_rgb, "Pred 4-Class Map", True),
                    (pred_inst_clean, f"Pred Instances (n={pred_count})", True),
                    (pred_inst_tile, f"Pred Instances + IDs (n={pred_count})", True),
                    (ch_panel["background"], f"Ch0: Bg (D={sem_stats[0]['dice']:.3f}, I={sem_stats[0]['iou']:.3f})", False),
                    (ch_panel["interior"], f"Ch1: Int (D={sem_stats[1]['dice']:.3f}, I={sem_stats[1]['iou']:.3f})", False),
                    (ch_panel["touching"], f"Ch2: Bdry (D={sem_stats[2]['dice']:.3f}, I={sem_stats[2]['iou']:.3f})", False),
                    (ch_panel["gap"], f"Ch3: Gap (D={sem_stats[3]['dice']:.3f}, I={sem_stats[3]['iou']:.3f})", False),
                ] + extra_tiles
                j4_legend = _merge_legend_items([
                    ("TP: Hit", (0, 255, 0)),
                    ("FP: False Alarm", (255, 0, 0)),
                    ("FN: Missed", (255, 220, 0)),
                    ("0: Bg", (0, 0, 0)),
                    ("1: Interior", (46, 204, 113)),
                    ("2: Boundary", (41, 128, 185)),
                    ("3: Gap", (231, 76, 60)),
                ], extra_legend)
                panel = create_unified_evaluation_panel(
                    image_name=meta["id"],
                    dataset_name=ds,
                    orig_shape=orig_shape,
                    tiles=j4_tiles,
                    header_lines=[metrics_line, per_cls_line],
                    legend_items=j4_legend,
                    cols=4,
                )
                save_image_safe(pred_dir / f"{meta['id']}_panel.png", panel)

            print(
                f"  [{idx:3d}/{len(samples)}] {meta['id']} ({orig_shape[0]}x{orig_shape[1]}) "
                f"-> Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                f"AJI: {metrics['AJI']:.4f} | Binary_PQ: {metrics['Binary_PQ']:.4f} | Class_PQ: {metrics['Class_PQ']:.4f}"
            )

    mean_bpq = float(np.mean([r["Binary_PQ"] for r in sample_results])) if sample_results else 0.0
    summary = {
        "dataset": ds,
        "num_samples": len(sample_results),
        "mean_dice": float(np.mean([r["Dice"] for r in sample_results])) if sample_results else 0.0,
        "mean_iou": float(np.mean([r["IoU"] for r in sample_results])) if sample_results else 0.0,
        "mean_aji": float(np.mean([r["AJI"] for r in sample_results])) if sample_results else 0.0,
        "mean_binary_pq": mean_bpq,
        "mean_class_pq": mean_bpq,
        "mean_pq": mean_bpq,
    }

    if sample_results:
        df = pd.DataFrame(sample_results)
        df.to_csv(save_path / "sample_metrics.csv", index=False)
        pd.DataFrame([summary]).to_csv(save_path / "summary_metrics.csv", index=False)

    print(f"\n[{ds.upper()}] 4-Class J Evaluation Complete ({summary['num_samples']} samples):")
    print(
        f"  Dice: {summary['mean_dice']:.4f} | IoU: {summary['mean_iou']:.4f} | "
        f"AJI: {summary['mean_aji']:.4f} | Binary_PQ: {summary['mean_binary_pq']:.4f} | Class_PQ: {summary['mean_class_pq']:.4f}"
    )
    print(f"  All prediction images saved to: {pred_dir.resolve()}\n")
    return {"samples": sample_results, "summary": summary}


def evaluate_flow_dataset(
    model: torch.nn.Module,
    dataset_name: str,
    device: torch.device,
    config: Optional[Dict[str, Any]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    patch_size: int = 512,
    stride: Optional[int] = None,
    batch_size: int = 4,
    save_dir: Optional[Union[str, Path]] = None,
    save_visuals: bool = True,
    task_name: Optional[str] = None,
    flow_method: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluates a flow (HV gradient flow regression) model on a full-size dataset using
    sliding-window patch inference, unweighted uniform accumulation, and flow watershed.
    Reports per-image metrics and saves vector flow fields, separated instances, and overlays.
    """
    ds = normalize_dataset_name(dataset_name)
    samples = discover_test_dataset(ds, data_dir=data_dir)
    task_key = task_name or ds

    if save_dir is None:
        save_dir = Path("eval_results/flow") / ds
    save_path = Path(save_dir)
    pred_dir = save_path / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{ds.upper()}] Starting Flow Evaluation on {len(samples)} test images...")
    print(f"[{ds.upper()}] Predictions & reports will be saved to: {save_path.resolve()}\n")
    model.eval()

    sample_results = []
    with torch.no_grad():
        for idx, sample in enumerate(samples, start=1):
            img_np, gt_raw, meta = load_test_sample(sample)
            patches, coords, orig_shape, padded_shape = patchify_image(
                img_np, patch_size=patch_size, stride=stride
            )

            prob_patches = []
            flow_patches = []
            cls_patches = []

            for i in range(0, len(patches), batch_size):
                chunk = patches[i : i + batch_size].to(device)
                try:
                    raw_out = model(chunk, task=task_key)
                except TypeError:
                    raw_out = model(chunk)

                seg, cls_, flow = extract_model_outputs(raw_out, task=task_key, return_flow=True)
                if cls_ is None and isinstance(raw_out, dict):
                    cls_ = _get_first(raw_out, ["cell_class", "monusac_class", "classification"])
                if seg.ndim == 3:
                    seg = seg.unsqueeze(1)
                if seg.shape[-2:] != chunk.shape[-2:]:
                    seg = F.interpolate(seg, size=chunk.shape[-2:], mode="bilinear", align_corners=False)

                if seg.shape[1] > 1:
                    probs = F.softmax(seg, dim=1)[:, 1:].sum(dim=1, keepdim=True).cpu().numpy()[:, 0]
                else:
                    probs = torch.sigmoid(seg).cpu().numpy()[:, 0]
                prob_patches.extend(probs)

                if flow is not None:
                    if flow.shape[-2:] != chunk.shape[-2:]:
                        flow = F.interpolate(flow, size=chunk.shape[-2:], mode="bilinear", align_corners=False)
                    flow_patches.extend(flow.cpu().numpy())
                else:
                    flow_patches.extend(np.zeros((chunk.shape[0], 2, chunk.shape[2], chunk.shape[3]), dtype=np.float32))

                if save_visuals and cls_ is not None:
                    if cls_.shape[-2:] != chunk.shape[-2:]:
                        cls_ = F.interpolate(cls_, size=chunk.shape[-2:], mode="bilinear", align_corners=False)
                    cls_patches.extend(F.softmax(cls_, dim=1).cpu().numpy())

            # Stitch probability and flow map using unweighted per-pixel averaging
            full_prob = stitch_probability_map(prob_patches, coords, orig_shape, padded_shape)
            full_flow = stitch_flow_map(flow_patches, coords, orig_shape, padded_shape)

            min_inst_size = resolve_min_instance_size(ds, config=config)

            # 1. Binarize probability map and remove small specs too small to be a nucleus
            pred_bin = (full_prob > 0.5).astype(np.uint8)
            pred_bin = remove_small_specs(pred_bin, min_size=min_inst_size)

            # 2. First remove the flow prediction from the background of the clean binary map
            clean_flow = full_flow.copy()
            clean_flow[:, pred_bin == 0] = 0.0

            # 3. Use clean flow for instance segmentation
            active_flow_method = (
                flow_method
                or (config.get("test", {}).get("flow_method") if config else None)
                or "flow_cut"
            )
            pred_inst = flow_to_instances(pred_bin, clean_flow, min_size=min_inst_size, method=active_flow_method)
            pred_inst[pred_bin == 0] = 0
            pred_inst = filter_small_instances(pred_inst, min_size=min_inst_size)
            pred_bin = (pred_inst > 0).astype(np.uint8)

            metrics = compute_binary_metrics(
                pred_binary=pred_bin,
                gt_binary=meta["gt_binary"],
                pred_instance=pred_inst,
                gt_instance=meta["gt_instance"],
            )
            gt_count = int(meta["gt_instance"].max()) if meta["gt_instance"].size > 0 else 0
            pred_count = int(pred_inst.max()) if pred_inst.size > 0 else 0
            sem_stats = _compute_semantic_class_metrics(
                meta["gt_binary"] > 0,
                pred_bin > 0,
                class_names=("Background", "Foreground"),
            )
            for st in sem_stats:
                cname = st["name"].lower()
                metrics[f"class_{cname}_dice"] = st["dice"]
                metrics[f"class_{cname}_iou"] = st["iou"]
            metrics["gt_instance_count"] = gt_count
            metrics["pred_instance_count"] = pred_count
            metrics["id"] = meta["id"]
            sample_results.append(metrics)

            if save_visuals:
                flow_fg_rgb = colorize_flow_field(clean_flow, bg_mask=(pred_bin == 0))
                flow_all_rgb = colorize_flow_field(full_flow, bg_mask=None)
                pred_inst_clean = colorize_instance_mask(pred_inst)
                pred_inst_numbered = overlay_instance_labels(pred_inst)
                pred_inst_tile = _render_labeled_instance_tile(pred_inst, tile_width=380, orig_shape=orig_shape)
                gt_inst_rgb = colorize_instance_mask(meta["gt_instance"])
                prob_rgb = colorize_probability_map(full_prob)

                save_image_safe(pred_dir / f"{meta['id']}_pred_flow.png", flow_fg_rgb)
                save_image_safe(pred_dir / f"{meta['id']}_pred_flow_all.png", flow_all_rgb)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances.png", pred_inst_clean)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances_numbered.png", pred_inst_numbered)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances_raw.png", pred_inst.astype(np.uint16))
                save_image_safe(pred_dir / f"{meta['id']}_pred_binary.png", pred_bin * 255)
                save_image_safe(pred_dir / f"{meta['id']}_prob_map.png", prob_rgb)

                overlay = create_tp_fp_fn_overlay(img_np, meta["gt_binary"], pred_bin)
                save_image_safe(pred_dir / f"{meta['id']}_overlay.png", overlay)
                overlay_crop = overlay[-orig_shape[0]:, :orig_shape[1]] if overlay.shape[0] != orig_shape[0] else overlay

                full_cls_opt = (
                    stitch_multiclass_probability_map(cls_patches, coords, orig_shape, padded_shape)
                    if len(cls_patches) == len(coords) and len(coords) > 0
                    else None
                )
                extra_tiles, extra_legend = _build_all_heads_eval_tiles(
                    model=model, img_np=img_np, device=device, config=config,
                    primary_branch="cell", orig_shape=orig_shape,
                    patch_size=patch_size, stride=stride, batch_size=batch_size, tile_width=380,
                    cell_inst=pred_inst, cell_bin=pred_bin, precomputed_cell_cls=full_cls_opt,
                )

                metrics_line = (
                    f"Approach: Flow ({active_flow_method}) | Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                    f"AJI: {metrics['AJI']:.4f} | Binary_PQ: {metrics['Binary_PQ']:.4f} | Class_PQ: {metrics['Class_PQ']:.4f}"
                )
                per_cls_line = "Per-Class -> " + " | ".join(
                    f"{s['name']}: D={s['dice']:.4f} / IoU={s['iou']:.4f}" for s in sem_stats
                ) + f" | Instances: GT={gt_count}, Pred={pred_count}"

                flow_tiles = [
                    (img_np, "Original Image", False),
                    (meta["gt_binary"], "GT Binary Mask", True),
                    (gt_inst_rgb, f"GT Instances (n={gt_count})", True),
                    (overlay_crop, "Error: TP / FP / FN", False),
                    (pred_bin, "Pred Binary Mask", True),
                    (pred_inst_clean, f"Pred Instances (n={pred_count})", True),
                    (pred_inst_tile, f"Pred Instances + IDs (n={pred_count})", True),
                    (prob_rgb, "Pred Seg Prob Heatmap", False),
                    (flow_fg_rgb, "Pred Flow (FG Masked)", False),
                    (flow_all_rgb, "Pred Flow (All Pixels)", False),
                ] + extra_tiles
                flow_legend = _merge_legend_items([
                    ("TP: Hit", (0, 255, 0)),
                    ("FP: False Alarm", (255, 0, 0)),
                    ("FN: Missed", (255, 220, 0)),
                ], extra_legend)
                panel = create_unified_evaluation_panel(
                    image_name=meta["id"],
                    dataset_name=ds,
                    orig_shape=orig_shape,
                    tiles=flow_tiles,
                    header_lines=[metrics_line, per_cls_line],
                    legend_items=flow_legend,
                    cols=4,
                    tile_width=380,
                )
                save_image_safe(pred_dir / f"{meta['id']}_panel.png", panel)

            print(
                f"  [{idx:3d}/{len(samples)}] {meta['id']} ({orig_shape[0]}x{orig_shape[1]}) "
                f"-> Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                f"AJI: {metrics['AJI']:.4f} | Binary_PQ: {metrics['Binary_PQ']:.4f} | Class_PQ: {metrics['Class_PQ']:.4f}"
            )

    mean_bpq = float(np.mean([r["Binary_PQ"] for r in sample_results])) if sample_results else 0.0
    summary = {
        "dataset": ds,
        "num_samples": len(sample_results),
        "mean_dice": float(np.mean([r["Dice"] for r in sample_results])) if sample_results else 0.0,
        "mean_iou": float(np.mean([r["IoU"] for r in sample_results])) if sample_results else 0.0,
        "mean_aji": float(np.mean([r["AJI"] for r in sample_results])) if sample_results else 0.0,
        "mean_binary_pq": mean_bpq,
        "mean_class_pq": mean_bpq,
        "mean_pq": mean_bpq,
    }

    if sample_results:
        df = pd.DataFrame(sample_results)
        df.to_csv(save_path / "sample_metrics.csv", index=False)
        pd.DataFrame([summary]).to_csv(save_path / "summary_metrics.csv", index=False)

    print(f"\n[{ds.upper()}] Flow Evaluation Complete ({summary['num_samples']} samples):")
    print(
        f"  Dice: {summary['mean_dice']:.4f} | IoU: {summary['mean_iou']:.4f} | "
        f"AJI: {summary['mean_aji']:.4f} | Binary_PQ: {summary['mean_binary_pq']:.4f} | Class_PQ: {summary['mean_class_pq']:.4f}"
    )
    print(f"  All prediction images saved to: {pred_dir.resolve()}\n")
    return {"samples": sample_results, "summary": summary}


def compute_patient_level_pq(
    patient_class_acc: Dict[str, Dict[str, List[float]]],
    class_names: Tuple[str, ...] = tuple(MONUSAC_CELL_NAMES),
) -> Dict[str, Any]:
    """
    Computes official MoNuSAC 2020 Challenge per-patient Panoptic Quality (Verma et al., IEEE TMI 2021):
      - For each patient p and class c, aggregates (TP, FP, FN, sum_IoU) across all sub-images of patient p.
      - Skips (p, c) pairs where TP + FP + FN == 0 (class c absent in both GT and prediction for patient p).
      - Computes per-class PQ as the mean over valid patients, then averages across classes.
      - Also computes per-patient mean PQ averaged across all patients.
    """
    per_class_vals: Dict[str, List[float]] = {c: [] for c in class_names}
    patient_rows: List[Dict[str, Any]] = []
    patient_means: List[float] = []

    for pid in sorted(patient_class_acc.keys()):
        row: Dict[str, Any] = {"patient_id": pid}
        p_valid_pqs: List[float] = []
        for c in class_names:
            tp, fp, fn, siou = patient_class_acc[pid][c]
            if (tp + fp + fn) == 0:
                row[f"pq_{c.lower()}"] = np.nan
            else:
                pq_val = compute_pq_from_components(int(tp), int(fp), int(fn), float(siou))
                row[f"pq_{c.lower()}"] = pq_val
                per_class_vals[c].append(pq_val)
                p_valid_pqs.append(pq_val)
        p_mean = float(np.mean(p_valid_pqs)) if p_valid_pqs else np.nan
        row["patient_mean_pq"] = p_mean
        if p_valid_pqs:
            patient_means.append(p_mean)
        patient_rows.append(row)

    per_class_pq = {
        c: (float(np.mean(per_class_vals[c])) if per_class_vals[c] else 0.0)
        for c in class_names
    }
    per_class_n_patients = {c: len(per_class_vals[c]) for c in class_names}
    mean_class_pq = float(np.mean(list(per_class_pq.values()))) if class_names else 0.0
    patient_mean_pq = float(np.mean(patient_means)) if patient_means else 0.0

    return {
        "mean_class_pq": mean_class_pq,
        "patient_mean_pq": patient_mean_pq,
        "per_class_pq": per_class_pq,
        "per_class_n_patients": per_class_n_patients,
        "num_patients": len(patient_class_acc),
        "patient_rows": patient_rows,
    }


def evaluate_phenotype_dataset(
    model: torch.nn.Module,
    dataset_name: str = "monusac",
    device: Optional[torch.device] = None,
    config: Optional[Dict[str, Any]] = None,
    data_dir: Optional[Union[str, Path]] = None,
    patch_size: int = 512,
    stride: Optional[int] = None,
    batch_size: int = 4,
    save_dir: Optional[Union[str, Path]] = None,
    save_visuals: bool = True,
    task_name: Optional[str] = "monusac",
) -> Dict[str, Any]:
    """
    Evaluates a phenotype classification model on full-size MoNuSAC test images using
    sliding-window patch inference, unweighted uniform accumulation, and majority vote cell typing.
    Reports per-image metrics and saves colorized phenotypes, per-class masks, instances, and panels.
    """
    if device is None:
        device = get_device()

    ds = normalize_dataset_name(dataset_name)
    samples = discover_test_dataset(ds, data_dir=data_dir)
    task_key = task_name or ds

    if save_dir is None:
        save_dir = Path("eval_results/phenotype") / ds
    save_path = Path(save_dir)
    pred_dir = save_path / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n[{ds.upper()}] Starting Phenotype Evaluation on {len(samples)} test images...")
    print(f"[{ds.upper()}] Predictions & reports will be saved to: {save_path.resolve()}\n")
    model.eval()

    approach = str(config.get("model", {}).get("approach", "")).lower().strip() if config else ""
    enable_cell_flow = bool(config.get("model", {}).get("enable_cell_flow", False)) if config else False
    cell_cfg_approach = str(config.get("loss", {}).get("monusac", {}).get("approach", "")).lower().strip() if config else ""
    use_cell_flow = (enable_cell_flow or ("flow" in approach) or ("flow" in cell_cfg_approach)) if config else True
    flow_method = (config.get("test", {}).get("flow_method") if config else None) or "flow_cut"

    sample_results = []
    # Dataset-aggregated PQ accumulators for both Official (Ambiguous-Excluded) and Raw (With Ambiguous)
    raw_nuclear_acc = [0, 0, 0, 0.0]       # [TP, FP, FN, sum_IoU]
    official_nuclear_acc = [0, 0, 0, 0.0]
    raw_class_acc = {c: [0, 0, 0, 0.0] for c in MONUSAC_CELL_NAMES}
    official_class_acc = {c: [0, 0, 0, 0.0] for c in MONUSAC_CELL_NAMES}
    # Official MoNuSAC 2020 Challenge per-patient PQ accumulators (patient_id -> class -> [TP, FP, FN, sum_IoU])
    raw_patient_class_acc: Dict[str, Dict[str, List[float]]] = {}
    official_patient_class_acc: Dict[str, Dict[str, List[float]]] = {}
    official_sample_dice = []
    official_sample_iou = []
    official_sample_aji = []

    with torch.no_grad():
        for idx, sample in enumerate(samples, start=1):
            img_np, gt_raw, meta = load_test_sample(sample)
            patches, coords, orig_shape, padded_shape = patchify_image(
                img_np, patch_size=patch_size, stride=stride
            )

            seg_patches = []
            cls_patches = []
            flow_patches = []

            for i in range(0, len(patches), batch_size):
                chunk = patches[i : i + batch_size].to(device)
                try:
                    raw_out = model(chunk, task=task_key)
                except TypeError:
                    raw_out = model(chunk)

                seg, cls_, flow = extract_model_outputs(raw_out, task=task_key, return_flow=True)

                if seg.shape[-2:] != chunk.shape[-2:]:
                    seg = F.interpolate(seg, size=chunk.shape[-2:], mode="bilinear", align_corners=False)

                if seg.shape[1] > 1:
                    probs = F.softmax(seg, dim=1).cpu().numpy()
                else:
                    p1 = torch.sigmoid(seg).cpu().numpy()
                    probs = np.concatenate([1.0 - p1, p1], axis=1)
                seg_patches.extend(probs)

                if cls_ is not None:
                    if cls_.shape[-2:] != chunk.shape[-2:]:
                        cls_ = F.interpolate(cls_, size=chunk.shape[-2:], mode="bilinear", align_corners=False)
                    c_probs = F.softmax(cls_, dim=1).cpu().numpy()
                    cls_patches.extend(c_probs)

                if flow is not None:
                    if flow.shape[-2:] != chunk.shape[-2:]:
                        flow = F.interpolate(flow, size=chunk.shape[-2:], mode="bilinear", align_corners=False)
                    flow_patches.extend(flow.cpu().numpy())

            full_seg = stitch_multiclass_probability_map(seg_patches, coords, orig_shape, padded_shape)
            if len(cls_patches) > 0:
                full_cls = stitch_multiclass_probability_map(cls_patches, coords, orig_shape, padded_shape)
            else:
                full_cls = np.zeros((5, orig_shape[0], orig_shape[1]), dtype=np.float32)

            min_inst_size = resolve_min_instance_size(ds, config=config)
            full_flow = None
            clean_flow = None

            if full_seg.shape[0] == 4:
                pred_inst = j4_reconstruct_instances(full_seg, min_size=min_inst_size, is_gland=False)
                pred_inst = filter_small_instances(pred_inst, min_size=min_inst_size)
                pred_bin = (pred_inst > 0).astype(np.uint8)
            elif full_seg.shape[0] == 3:
                pred_inst = j3_reconstruct_instances(full_seg, min_size=min_inst_size, is_gland=False)
                pred_inst = filter_small_instances(pred_inst, min_size=min_inst_size)
                pred_bin = (pred_inst > 0).astype(np.uint8)
            elif len(flow_patches) > 0 and use_cell_flow:
                full_flow = stitch_flow_map(flow_patches, coords, orig_shape, padded_shape)
                pred_bin = (full_seg[1] > 0.5).astype(np.uint8) if full_seg.shape[0] > 1 else (full_seg[0] > 0.5).astype(np.uint8)
                pred_bin = remove_small_specs(pred_bin, min_size=min_inst_size)
                clean_flow = full_flow.copy()
                clean_flow[:, pred_bin == 0] = 0.0
                pred_inst = flow_to_instances(pred_bin, clean_flow, min_size=min_inst_size, method=flow_method)
                pred_inst[pred_bin == 0] = 0
                pred_inst = filter_small_instances(pred_inst, min_size=min_inst_size)
                pred_bin = (pred_inst > 0).astype(np.uint8)
            else:
                pred_bin = (full_seg[1] > 0.5).astype(np.uint8) if full_seg.shape[0] > 1 else (full_seg[0] > 0.5).astype(np.uint8)
                pred_bin = remove_small_specs(pred_bin, min_size=min_inst_size)
                pred_inst = binary_to_instances(pred_bin, min_size=min_inst_size)

            pred_class_masks, pheno_color, inst_to_cls = assign_instance_classes_by_majority_vote(
                instances=pred_inst,
                cls_prob=full_cls,
                num_classes=4,
                binary_mask=pred_bin,
            )

            # Build per-class predicted instance maps for exact dataset-level PQ aggregation
            pred_class_instances = np.zeros((4, orig_shape[0], orig_shape[1]), dtype=np.int32)
            for uid, cls_idx in inst_to_cls.items():
                if 0 <= cls_idx < 4:
                    pred_class_instances[cls_idx][pred_inst == uid] = uid

            # 1) Raw metrics (including Ambiguous regions)
            metrics = compute_binary_metrics(
                pred_binary=pred_bin,
                gt_binary=meta["gt_binary"],
                pred_instance=pred_inst,
                gt_instance=meta["gt_instance"],
            )
            tp, fp, fn, siou = panoptic_quality_components(meta["gt_instance"], pred_inst)
            raw_nuclear_acc[0] += tp; raw_nuclear_acc[1] += fp; raw_nuclear_acc[2] += fn; raw_nuclear_acc[3] += siou

            # 2) Official metrics (Ambiguous regions excluded per MoNuSAC2020 protocol)
            amb_mask = meta.get("ambiguous_mask", None)
            pred_inst_off = exclude_ambiguous_instances(pred_inst, amb_mask)
            gt_inst_off = exclude_ambiguous_instances(meta["gt_instance"], amb_mask)
            pred_bin_off = (pred_inst_off > 0).astype(np.uint8)
            gt_bin_off = (gt_inst_off > 0).astype(np.uint8)
            off_bin_metrics = compute_binary_metrics(
                pred_binary=pred_bin_off,
                gt_binary=gt_bin_off,
                pred_instance=pred_inst_off,
                gt_instance=gt_inst_off,
            )
            official_sample_dice.append(off_bin_metrics["Dice"])
            official_sample_iou.append(off_bin_metrics["IoU"])
            official_sample_aji.append(off_bin_metrics["AJI"])
            metrics["Official_Dice"] = off_bin_metrics["Dice"]
            metrics["Official_IoU"] = off_bin_metrics["IoU"]
            metrics["Official_AJI"] = off_bin_metrics["AJI"]
            metrics["Official_Binary_PQ"] = off_bin_metrics["Binary_PQ"]
            metrics["Official_PQ"] = off_bin_metrics.get("PQ", off_bin_metrics["Binary_PQ"])

            tp_o, fp_o, fn_o, siou_o = panoptic_quality_components(gt_inst_off, pred_inst_off)
            official_nuclear_acc[0] += tp_o; official_nuclear_acc[1] += fp_o; official_nuclear_acc[2] += fn_o; official_nuclear_acc[3] += siou_o

            if "gt_class_masks" in meta:
                cell_metrics = compute_monusac_cell_metrics(
                    pred_class_masks=pred_class_masks,
                    gt_class_masks=meta["gt_class_masks"],
                    gt_class_instances=meta.get("gt_class_instances"),
                )
                metrics.update(cell_metrics)

                gt_cls_inst = meta.get("gt_class_instances")
                patient_id = (
                    Path(sample["image_path"]).parent.name
                    if sample.get("image_path")
                    else str(meta["id"]).split("_")[0]
                )
                if patient_id not in raw_patient_class_acc:
                    raw_patient_class_acc[patient_id] = {c: [0, 0, 0, 0.0] for c in MONUSAC_CELL_NAMES}
                    official_patient_class_acc[patient_id] = {c: [0, 0, 0, 0.0] for c in MONUSAC_CELL_NAMES}

                off_class_details: List[Dict[str, Any]] = []
                present_off_pqs: List[float] = []
                present_raw_pqs: List[float] = []
                for c_idx, c_name in enumerate(MONUSAC_CELL_NAMES):
                    tag = c_name.lower()
                    gt_c = gt_cls_inst[c_idx] if gt_cls_inst is not None else binary_to_instances(meta["gt_class_masks"][c_idx])
                    pred_c = pred_class_instances[c_idx]
                    c_tp, c_fp, c_fn, c_siou = panoptic_quality_components(gt_c, pred_c)
                    raw_class_acc[c_name][0] += c_tp; raw_class_acc[c_name][1] += c_fp
                    raw_class_acc[c_name][2] += c_fn; raw_class_acc[c_name][3] += c_siou
                    raw_patient_class_acc[patient_id][c_name][0] += c_tp
                    raw_patient_class_acc[patient_id][c_name][1] += c_fp
                    raw_patient_class_acc[patient_id][c_name][2] += c_fn
                    raw_patient_class_acc[patient_id][c_name][3] += c_siou
                    if (c_tp + c_fp + c_fn) > 0:
                        present_raw_pqs.append(compute_pq_from_components(c_tp, c_fp, c_fn, c_siou))

                    gt_c_off = exclude_ambiguous_instances(gt_c, amb_mask)
                    pred_c_off = exclude_ambiguous_instances(pred_c, amb_mask)
                    co_tp, co_fp, co_fn, co_siou = panoptic_quality_components(gt_c_off, pred_c_off)
                    official_class_acc[c_name][0] += co_tp; official_class_acc[c_name][1] += co_fp
                    official_class_acc[c_name][2] += co_fn; official_class_acc[c_name][3] += co_siou
                    official_patient_class_acc[patient_id][c_name][0] += co_tp
                    official_patient_class_acc[patient_id][c_name][1] += co_fp
                    official_patient_class_acc[patient_id][c_name][2] += co_fn
                    official_patient_class_acc[patient_id][c_name][3] += co_siou

                    off_c_scores = compute_binary_metrics(
                        pred_binary=(pred_c_off > 0).astype(np.uint8),
                        gt_binary=(gt_c_off > 0).astype(np.uint8),
                        pred_instance=pred_c_off,
                        gt_instance=gt_c_off,
                        min_instance_size=min_inst_size,
                    )
                    n_gt_c = int(len(np.unique(gt_c_off)) - 1) if np.any(gt_c_off > 0) else 0
                    n_pr_c = int(len(np.unique(pred_c_off)) - 1) if np.any(pred_c_off > 0) else 0
                    is_present_c = (n_gt_c > 0) or (n_pr_c > 0)
                    pq_c_off = compute_pq_from_components(co_tp, co_fp, co_fn, co_siou) if is_present_c else 0.0
                    if is_present_c:
                        present_off_pqs.append(pq_c_off)
                    metrics[f"official_dice_{tag}"] = off_c_scores["Dice"]
                    metrics[f"official_iou_{tag}"] = off_c_scores["IoU"]
                    metrics[f"official_aji_{tag}"] = off_c_scores["AJI"]
                    metrics[f"official_pq_{tag}"] = pq_c_off
                    metrics[f"official_gt_count_{tag}"] = n_gt_c
                    metrics[f"official_pred_count_{tag}"] = n_pr_c

                    off_class_details.append({
                        "name": c_name,
                        "gt_c_off": gt_c_off,
                        "pred_c_off": pred_c_off,
                        "n_gt": n_gt_c,
                        "n_pred": n_pr_c,
                        "present": is_present_c,
                        "dice": off_c_scores["Dice"],
                        "iou": off_c_scores["IoU"],
                        "aji": off_c_scores["AJI"],
                        "pq": pq_c_off,
                    })

                metrics["Official_Class_PQ"] = float(np.mean(present_off_pqs)) if present_off_pqs else 0.0
                metrics["Raw_Class_PQ"] = float(np.mean(present_raw_pqs)) if present_raw_pqs else 0.0
                metrics["patient_id"] = patient_id
            else:
                patient_id = "Unknown"
                off_class_details = []

            gt_total_inst = int(len(np.unique(meta["gt_instance"])) - 1) if np.any(meta["gt_instance"] > 0) else 0
            pred_total_inst = int(len(np.unique(pred_inst)) - 1) if np.any(pred_inst > 0) else 0
            metrics["id"] = meta["id"]
            sample_results.append(metrics)

            # Save task-specific phenotype predictions and ONE unified combined panel per image
            if save_visuals:
                flow_fg_rgb = None
                flow_all_rgb = None
                if full_flow is not None and clean_flow is not None:
                    flow_fg_rgb = colorize_flow_field(clean_flow, bg_mask=(pred_bin == 0))
                    flow_all_rgb = colorize_flow_field(full_flow, bg_mask=None)
                    save_image_safe(pred_dir / f"{meta['id']}_pred_flow.png", flow_fg_rgb)
                    save_image_safe(pred_dir / f"{meta['id']}_pred_flow_all.png", flow_all_rgb)
                save_image_safe(pred_dir / f"{meta['id']}_pred_phenotypes.png", pheno_color)
                pred_inst_clean = colorize_instance_mask(pred_inst)
                pred_inst_numbered = overlay_instance_labels(pred_inst)
                pred_inst_tile = _render_labeled_instance_tile(pred_inst, tile_width=380, orig_shape=orig_shape)
                gt_inst_rgb = colorize_instance_mask(meta["gt_instance"])
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances.png", pred_inst_clean)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances_numbered.png", pred_inst_numbered)
                save_image_safe(pred_dir / f"{meta['id']}_pred_instances_raw.png", pred_inst.astype(np.uint16))
                save_image_safe(pred_dir / f"{meta['id']}_pred_binary.png", pred_bin * 255)

                save_image_safe(pred_dir / f"{meta['id']}_class_epithelial.png", pred_class_masks[0] * 255)
                save_image_safe(pred_dir / f"{meta['id']}_class_lymphocyte.png", pred_class_masks[1] * 255)
                save_image_safe(pred_dir / f"{meta['id']}_class_neutrophil.png", pred_class_masks[2] * 255)
                save_image_safe(pred_dir / f"{meta['id']}_class_macrophage.png", pred_class_masks[3] * 255)

                overlay = create_tp_fp_fn_overlay(img_np, meta["gt_binary"], pred_bin)
                save_image_safe(pred_dir / f"{meta['id']}_overlay.png", overlay)
                overlay_crop = overlay[-orig_shape[0]:, :orig_shape[1]] if overlay.shape[0] != orig_shape[0] else overlay

                gt_pheno_rgb = colorize_multiclass_mask(meta.get("gt_class_masks", np.zeros((4, orig_shape[0], orig_shape[1]))))
                gt_bin_vis = _ensure_rgb_uint8(meta["gt_binary"])
                gt_pheno_vis = gt_pheno_rgb.copy()
                if amb_mask is not None and np.any(amb_mask > 0):
                    amb_b = amb_mask > 0
                    gt_bin_vis[amb_b] = (220, 60, 220)
                    gt_pheno_vis[amb_b] = (120, 35, 120)

                seg_fg_prob = (1.0 - full_seg[0]) if full_seg.shape[0] > 1 else full_seg[0]
                prob_rgb = colorize_probability_map(seg_fg_prob)

                raw_argmax = np.argmax(full_cls, axis=0)
                raw_pheno_stack = np.stack([(raw_argmax == (c + 1)).astype(np.uint8) for c in range(4)], axis=0)
                raw_pheno_rgb = colorize_multiclass_mask(raw_pheno_stack)

                if flow_fg_rgb is not None and flow_all_rgb is not None:
                    dense_t2 = (flow_fg_rgb, "Pred Flow (FG Masked)", False)
                    dense_t3 = (flow_all_rgb, "Pred Flow (All Pixels)", False)
                elif full_seg.shape[0] == 4:
                    dense_t2 = (colorize_4class_map(full_seg), "Pred 4-Class Map", True)
                    dense_t3 = (_draw_instance_contours(img_np, pred_inst, (0, 255, 255)), "Pred Contours on Image", False)
                elif full_seg.shape[0] == 3:
                    dense_t2 = (colorize_3class_map(full_seg), "Pred 3-Class Map", True)
                    dense_t3 = (_draw_instance_contours(img_np, pred_inst, (0, 255, 255)), "Pred Contours on Image", False)
                else:
                    dense_t2 = (_draw_instance_contours(img_np, pred_inst, (0, 255, 255)), "Pred Contours on Image", False)
                    amb_vis = np.zeros((orig_shape[0], orig_shape[1], 3), dtype=np.uint8)
                    if amb_mask is not None and np.any(amb_mask > 0):
                        amb_vis[amb_mask > 0] = (220, 60, 220)
                    dense_t3 = (amb_vis, "Ambiguous GT Mask", True)

                panel_tiles: List[Tuple[np.ndarray, str, bool]] = [
                    (img_np, f"Original (Pat: {patient_id})", False),
                    (gt_bin_vis, "GT Binary (+Ambig Magenta)", True),
                    (gt_inst_rgb, f"GT Instances (n={gt_total_inst})", True),
                    (gt_pheno_vis, "GT Phenotypes", True),
                    (overlay_crop, "Error: TP(G) FP(R) FN(Y)", False),
                    (pred_bin, "Pred Binary Mask", True),
                    (pred_inst_clean, f"Pred Instances (n={pred_total_inst})", True),
                    (pred_inst_tile, f"Pred Instances + IDs (n={pred_total_inst})", True),
                    (pheno_color, "Pred Phenotypes (Inst Vote)", True),
                    (prob_rgb, "Pred Seg Prob Heatmap", False),
                    dense_t2,
                    dense_t3,
                    (raw_pheno_rgb, "Raw Pixel Pheno Argmax", True),
                ]

                def _fmt_cls(d: Dict[str, Any]) -> str:
                    if not d["present"]:
                        return f"{d['name']} [GT:0 P:0] Absent"
                    return (
                        f"{d['name']} [GT:{d['n_gt']} P:{d['n_pred']}] "
                        f"D:{d['dice']:.3f} I:{d['iou']:.3f} A:{d['aji']:.3f} PQ:{d['pq']:.3f}"
                    )

                for det in off_class_details:
                    c_ov = create_tp_fp_fn_overlay(
                        img_np,
                        (det["gt_c_off"] > 0),
                        (det["pred_c_off"] > 0),
                        alpha=0.65,
                        add_legend=False,
                    )
                    if not det["present"]:
                        t_lbl = f"{det['name']} [0/0] Absent"
                    else:
                        t_lbl = f"{det['name']} [{det['n_gt']}/{det['n_pred']}] D:{det['dice']:.2f} PQ:{det['pq']:.2f}"
                    panel_tiles.append((c_ov, t_lbl, False))

                extra_tiles, extra_legend = _build_all_heads_eval_tiles(
                    model=model, img_np=img_np, device=device, config=config,
                    primary_branch="cell", orig_shape=orig_shape,
                    patch_size=patch_size, stride=stride, batch_size=batch_size, tile_width=380,
                )
                panel_tiles.extend(extra_tiles)

                off_cpq = metrics.get("Official_Class_PQ", metrics["Official_Binary_PQ"])
                raw_cpq = metrics.get("Raw_Class_PQ", metrics.get("mean_class_pq", metrics["Binary_PQ"]))
                header_lines = [
                    (
                        f"Official (No Ambig) -> Dice: {metrics['Official_Dice']:.4f} | IoU: {metrics['Official_IoU']:.4f} | "
                        f"AJI: {metrics['Official_AJI']:.4f} | Binary_PQ: {metrics['Official_Binary_PQ']:.4f} | "
                        f"Class_PQ: {off_cpq:.4f} | Inst GT:{gt_total_inst} Pred:{pred_total_inst}"
                    ),
                    (
                        f"Raw (With Ambig)    -> Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                        f"AJI: {metrics['AJI']:.4f} | Binary_PQ: {metrics['Binary_PQ']:.4f} | "
                        f"Class_PQ: {raw_cpq:.4f}"
                    ),
                ]
                if len(off_class_details) == 4:
                    header_lines.append("Official Per-Class  -> " + " | ".join(_fmt_cls(d) for d in off_class_details[:2]))
                    header_lines.append("                    -> " + " | ".join(_fmt_cls(d) for d in off_class_details[2:]))

                sac_legend = _merge_legend_items([
                    ("TP: Hit", (0, 255, 0)),
                    ("FP: False Alarm", (255, 0, 0)),
                    ("FN: Missed", (255, 220, 0)),
                    ("Epithelial", (230, 40, 40)),
                    ("Lymphocyte", (30, 144, 255)),
                    ("Neutrophil", (50, 205, 50)),
                    ("Macrophage", (255, 215, 0)),
                    ("Ambiguous", (220, 60, 220)),
                ], extra_legend)
                panel = create_unified_evaluation_panel(
                    image_name=meta["id"],
                    dataset_name=ds,
                    orig_shape=orig_shape,
                    tiles=panel_tiles,
                    header_lines=header_lines,
                    legend_items=sac_legend,
                    cols=4,
                    tile_width=380,
                )
                save_image_safe(pred_dir / f"{meta['id']}_monusac_panel.png", panel)

            print(
                f"  [{idx:3d}/{len(samples)}] {meta['id']} ({orig_shape[0]}x{orig_shape[1]}) "
                f"-> Raw Dice/AJI/PQ: {metrics['Dice']:.4f}/{metrics['AJI']:.4f}/{metrics['PQ']:.4f} "
                f"| Official Dice/AJI/PQ: {metrics['Official_Dice']:.4f}/{metrics['Official_AJI']:.4f}/{metrics['Official_PQ']:.4f}"
            )

    raw_mean_dice = float(np.mean([r["Dice"] for r in sample_results])) if sample_results else 0.0
    raw_mean_iou = float(np.mean([r["IoU"] for r in sample_results])) if sample_results else 0.0
    raw_mean_aji = float(np.mean([r["AJI"] for r in sample_results])) if sample_results else 0.0
    raw_binary_pq = compute_pq_from_components(*raw_nuclear_acc)

    off_mean_dice = float(np.mean(official_sample_dice)) if official_sample_dice else 0.0
    off_mean_iou = float(np.mean(official_sample_iou)) if official_sample_iou else 0.0
    off_mean_aji = float(np.mean(official_sample_aji)) if official_sample_aji else 0.0
    off_binary_pq = compute_pq_from_components(*official_nuclear_acc)

    raw_class_pqs = []
    official_class_pqs = []
    per_class_summary = {}
    for c_name in MONUSAC_CELL_NAMES:
        r_pq = compute_pq_from_components(*raw_class_acc[c_name])
        o_pq = compute_pq_from_components(*official_class_acc[c_name])
        per_class_summary[f"raw_class_pq_{c_name.lower()}"] = r_pq
        per_class_summary[f"official_class_pq_{c_name.lower()}"] = o_pq
        raw_class_pqs.append(r_pq)
        official_class_pqs.append(o_pq)

    raw_class_pq = float(np.mean(raw_class_pqs))
    off_class_pq = float(np.mean(official_class_pqs))

    # Official MoNuSAC 2020 Challenge per-patient PQ (both Official/Ambiguous-Excluded and Raw/With-Ambiguous)
    challenge_off = compute_patient_level_pq(official_patient_class_acc, MONUSAC_CELL_NAMES)
    challenge_raw = compute_patient_level_pq(raw_patient_class_acc, MONUSAC_CELL_NAMES)
    for c_name in MONUSAC_CELL_NAMES:
        per_class_summary[f"challenge_official_class_pq_{c_name.lower()}"] = challenge_off["per_class_pq"][c_name]
        per_class_summary[f"challenge_raw_class_pq_{c_name.lower()}"] = challenge_raw["per_class_pq"][c_name]

    # Unified 5-metric schema (Dice, IoU, AJI, Binary_PQ, Class_PQ) using Official (Ambiguous-Excluded)
    # plus full Raw (With Ambiguous), Global Aggregated PQ, and MoNuSAC 2020 Per-Patient Challenge PQ
    summary = {
        "dataset": ds,
        "num_samples": len(sample_results),
        "num_patients": challenge_off["num_patients"],
        "mean_dice": off_mean_dice,
        "mean_iou": off_mean_iou,
        "mean_aji": off_mean_aji,
        "mean_binary_pq": off_binary_pq,
        "mean_class_pq": off_class_pq,
        "mean_pq": off_binary_pq,
        "challenge_official_class_pq": challenge_off["mean_class_pq"],
        "challenge_official_patient_mean_pq": challenge_off["patient_mean_pq"],
        "raw_mean_dice": raw_mean_dice,
        "raw_mean_iou": raw_mean_iou,
        "raw_mean_aji": raw_mean_aji,
        "raw_binary_pq": raw_binary_pq,
        "raw_class_pq": raw_class_pq,
        "challenge_raw_class_pq": challenge_raw["mean_class_pq"],
        "challenge_raw_patient_mean_pq": challenge_raw["patient_mean_pq"],
    }
    summary.update(per_class_summary)

    if sample_results:
        df = pd.DataFrame(sample_results)
        df.to_csv(save_path / "sample_metrics.csv", index=False)
        pd.DataFrame([summary]).to_csv(save_path / "summary_metrics.csv", index=False)
    if challenge_off["patient_rows"]:
        # Combine official (ambiguous-excluded) and raw (with-ambiguous) per-patient PQ into one CSV
        combined_patient_rows = []
        raw_by_pid = {r["patient_id"]: r for r in challenge_raw["patient_rows"]}
        for off_r in challenge_off["patient_rows"]:
            pid = off_r["patient_id"]
            raw_r = raw_by_pid.get(pid, {})
            merged = {"patient_id": pid}
            for c in MONUSAC_CELL_NAMES:
                merged[f"official_pq_{c.lower()}"] = off_r.get(f"pq_{c.lower()}", np.nan)
            merged["official_patient_mean_pq"] = off_r.get("patient_mean_pq", np.nan)
            for c in MONUSAC_CELL_NAMES:
                merged[f"raw_pq_{c.lower()}"] = raw_r.get(f"pq_{c.lower()}", np.nan)
            merged["raw_patient_mean_pq"] = raw_r.get("patient_mean_pq", np.nan)
            combined_patient_rows.append(merged)
        pd.DataFrame(combined_patient_rows).to_csv(save_path / "patient_pq_metrics.csv", index=False)

    n_pat = summary["num_patients"]
    print(f"\n[{ds.upper()}] Phenotype Evaluation Complete ({summary['num_samples']} samples, {n_pat} patients):")
    print("  --- OFFICIAL (Ambiguous-Excluded) ---")
    print(
        f"  Dice: {summary['mean_dice']:.4f} | IoU: {summary['mean_iou']:.4f} | AJI: {summary['mean_aji']:.4f} "
        f"| Binary_PQ: {summary['mean_binary_pq']:.4f}"
    )
    print(
        f"  [Original Global Aggregated]   Class_PQ: {summary['mean_class_pq']:.4f} -> "
        + " | ".join(f"{c}: {summary[f'official_class_pq_{c.lower()}']:.4f}" for c in MONUSAC_CELL_NAMES)
    )
    print(
        f"  [MoNuSAC2020 Patient-Averaged] Class_PQ: {summary['challenge_official_class_pq']:.4f} "
        f"(Patient-Mean: {summary['challenge_official_patient_mean_pq']:.4f}) -> "
        + " | ".join(
            f"{c}: {summary[f'challenge_official_class_pq_{c.lower()}']:.4f} (n={challenge_off['per_class_n_patients'][c]})"
            for c in MONUSAC_CELL_NAMES
        )
    )
    print("  --- RAW (With Ambiguous) ---")
    print(
        f"  Dice: {summary['raw_mean_dice']:.4f} | IoU: {summary['raw_mean_iou']:.4f} | AJI: {summary['raw_mean_aji']:.4f} "
        f"| Binary_PQ: {summary['raw_binary_pq']:.4f}"
    )
    print(
        f"  [Original Global Aggregated]   Class_PQ: {summary['raw_class_pq']:.4f} -> "
        + " | ".join(f"{c}: {summary[f'raw_class_pq_{c.lower()}']:.4f}" for c in MONUSAC_CELL_NAMES)
    )
    print(
        f"  [MoNuSAC2020 Patient-Averaged] Class_PQ: {summary['challenge_raw_class_pq']:.4f} "
        f"(Patient-Mean: {summary['challenge_raw_patient_mean_pq']:.4f}) -> "
        + " | ".join(
            f"{c}: {summary[f'challenge_raw_class_pq_{c.lower()}']:.4f} (n={challenge_raw['per_class_n_patients'][c]})"
            for c in MONUSAC_CELL_NAMES
        )
    )
    print(f"  All prediction images saved to: {pred_dir.resolve()}\n")

    return {"samples": sample_results, "summary": summary}


def evaluate_multitask_dataset(
    model: torch.nn.Module,
    device: torch.device,
    config: Optional[Dict[str, Any]] = None,
    datasets: Optional[List[str]] = None,
    glas_data_dir: Optional[Union[str, Path]] = None,
    monuseg_data_dir: Optional[Union[str, Path]] = None,
    monusac_data_dir: Optional[Union[str, Path]] = None,
    tnbc_data_dir: Optional[Union[str, Path]] = None,
    patch_size: int = 512,
    stride: Optional[int] = None,
    batch_size: int = 4,
    save_dir: Optional[Union[str, Path]] = None,
    save_visuals: bool = True,
) -> Dict[str, Any]:
    """
    Evaluates a trained multi-task model across all datasets:
      1. GLaS: gland segmentation head (saves 4-class discrete maps, gland instances, panels)
      2. MoNuSeg: shared cell nuclei segmentation head (saves cell instances, flows, panels)
      3. MoNuSAC: shared cell nuclei segmentation head + phenotype classification head (saves cell phenotypes, per-class masks)
      4. TNBC (Cross-Dataset): automatically evaluated using the shared cell nuclei head when MoNuSeg is evaluated
    All predictions stitched without weighting via uniform unweighted per-pixel averaging.
    Reports per-image metrics and saves dataset-specific prediction outputs.
    """
    if datasets is None:
        datasets = ["glas", "monuseg", "monusac"]
    else:
        datasets = [normalize_dataset_name(d) for d in datasets]

    results: Dict[str, Any] = {}
    if save_dir is None:
        save_dir = Path("eval_results/multitask")
    save_base = Path(save_dir)
    save_base.mkdir(parents=True, exist_ok=True)

    approach = str(config.get("model", {}).get("approach", "4class_j")).lower().strip() if config else "4class_j"
    enable_cell_flow = bool(config.get("model", {}).get("enable_cell_flow", False)) if config else False
    glas_cfg_approach = str(config.get("loss", {}).get("glas", {}).get("approach", "")).lower().strip() if config else ""
    num_gland_cls = int(
        config.get("model", {}).get("heads", {}).get("segmentation", {}).get("num_gland_classes", 4 if "4class" in glas_cfg_approach else 1)
    ) if config else 4

    if "3class" in glas_cfg_approach or num_gland_cls == 3:
        gland_eval_fn = evaluate_3class_j_dataset
    elif "4class" in glas_cfg_approach or num_gland_cls == 4:
        gland_eval_fn = evaluate_4class_j_dataset
    elif approach in ("binary", "single", "single_channel", "cell_flow", "mixed_flow") or num_gland_cls == 1:
        gland_eval_fn = evaluate_binary_dataset
    else:
        gland_eval_fn = evaluate_4class_j_dataset

    # Cell-only flow: MoNuSeg/TNBC use evaluate_flow_dataset even when GLaS stays flow-free;
    # otherwise resolve cell_eval_fn independently from cell approach / num_cell_classes.
    cell_cfg_approach = str(
        config.get("loss", {}).get("monuseg", config.get("loss", {}).get("monusac", {})).get("approach", "")
    ).lower().strip() if config else ""
    num_cell_cls = int(
        config.get("model", {}).get("heads", {}).get("segmentation", {}).get("num_cell_classes", 1 if (enable_cell_flow or "flow" in approach) else num_gland_cls)
    ) if config else 1

    if enable_cell_flow or "flow" in approach or "flow" in cell_cfg_approach or "hovernet" in approach:
        cell_eval_fn = evaluate_flow_dataset
    elif "3class" in cell_cfg_approach or num_cell_cls == 3:
        cell_eval_fn = evaluate_3class_j_dataset
    elif "4class" in cell_cfg_approach or num_cell_cls == 4:
        cell_eval_fn = evaluate_4class_j_dataset
    elif num_cell_cls == 1 or cell_cfg_approach in ("binary", "single", "single_channel"):
        cell_eval_fn = evaluate_binary_dataset
    else:
        cell_eval_fn = gland_eval_fn

    # Enforce per-branch patch sizes & 50% overlap default strides (e.g. 512/256 for GLaS, 256/128 for Cells)
    data_cfg = config.get("data", config.get("dataset", {})) if config else {}
    test_cfg = config.get("test", {}) if config else {}
    glas_patch_size = int(test_cfg.get("glas_patch_size", data_cfg.get("glas_patch_size", patch_size)))
    cell_patch_size = int(test_cfg.get("cell_patch_size", data_cfg.get("cell_patch_size", 256)))
    glas_stride = int(stride) if stride is not None else int(test_cfg.get("glas_stride", glas_patch_size // 2))
    cell_stride = int(stride) if stride is not None else int(test_cfg.get("cell_stride", cell_patch_size // 2))

    # 1. GLaS Gland Head Evaluation
    if "glas" in datasets:
        print("\n=======================================================")
        print(f"       MULTI-TASK EVALUATION: [1/3] GLaS ({glas_patch_size}px, stride={glas_stride})       ")
        print("=======================================================")
        g_save = save_base / "glas"
        glas_res = gland_eval_fn(
            model=model,
            dataset_name="glas",
            device=device,
            config=config,
            data_dir=glas_data_dir,
            patch_size=glas_patch_size,
            stride=glas_stride,
            batch_size=batch_size,
            save_dir=g_save,
            save_visuals=save_visuals,
            task_name="glas",
        )
        results["glas"] = glas_res

    # 2. MoNuSeg Cell Nuclei Head Evaluation (and automatic TNBC cross-dataset evaluation)
    if "monuseg" in datasets:
        print("\n=======================================================")
        print(f"      MULTI-TASK EVALUATION: [2/3] MoNuSeg ({cell_patch_size}px, stride={cell_stride})      ")
        print("=======================================================")
        m_save = save_base / "monuseg"
        monuseg_res = cell_eval_fn(
            model=model,
            dataset_name="monuseg",
            device=device,
            config=config,
            data_dir=monuseg_data_dir,
            patch_size=cell_patch_size,
            stride=cell_stride,
            batch_size=batch_size,
            save_dir=m_save,
            save_visuals=save_visuals,
            task_name="monuseg",
        )
        results["monuseg"] = monuseg_res

        # Automatic cross-dataset evaluation on TNBC patches using the shared cell nuclei head
        resolved_tnbc = resolve_test_dir("tnbc", tnbc_data_dir or (config.get("test", {}).get("tnbc_data_dir") if config else None))
        if resolved_tnbc is not None:
            print("\n=======================================================")
            print(f"  CROSS-DATASET EVALUATION: TNBC ({cell_patch_size}px, stride={cell_stride}, Cell Head)  ")
            print("=======================================================")
            t_save = save_base / "tnbc"
            try:
                tnbc_res = cell_eval_fn(
                    model=model,
                    dataset_name="tnbc",
                    device=device,
                    config=config,
                    data_dir=resolved_tnbc,
                    patch_size=cell_patch_size,
                    stride=cell_stride,
                    batch_size=batch_size,
                    save_dir=t_save,
                    save_visuals=save_visuals,
                    task_name="monuseg",
                )
                results["tnbc"] = tnbc_res
            except Exception as e:
                print(f"[Warning] TNBC evaluation skipped due to: {e}")

    # 3. MoNuSAC Cell Nuclei + Phenotype Classification Evaluation
    if "monusac" in datasets:
        print("\n=======================================================")
        print(f"      MULTI-TASK EVALUATION: [3/3] MoNuSAC ({cell_patch_size}px, stride={cell_stride})      ")
        print("=======================================================")
        s_save = save_base / "monusac"
        monusac_res = evaluate_phenotype_dataset(
            model=model,
            dataset_name="monusac",
            device=device,
            config=config,
            data_dir=monusac_data_dir,
            patch_size=cell_patch_size,
            stride=cell_stride,
            batch_size=batch_size,
            save_dir=s_save,
            save_visuals=save_visuals,
            task_name="monusac",
        )
        results["monusac"] = monusac_res

    print("\n=======================================================")
    print("           MULTI-TASK EVALUATION SUMMARY               ")
    print("   (Unified Metrics: Dice | IoU | AJI | Binary_PQ | Class_PQ)")
    print("=======================================================")
    summary_rows = []
    for d_name, d_res in results.items():
        s = d_res.get("summary", {})
        label = f"{d_name.upper()} (OFFICIAL)" if d_name == "monusac" else d_name.upper()
        row = {
            "dataset": label,
            "samples": s.get("num_samples", 0),
            "Dice": s.get("mean_dice", 0.0),
            "IoU": s.get("mean_iou", 0.0),
            "AJI": s.get("mean_aji", 0.0),
            "Binary_PQ": s.get("mean_binary_pq", s.get("mean_pq", 0.0)),
            "Class_PQ": s.get("mean_class_pq", s.get("mean_binary_pq", s.get("mean_pq", 0.0))),
        }
        if d_name == "monusac" and "challenge_official_class_pq" in s:
            row["Challenge_Class_PQ"] = s["challenge_official_class_pq"]
            row["Challenge_Patient_PQ"] = s.get("challenge_official_patient_mean_pq", 0.0)
        summary_rows.append(row)
        extra_str = (
            f" | Challenge_Class_PQ: {row['Challenge_Class_PQ']:.4f}"
            if "Challenge_Class_PQ" in row
            else ""
        )
        print(
            f"[{row['dataset']:18s}] ({row['samples']:3d} samples) -> "
            f"Dice: {row['Dice']:.4f} | IoU: {row['IoU']:.4f} | AJI: {row['AJI']:.4f} "
            f"| Binary_PQ: {row['Binary_PQ']:.4f} | Class_PQ: {row['Class_PQ']:.4f}{extra_str}"
        )
        if d_name == "monusac" and "raw_binary_pq" in s:
            raw_row = {
                "dataset": "MONUSAC (RAW)",
                "samples": s.get("num_samples", 0),
                "Dice": s.get("raw_mean_dice", 0.0),
                "IoU": s.get("raw_mean_iou", 0.0),
                "AJI": s.get("raw_mean_aji", 0.0),
                "Binary_PQ": s.get("raw_binary_pq", 0.0),
                "Class_PQ": s.get("raw_class_pq", 0.0),
            }
            if "challenge_raw_class_pq" in s:
                raw_row["Challenge_Class_PQ"] = s["challenge_raw_class_pq"]
                raw_row["Challenge_Patient_PQ"] = s.get("challenge_raw_patient_mean_pq", 0.0)
            summary_rows.append(raw_row)
            raw_extra = (
                f" | Challenge_Class_PQ: {raw_row['Challenge_Class_PQ']:.4f}"
                if "Challenge_Class_PQ" in raw_row
                else ""
            )
            print(
                f"[{raw_row['dataset']:18s}] ({raw_row['samples']:3d} samples) -> "
                f"Dice: {raw_row['Dice']:.4f} | IoU: {raw_row['IoU']:.4f} | AJI: {raw_row['AJI']:.4f} "
                f"| Binary_PQ: {raw_row['Binary_PQ']:.4f} | Class_PQ: {raw_row['Class_PQ']:.4f}{raw_extra}"
            )

    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(save_base / "multitask_summary.csv", index=False)
    print(f"  Multi-task predictions and summary saved under: {save_base.resolve()}\n")

    return results


__all__ = [
    "get_patch_starts",
    "pad_image",
    "patchify_image",
    "stitch_probability_map",
    "stitch_flow_map",
    "stitch_multiclass_probability_map",
    "binary_to_instances",
    "j4_reconstruct_instances",
    "class4_to_instances",
    "separate_instances_4class_j",
    "postprocess_4class_outputs",
    "class3_to_instances",
    "flow_to_instances",
    "flow_cut_instances",
    "compute_binary_metrics",
    "compute_monusac_cell_metrics",
    "compute_patient_level_pq",
    "extract_model_outputs",
    "load_model_for_evaluation",
    "colorize_instance_mask",
    "overlay_instance_labels",
    "colorize_multiclass_mask",
    "colorize_probability_map",
    "colorize_flow_field",
    "assign_instance_classes_by_majority_vote",
    "colorize_4class_map",
    "visualize_4channel_probabilities",
    "create_j4_summary_panel",
    "save_j4_visualizations",
    "create_tp_fp_fn_overlay",
    "create_comparison_panel",
    "create_dataset_panel",
    "create_monusac_dataset_panel",
    "create_unified_evaluation_panel",
    "create_all_heads_panel",
    "predict_whole_image_multitask",
    "save_image_safe",
    "MONUSAC_CELL_NAMES",
    "discover_test_dataset",
    "load_test_sample",
    "normalize_dataset_name",
    "evaluate_binary_dataset",
    "evaluate_3class_j_dataset",
    "evaluate_4class_j_dataset",
    "j3_reconstruct_instances",
    "colorize_3class_map",
    "evaluate_flow_dataset",
    "evaluate_phenotype_dataset",
    "evaluate_multitask_dataset",
]
