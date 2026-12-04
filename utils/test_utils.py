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
from metrics.pq import Panoptic_quality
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
) -> Tuple[np.ndarray, Tuple[int, int], Tuple[int, int]]:
    """
    Pad image to at least patch_size in both dimensions.
    Returns (padded_image, original_shape, padded_shape).
    """
    h, w = image.shape[:2]
    orig_shape = (h, w)
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)

    if pad_h == 0 and pad_w == 0:
        return image, orig_shape, (h, w)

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
) -> Tuple[torch.Tensor, List[Tuple[int, int, int, int]], Tuple[int, int], Tuple[int, int]]:
    """
    Split a full-size image into patches without a dataloader.

    Args:
        image: [H, W, 3] or [H, W] uint8/float numpy array.
        patch_size: Size of square patch.
        stride: Optional pixel stride.
        overlap: Optional overlap ratio.

    Returns:
        patches: [N, 3, patch_size, patch_size] FloatTensor normalized to [0, 1].
        coordinates: List of (y1, y2, x1, x2) for each patch.
        orig_shape: (H, W)
        padded_shape: (pad_H, pad_W)
    """
    # Ensure RGB [H, W, 3]
    if image.ndim == 2:
        image = np.stack([image] * 3, axis=-1)
    elif image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)

    # Pad with white (255) for histology background
    padded_np, orig_shape, padded_shape = pad_image(image, patch_size=patch_size, pad_val=255)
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
            cls_ = outputs[1]
            flow = outputs[2]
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


def colorize_instance_mask(instance_mask: np.ndarray, seed: int = 42) -> np.ndarray:
    """
    Convert an integer instance mask (0=background, 1..N=instances)
    into a colorful RGB image where each instance has a distinct color.
    """
    inst = np.asarray(instance_mask, dtype=np.int32)
    h, w = inst.shape[:2]
    max_id = int(inst.max()) if inst.size > 0 else 0
    if max_id <= 0:
        return np.zeros((h, w, 3), dtype=np.uint8)

    rng = np.random.RandomState(seed)
    colors = rng.randint(60, 255, size=(max_id + 1, 3), dtype=np.uint8)
    colors[0] = [0, 0, 0]  # Background is black

    return colors[inst]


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
    Converts 2D horizontal and vertical flow [2, H, W] into an RGB HSV color-wheel representation.
    Zeros out background regions so that background is clean black (no rainbow speckles).
    """
    flow_np = np.asarray(flow, dtype=np.float32)
    if flow_np.ndim != 3 or flow_np.shape[0] != 2:
        h, w = flow_np.shape[-2:]
        return np.zeros((h, w, 3), dtype=np.uint8)

    fx = flow_np[0].copy()
    fy = flow_np[1].copy()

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


def create_all_heads_panel(
    image: np.ndarray,
    gland_inst: np.ndarray,
    cell_inst: np.ndarray,
    pheno_rgb: np.ndarray,
    max_dim: int = 1024,
) -> np.ndarray:
    """
    Creates a publication-ready 2x2 multi-head comparison panel:
      Top-Left: Original Image                 | Top-Right: GLaS Gland Head (Instances)
      Bottom-Left: Shared Cell Head (Instances)| Bottom-Right: MoNuSAC Phenotype Head
    """
    h, w = image.shape[:2]
    gland_rgb = colorize_instance_mask(gland_inst)
    cell_rgb = colorize_instance_mask(cell_inst)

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
    p2 = add_label(gland_rgb, "GLaS Gland Head (Instances)")
    p3 = add_label(cell_rgb, "Shared Cell Nuclei Head (Instances)")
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
    pred_rgb = colorize_instance_mask(pred_inst)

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
    pred_rgb = colorize_instance_mask(pred_inst)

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
    patch_size: int = 512,
    stride: Optional[int] = None,
    overlap: Optional[float] = None,
    patch_batch_size: int = 4,
    min_instance_size: int = 10,
) -> Dict[str, Any]:
    """
    Runs multi-task sliding-window patch inference across a full-size image,
    reconstructing full-resolution predictions for ALL heads:
      1. GLaS Gland Head: 4-class logits, instances, binary mask, probability map
      2. Shared Cell Head: 4-class logits, instances, binary mask, probability map
      3. MoNuSAC Phenotype Head: 5-class logits, per-class binary masks, colorized phenotypes

    Returns:
      Dictionary containing stitched full-resolution numpy arrays for each head.
    """
    orig_h, orig_w = image_rgb.shape[:2]

    # 1. Patchify image
    patches, coords, orig_shape, padded_shape = patchify_image(
        image=image_rgb,
        patch_size=patch_size,
        stride=stride,
        overlap=overlap,
    )

    # 2. Batched patch inference across all heads
    patch_gland_probs = []
    patch_cell_probs = []
    patch_class_probs = []

    model.eval()
    with torch.inference_mode():
        for i in range(0, len(patches), patch_batch_size):
            chunk = patches[i : i + patch_batch_size].to(device, non_blocking=True)
            raw_out = model(chunk)

            # Robust output extraction handling dict, tuple, and raw tensor
            if isinstance(raw_out, dict):
                g_logits = _get_first(raw_out, ["gland_seg", "glas_seg", "gland_binary", "glas_binary"])
                c_logits = _get_first(raw_out, ["cell_seg", "monuseg_seg", "monusac_seg", "cell_binary", "monuseg_binary"])
                cls_logits = _get_first(raw_out, ["cell_class", "monusac_class", "classification"])
            elif isinstance(raw_out, (tuple, list)):
                g_logits = raw_out[0]
                c_logits = raw_out[0]
                cls_logits = raw_out[1] if len(raw_out) >= 2 else None
            else:
                g_logits = raw_out
                c_logits = raw_out
                cls_logits = None

            # Gland head
            if g_logits is not None:
                if g_logits.ndim == 3:
                    g_logits = g_logits.unsqueeze(1)
                if g_logits.shape[-2:] != chunk.shape[-2:]:
                    g_logits = F.interpolate(g_logits, size=chunk.shape[-2:], mode="bilinear", align_corners=False)
                if g_logits.shape[1] > 1:
                    g_prob = F.softmax(g_logits, dim=1).detach().cpu().numpy()
                else:
                    g_prob = torch.sigmoid(g_logits).detach().cpu().numpy()
                patch_gland_probs.extend(g_prob)

            # Cell head
            if c_logits is not None:
                if c_logits.ndim == 3:
                    c_logits = c_logits.unsqueeze(1)
                if c_logits.shape[-2:] != chunk.shape[-2:]:
                    c_logits = F.interpolate(c_logits, size=chunk.shape[-2:], mode="bilinear", align_corners=False)
                if c_logits.shape[1] > 1:
                    c_prob = F.softmax(c_logits, dim=1).detach().cpu().numpy()
                else:
                    c_prob = torch.sigmoid(c_logits).detach().cpu().numpy()
                patch_cell_probs.extend(c_prob)

            # Phenotype classification head
            if cls_logits is not None:
                if cls_logits.shape[-2:] != chunk.shape[-2:]:
                    cls_logits = F.interpolate(cls_logits, size=chunk.shape[-2:], mode="bilinear", align_corners=False)
                cls_prob = F.softmax(cls_logits, dim=1).detach().cpu().numpy()
                patch_class_probs.extend(cls_prob)

    results: Dict[str, Any] = {}

    # 3. Stitch GLaS Gland Head
    if len(patch_gland_probs) == len(coords):
        full_gland_prob = stitch_multiclass_probability_map(
            patch_probs=patch_gland_probs,
            coordinates=coords,
            orig_shape=orig_shape,
            padded_shape=padded_shape,
        )
        gland_inst = class4_to_instances(
            full_gland_prob,
            min_size=min_instance_size,
            is_gland=True,
            fill_lumen=True,
            close_kernel=25,
            original_rgb=image_rgb,
        )
        gland_bin = (gland_inst > 0).astype(np.uint8)
        gland_prob_2d = full_gland_prob[1] + full_gland_prob[2] if full_gland_prob.shape[0] >= 3 else (1.0 - full_gland_prob[0])
        gland_4class = np.argmax(full_gland_prob, axis=0)

        results["gland"] = {
            "instances": gland_inst,
            "binary_mask": gland_bin,
            "class4_map": gland_4class,
            "probability": gland_prob_2d,
            "full_prob": full_gland_prob,
            "colorized_instances": colorize_instance_mask(gland_inst),
            "colorized_4class": colorize_4class_map(gland_4class),
        }

    # 4. Stitch Shared Cell Head
    if len(patch_cell_probs) == len(coords):
        full_cell_prob = stitch_multiclass_probability_map(
            patch_probs=patch_cell_probs,
            coordinates=coords,
            orig_shape=orig_shape,
            padded_shape=padded_shape,
        )
        cell_min_size = resolve_min_instance_size("monuseg", default=min_instance_size)
        cell_inst = class4_to_instances(full_cell_prob, min_size=cell_min_size)
        cell_inst = filter_small_instances(cell_inst, min_size=cell_min_size)
        cell_bin = (cell_inst > 0).astype(np.uint8)
        cell_prob_2d = full_cell_prob[1] + full_cell_prob[2] if full_cell_prob.shape[0] >= 3 else (1.0 - full_cell_prob[0])
        cell_4class = np.argmax(full_cell_prob, axis=0)
        if cell_bin.any():
            cell_4class[cell_bin == 0] = 0

        results["cell"] = {
            "instances": cell_inst,
            "binary_mask": cell_bin,
            "class4_map": cell_4class,
            "probability": cell_prob_2d,
            "full_prob": full_cell_prob,
            "colorized_instances": colorize_instance_mask(cell_inst),
            "colorized_4class": colorize_4class_map(cell_4class),
        }

    # 5. Stitch MoNuSAC Phenotype Classification Head
    if len(patch_class_probs) == len(coords):
        full_cls_prob = stitch_multiclass_probability_map(
            patch_probs=patch_class_probs,
            coordinates=coords,
            orig_shape=orig_shape,
            padded_shape=padded_shape,
        )
        cell_bin = results["cell"]["binary_mask"] if "cell" in results else np.ones((orig_h, orig_w), dtype=np.uint8)
        cell_inst = results["cell"]["instances"] if "cell" in results else np.zeros((orig_h, orig_w), dtype=np.int32)

        pred_class_masks, pheno_color, instance_to_class = assign_instance_classes_by_majority_vote(
            instances=cell_inst,
            cls_prob=full_cls_prob,
            num_classes=4,
            binary_mask=cell_bin,
        )

        results["phenotype"] = {
            "full_prob": full_cls_prob,
            "class_masks": pred_class_masks,
            "colorized_classes": pheno_color,
            "instance_to_class": instance_to_class,
        }

    return results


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

            if ds == "tnbc":
                metrics = compute_tnbc_metrics(
                    pred_binary=pred_bin,
                    gt_binary=meta["gt_binary"],
                    pred_instance=pred_inst,
                    gt_instance=meta["gt_instance"],
                )
            else:
                metrics = compute_binary_metrics(
                    pred_binary=pred_bin,
                    gt_binary=meta["gt_binary"],
                    pred_instance=pred_inst,
                    gt_instance=meta["gt_instance"],
                )
            metrics["id"] = meta["id"]
            sample_results.append(metrics)

            # Save predictions & visual outputs based on binary training task
            save_image_safe(pred_dir / f"{meta['id']}_pred_binary.png", pred_bin * 255)
            save_image_safe(pred_dir / f"{meta['id']}_pred_instances.png", colorize_instance_mask(pred_inst))
            save_image_safe(pred_dir / f"{meta['id']}_pred_instances_raw.png", pred_inst.astype(np.uint16))
            save_image_safe(pred_dir / f"{meta['id']}_prob_map.png", colorize_probability_map(full_prob))

            overlay = create_tp_fp_fn_overlay(img_np, meta["gt_binary"], pred_bin)
            save_image_safe(pred_dir / f"{meta['id']}_overlay.png", overlay)
            panel = create_comparison_panel(img_np, meta["gt_binary"], pred_bin, overlay)
            save_image_safe(pred_dir / f"{meta['id']}_panel.png", panel)

            # Per-image reporting to console
            extra_msg = f" | AJI+: {metrics['AJI_Plus']:.4f} | InstDice: {metrics['Instance_Dice']:.4f}" if ds == "tnbc" else ""
            print(
                f"  [{idx:3d}/{len(samples)}] {meta['id']} ({orig_shape[0]}x{orig_shape[1]}) "
                f"-> Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                f"AJI: {metrics['AJI']:.4f} | PQ: {metrics['PQ']:.4f}{extra_msg}"
            )

    summary = {
        "dataset": ds,
        "num_samples": len(sample_results),
        "mean_dice": float(np.mean([r["Dice"] for r in sample_results])) if sample_results else 0.0,
        "mean_iou": float(np.mean([r["IoU"] for r in sample_results])) if sample_results else 0.0,
        "mean_aji": float(np.mean([r["AJI"] for r in sample_results])) if sample_results else 0.0,
        "mean_pq": float(np.mean([r["PQ"] for r in sample_results])) if sample_results else 0.0,
    }
    if ds == "tnbc" and sample_results:
        summary["mean_aji_plus"] = float(np.mean([r.get("AJI_Plus", r.get("aji_plus", 0.0)) for r in sample_results]))
        summary["mean_dq"] = float(np.mean([r.get("DQ", r.get("dq", 0.0)) for r in sample_results]))
        summary["mean_sq"] = float(np.mean([r.get("SQ", r.get("sq", 0.0)) for r in sample_results]))
        summary["mean_instance_dice"] = float(np.mean([r.get("Instance_Dice", r.get("instance_dice", 0.0)) for r in sample_results]))

    if sample_results:
        df = pd.DataFrame(sample_results)
        df.to_csv(save_path / "sample_metrics.csv", index=False)
        pd.DataFrame([summary]).to_csv(save_path / "summary_metrics.csv", index=False)

    if ds == "tnbc":
        print(f"\n[TNBC] Evaluation Complete ({summary['num_samples']} samples):")
        print(f"  Mean Dice: {summary['mean_dice']:.4f} | Mean IoU: {summary['mean_iou']:.4f} | Mean AJI: {summary['mean_aji']:.4f} | Mean AJI+: {summary.get('mean_aji_plus', 0.0):.4f} | Mean PQ: {summary['mean_pq']:.4f}")
    else:
        print(f"\n[{ds.upper()}] Evaluation Complete ({summary['num_samples']} samples):")
        print(f"  Mean Dice: {summary['mean_dice']:.4f} | Mean IoU: {summary['mean_iou']:.4f} | Mean AJI: {summary['mean_aji']:.4f} | Mean PQ: {summary['mean_pq']:.4f}")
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
            discrete_3class = np.argmax(full_probs, axis=0)
            if pred_bin.any():
                discrete_3class[pred_bin == 0] = 0

            if ds == "tnbc":
                metrics = compute_tnbc_metrics(
                    pred_binary=pred_bin,
                    gt_binary=meta["gt_binary"],
                    pred_instance=pred_inst,
                    gt_instance=meta["gt_instance"],
                )
            else:
                metrics = compute_binary_metrics(
                    pred_binary=pred_bin,
                    gt_binary=meta["gt_binary"],
                    pred_instance=pred_inst,
                    gt_instance=meta["gt_instance"],
                )
            metrics["id"] = meta["id"]
            sample_results.append(metrics)

            save_image_safe(pred_dir / f"{meta['id']}_3class_map.png", colorize_3class_map(discrete_3class))
            save_image_safe(pred_dir / f"{meta['id']}_pred_instances.png", colorize_instance_mask(pred_inst))
            save_image_safe(pred_dir / f"{meta['id']}_pred_instances_raw.png", pred_inst.astype(np.uint16))
            save_image_safe(pred_dir / f"{meta['id']}_pred_binary.png", pred_bin * 255)

            overlay = create_tp_fp_fn_overlay(img_np, meta["gt_binary"], pred_bin)
            save_image_safe(pred_dir / f"{meta['id']}_overlay.png", overlay)
            panel = create_comparison_panel(img_np, meta["gt_binary"], pred_bin, overlay)
            save_image_safe(pred_dir / f"{meta['id']}_panel.png", panel)

            extra_msg = f" | AJI+: {metrics['AJI_Plus']:.4f} | InstDice: {metrics['Instance_Dice']:.4f}" if ds == "tnbc" else ""
            print(
                f"  [{idx:3d}/{len(samples)}] {meta['id']} ({orig_shape[0]}x{orig_shape[1]}) "
                f"-> Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                f"AJI: {metrics['AJI']:.4f} | PQ: {metrics['PQ']:.4f}{extra_msg}"
            )

    summary = {
        "dataset": ds,
        "num_samples": len(sample_results),
        "mean_dice": float(np.mean([r["Dice"] for r in sample_results])) if sample_results else 0.0,
        "mean_iou": float(np.mean([r["IoU"] for r in sample_results])) if sample_results else 0.0,
        "mean_aji": float(np.mean([r["AJI"] for r in sample_results])) if sample_results else 0.0,
        "mean_pq": float(np.mean([r["PQ"] for r in sample_results])) if sample_results else 0.0,
    }
    if ds == "tnbc" and sample_results:
        summary["mean_aji_plus"] = float(np.mean([r.get("AJI_Plus", r.get("aji_plus", 0.0)) for r in sample_results]))
        summary["mean_dq"] = float(np.mean([r.get("DQ", r.get("dq", 0.0)) for r in sample_results]))
        summary["mean_sq"] = float(np.mean([r.get("SQ", r.get("sq", 0.0)) for r in sample_results]))
        summary["mean_instance_dice"] = float(np.mean([r.get("Instance_Dice", r.get("instance_dice", 0.0)) for r in sample_results]))

    if sample_results:
        df = pd.DataFrame(sample_results)
        df.to_csv(save_path / "sample_metrics.csv", index=False)
        pd.DataFrame([summary]).to_csv(save_path / "summary_metrics.csv", index=False)

    if ds == "tnbc":
        print(f"\n[TNBC] Evaluation Complete ({summary['num_samples']} samples):")
        print(f"  Mean Dice: {summary['mean_dice']:.4f} | Mean IoU: {summary['mean_iou']:.4f} | Mean AJI: {summary['mean_aji']:.4f} | Mean AJI+: {summary.get('mean_aji_plus', 0.0):.4f} | Mean PQ: {summary['mean_pq']:.4f}")
    else:
        print(f"\n[{ds.upper()}] 3-Class J Evaluation Complete ({summary['num_samples']} samples):")
        print(f"  Mean Dice: {summary['mean_dice']:.4f} | Mean IoU: {summary['mean_iou']:.4f} | Mean AJI: {summary['mean_aji']:.4f} | Mean PQ: {summary['mean_pq']:.4f}")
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
            discrete_4class = np.argmax(full_probs, axis=0)
            if pred_bin.any():
                discrete_4class[pred_bin == 0] = 0

            if ds == "tnbc":
                metrics = compute_tnbc_metrics(
                    pred_binary=pred_bin,
                    gt_binary=meta["gt_binary"],
                    pred_instance=pred_inst,
                    gt_instance=meta["gt_instance"],
                )
            else:
                metrics = compute_binary_metrics(
                    pred_binary=pred_bin,
                    gt_binary=meta["gt_binary"],
                    pred_instance=pred_inst,
                    gt_instance=meta["gt_instance"],
                )
            metrics["id"] = meta["id"]
            sample_results.append(metrics)

            # Save task-specific 4-class predictions and visual panels
            save_image_safe(pred_dir / f"{meta['id']}_4class_map.png", colorize_4class_map(discrete_4class))
            save_image_safe(pred_dir / f"{meta['id']}_pred_instances.png", colorize_instance_mask(pred_inst))
            save_image_safe(pred_dir / f"{meta['id']}_pred_instances_raw.png", pred_inst.astype(np.uint16))
            save_image_safe(pred_dir / f"{meta['id']}_pred_binary.png", pred_bin * 255)

            if full_probs.shape[0] >= 4:
                ch_panel = visualize_4channel_probabilities(full_probs)
                save_image_safe(pred_dir / f"{meta['id']}_4channel_panel.png", ch_panel)

            overlay = create_tp_fp_fn_overlay(img_np, meta["gt_binary"], pred_bin)
            save_image_safe(pred_dir / f"{meta['id']}_overlay.png", overlay)
            panel = create_comparison_panel(img_np, meta["gt_binary"], pred_bin, overlay)
            save_image_safe(pred_dir / f"{meta['id']}_panel.png", panel)

            # Per-image reporting to console
            extra_msg = f" | AJI+: {metrics['AJI_Plus']:.4f} | InstDice: {metrics['Instance_Dice']:.4f}" if ds == "tnbc" else ""
            print(
                f"  [{idx:3d}/{len(samples)}] {meta['id']} ({orig_shape[0]}x{orig_shape[1]}) "
                f"-> Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                f"AJI: {metrics['AJI']:.4f} | PQ: {metrics['PQ']:.4f}{extra_msg}"
            )

    summary = {
        "dataset": ds,
        "num_samples": len(sample_results),
        "mean_dice": float(np.mean([r["Dice"] for r in sample_results])) if sample_results else 0.0,
        "mean_iou": float(np.mean([r["IoU"] for r in sample_results])) if sample_results else 0.0,
        "mean_aji": float(np.mean([r["AJI"] for r in sample_results])) if sample_results else 0.0,
        "mean_pq": float(np.mean([r["PQ"] for r in sample_results])) if sample_results else 0.0,
    }
    if ds == "tnbc" and sample_results:
        summary["mean_aji_plus"] = float(np.mean([r.get("AJI_Plus", r.get("aji_plus", 0.0)) for r in sample_results]))
        summary["mean_dq"] = float(np.mean([r.get("DQ", r.get("dq", 0.0)) for r in sample_results]))
        summary["mean_sq"] = float(np.mean([r.get("SQ", r.get("sq", 0.0)) for r in sample_results]))
        summary["mean_instance_dice"] = float(np.mean([r.get("Instance_Dice", r.get("instance_dice", 0.0)) for r in sample_results]))

    if sample_results:
        df = pd.DataFrame(sample_results)
        df.to_csv(save_path / "sample_metrics.csv", index=False)
        pd.DataFrame([summary]).to_csv(save_path / "summary_metrics.csv", index=False)

    if ds == "tnbc":
        print(f"\n[TNBC] Evaluation Complete ({summary['num_samples']} samples):")
        print(f"  Mean Dice: {summary['mean_dice']:.4f} | Mean IoU: {summary['mean_iou']:.4f} | Mean AJI: {summary['mean_aji']:.4f} | Mean AJI+: {summary.get('mean_aji_plus', 0.0):.4f} | Mean PQ: {summary['mean_pq']:.4f}")
    else:
        print(f"\n[{ds.upper()}] 4-Class J Evaluation Complete ({summary['num_samples']} samples):")
        print(f"  Mean Dice: {summary['mean_dice']:.4f} | Mean IoU: {summary['mean_iou']:.4f} | Mean AJI: {summary['mean_aji']:.4f} | Mean PQ: {summary['mean_pq']:.4f}")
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

            for i in range(0, len(patches), batch_size):
                chunk = patches[i : i + batch_size].to(device)
                try:
                    raw_out = model(chunk, task=task_key)
                except TypeError:
                    raw_out = model(chunk)

                seg, _, flow = extract_model_outputs(raw_out, task=task_key, return_flow=True)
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

            if ds == "tnbc":
                metrics = compute_tnbc_metrics(
                    pred_binary=pred_bin,
                    gt_binary=meta["gt_binary"],
                    pred_instance=pred_inst,
                    gt_instance=meta["gt_instance"],
                )
            else:
                metrics = compute_binary_metrics(
                    pred_binary=pred_bin,
                    gt_binary=meta["gt_binary"],
                    pred_instance=pred_inst,
                    gt_instance=meta["gt_instance"],
                )
            metrics["id"] = meta["id"]
            sample_results.append(metrics)

            # Save task-specific flow predictions and visual panels
            save_image_safe(pred_dir / f"{meta['id']}_pred_flow.png", colorize_flow_field(clean_flow, bg_mask=(pred_bin == 0)))
            save_image_safe(pred_dir / f"{meta['id']}_pred_flow_all.png", colorize_flow_field(clean_flow, bg_mask=None))
            save_image_safe(pred_dir / f"{meta['id']}_pred_instances.png", colorize_instance_mask(pred_inst))
            save_image_safe(pred_dir / f"{meta['id']}_pred_instances_raw.png", pred_inst.astype(np.uint16))
            save_image_safe(pred_dir / f"{meta['id']}_pred_binary.png", pred_bin * 255)
            save_image_safe(pred_dir / f"{meta['id']}_prob_map.png", colorize_probability_map(full_prob))

            overlay = create_tp_fp_fn_overlay(img_np, meta["gt_binary"], pred_bin)
            save_image_safe(pred_dir / f"{meta['id']}_overlay.png", overlay)
            panel = create_comparison_panel(img_np, meta["gt_binary"], pred_bin, overlay)
            save_image_safe(pred_dir / f"{meta['id']}_panel.png", panel)

            # Per-image reporting to console
            extra_msg = f" | AJI+: {metrics['AJI_Plus']:.4f} | InstDice: {metrics['Instance_Dice']:.4f}" if ds == "tnbc" else ""
            print(
                f"  [{idx:3d}/{len(samples)}] {meta['id']} ({orig_shape[0]}x{orig_shape[1]}) "
                f"-> Dice: {metrics['Dice']:.4f} | IoU: {metrics['IoU']:.4f} | "
                f"AJI: {metrics['AJI']:.4f} | PQ: {metrics['PQ']:.4f}{extra_msg}"
            )

    summary = {
        "dataset": ds,
        "num_samples": len(sample_results),
        "mean_dice": float(np.mean([r["Dice"] for r in sample_results])) if sample_results else 0.0,
        "mean_iou": float(np.mean([r["IoU"] for r in sample_results])) if sample_results else 0.0,
        "mean_aji": float(np.mean([r["AJI"] for r in sample_results])) if sample_results else 0.0,
        "mean_pq": float(np.mean([r["PQ"] for r in sample_results])) if sample_results else 0.0,
    }
    if ds == "tnbc" and sample_results:
        summary["mean_aji_plus"] = float(np.mean([r.get("AJI_Plus", r.get("aji_plus", 0.0)) for r in sample_results]))
        summary["mean_dq"] = float(np.mean([r.get("DQ", r.get("dq", 0.0)) for r in sample_results]))
        summary["mean_sq"] = float(np.mean([r.get("SQ", r.get("sq", 0.0)) for r in sample_results]))
        summary["mean_instance_dice"] = float(np.mean([r.get("Instance_Dice", r.get("instance_dice", 0.0)) for r in sample_results]))

    if sample_results:
        df = pd.DataFrame(sample_results)
        df.to_csv(save_path / "sample_metrics.csv", index=False)
        pd.DataFrame([summary]).to_csv(save_path / "summary_metrics.csv", index=False)

    if ds == "tnbc":
        print(f"\n[TNBC] Evaluation Complete ({summary['num_samples']} samples):")
        print(f"  Mean Dice: {summary['mean_dice']:.4f} | Mean IoU: {summary['mean_iou']:.4f} | Mean AJI: {summary['mean_aji']:.4f} | Mean AJI+: {summary.get('mean_aji_plus', 0.0):.4f} | Mean PQ: {summary['mean_pq']:.4f}")
    else:
        print(f"\n[{ds.upper()}] Flow Evaluation Complete ({summary['num_samples']} samples):")
        print(f"  Mean Dice: {summary['mean_dice']:.4f} | Mean IoU: {summary['mean_iou']:.4f} | Mean AJI: {summary['mean_aji']:.4f} | Mean PQ: {summary['mean_pq']:.4f}")
    print(f"  All prediction images saved to: {pred_dir.resolve()}\n")
    return {"samples": sample_results, "summary": summary}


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
    flow_method = (config.get("test", {}).get("flow_method") if config else None) or "flow_cut"

    sample_results = []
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

            if full_seg.shape[0] == 4:
                pred_inst = j4_reconstruct_instances(full_seg, min_size=min_inst_size, is_gland=False)
                pred_inst = filter_small_instances(pred_inst, min_size=min_inst_size)
                pred_bin = (pred_inst > 0).astype(np.uint8)
            elif full_seg.shape[0] == 3:
                pred_inst = j3_reconstruct_instances(full_seg, min_size=min_inst_size, is_gland=False)
                pred_inst = filter_small_instances(pred_inst, min_size=min_inst_size)
                pred_bin = (pred_inst > 0).astype(np.uint8)
            elif len(flow_patches) > 0 and ("flow" in approach or full_seg.shape[0] <= 2):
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

            metrics = compute_binary_metrics(
                pred_binary=pred_bin,
                gt_binary=meta["gt_binary"],
                pred_instance=pred_inst,
                gt_instance=meta["gt_instance"],
            )

            if "gt_class_masks" in meta:
                cell_metrics = compute_monusac_cell_metrics(
                    pred_class_masks=pred_class_masks,
                    gt_class_masks=meta["gt_class_masks"],
                    gt_class_instances=meta.get("gt_class_instances"),
                )
                metrics.update(cell_metrics)

            metrics["id"] = meta["id"]
            sample_results.append(metrics)

            # Save task-specific phenotype predictions and per-class masks
            save_image_safe(pred_dir / f"{meta['id']}_pred_phenotypes.png", pheno_color)
            save_image_safe(pred_dir / f"{meta['id']}_pred_instances.png", colorize_instance_mask(pred_inst))
            save_image_safe(pred_dir / f"{meta['id']}_pred_instances_raw.png", pred_inst.astype(np.uint16))
            save_image_safe(pred_dir / f"{meta['id']}_pred_binary.png", pred_bin * 255)

            # Per-class phenotype binary masks
            save_image_safe(pred_dir / f"{meta['id']}_class_epithelial.png", pred_class_masks[0] * 255)
            save_image_safe(pred_dir / f"{meta['id']}_class_lymphocyte.png", pred_class_masks[1] * 255)
            save_image_safe(pred_dir / f"{meta['id']}_class_neutrophil.png", pred_class_masks[2] * 255)
            save_image_safe(pred_dir / f"{meta['id']}_class_macrophage.png", pred_class_masks[3] * 255)

            overlay = create_tp_fp_fn_overlay(img_np, meta["gt_binary"], pred_bin)
            save_image_safe(pred_dir / f"{meta['id']}_overlay.png", overlay)
            gt_pheno_rgb = colorize_multiclass_mask(meta.get("gt_class_masks", np.zeros((4, orig_shape[0], orig_shape[1]))))
            panel = create_monusac_dataset_panel(
                image=img_np,
                gt_inst=meta["gt_instance"],
                pred_inst=pred_inst,
                overlay=overlay,
                gt_pheno_rgb=gt_pheno_rgb,
                pred_pheno_rgb=pheno_color,
            )
            save_image_safe(pred_dir / f"{meta['id']}_monusac_panel.png", panel)

            # Per-image reporting to console
            print(
                f"  [{idx:3d}/{len(samples)}] {meta['id']} ({orig_shape[0]}x{orig_shape[1]}) "
                f"-> Nuclear Dice: {metrics['Dice']:.4f} | AJI: {metrics['AJI']:.4f} | PQ: {metrics['PQ']:.4f} "
                f"| Pheno Dice: {metrics.get('mean_class_dice', 0.0):.4f} | Pheno AJI: {metrics.get('mean_class_aji', 0.0):.4f}"
            )

    summary = {
        "dataset": ds,
        "num_samples": len(sample_results),
        "mean_dice": float(np.mean([r["Dice"] for r in sample_results])) if sample_results else 0.0,
        "mean_iou": float(np.mean([r["IoU"] for r in sample_results])) if sample_results else 0.0,
        "mean_aji": float(np.mean([r["AJI"] for r in sample_results])) if sample_results else 0.0,
        "mean_pq": float(np.mean([r["PQ"] for r in sample_results])) if sample_results else 0.0,
    }
    if sample_results and "mean_class_dice" in sample_results[0]:
        summary["mean_class_dice"] = float(np.mean([r["mean_class_dice"] for r in sample_results]))
        summary["mean_class_iou"] = float(np.mean([r["mean_class_iou"] for r in sample_results]))
        summary["mean_class_aji"] = float(np.mean([r["mean_class_aji"] for r in sample_results]))
        summary["mean_class_pq"] = float(np.mean([r["mean_class_pq"] for r in sample_results]))

    if sample_results:
        df = pd.DataFrame(sample_results)
        df.to_csv(save_path / "sample_metrics.csv", index=False)
        pd.DataFrame([summary]).to_csv(save_path / "summary_metrics.csv", index=False)

    print(f"\n[{ds.upper()}] Phenotype Evaluation Complete ({summary['num_samples']} samples):")
    print(f"  Overall Nuclear Dice: {summary['mean_dice']:.4f} | AJI: {summary['mean_aji']:.4f} | PQ: {summary['mean_pq']:.4f}")
    if "mean_class_dice" in summary:
        print(f"  Mean Phenotype Dice: {summary['mean_class_dice']:.4f} | Phenotype AJI: {summary['mean_class_aji']:.4f} | Phenotype PQ: {summary['mean_class_pq']:.4f}")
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
    if "flow" in approach or "hovernet" in approach:
        seg_eval_fn = evaluate_flow_dataset
    elif "3class" in approach or "3_class" in approach:
        seg_eval_fn = evaluate_3class_j_dataset
    elif approach in ("binary", "single", "single_channel"):
        seg_eval_fn = evaluate_binary_dataset
    else:
        seg_eval_fn = evaluate_4class_j_dataset

    # 1. GLaS Gland Head Evaluation
    if "glas" in datasets:
        print("\n=======================================================")
        print("          MULTI-TASK EVALUATION: [1/3] GLaS            ")
        print("=======================================================")
        g_save = save_base / "glas"
        glas_res = seg_eval_fn(
            model=model,
            dataset_name="glas",
            device=device,
            config=config,
            data_dir=glas_data_dir,
            patch_size=patch_size,
            stride=stride,
            batch_size=batch_size,
            save_dir=g_save,
            save_visuals=save_visuals,
            task_name="glas",
        )
        results["glas"] = glas_res

    # 2. MoNuSeg Cell Nuclei Head Evaluation (and automatic TNBC cross-dataset evaluation)
    if "monuseg" in datasets:
        print("\n=======================================================")
        print("         MULTI-TASK EVALUATION: [2/3] MoNuSeg          ")
        print("=======================================================")
        m_save = save_base / "monuseg"
        monuseg_res = seg_eval_fn(
            model=model,
            dataset_name="monuseg",
            device=device,
            config=config,
            data_dir=monuseg_data_dir,
            patch_size=patch_size,
            stride=stride,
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
            print("     CROSS-DATASET EVALUATION: TNBC (Shared Cell Head) ")
            print("=======================================================")
            t_save = save_base / "tnbc"
            try:
                tnbc_res = seg_eval_fn(
                    model=model,
                    dataset_name="tnbc",
                    device=device,
                    config=config,
                    data_dir=resolved_tnbc,
                    patch_size=patch_size,
                    stride=stride,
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
        print("         MULTI-TASK EVALUATION: [3/3] MoNuSAC          ")
        print("=======================================================")
        s_save = save_base / "monusac"
        monusac_res = evaluate_phenotype_dataset(
            model=model,
            dataset_name="monusac",
            device=device,
            config=config,
            data_dir=monusac_data_dir,
            patch_size=patch_size,
            stride=stride,
            batch_size=batch_size,
            save_dir=s_save,
            save_visuals=save_visuals,
            task_name="monusac",
        )
        results["monusac"] = monusac_res

    print("\n=======================================================")
    print("           MULTI-TASK EVALUATION SUMMARY               ")
    print("=======================================================")
    summary_rows = []
    for d_name, d_res in results.items():
        s = d_res.get("summary", {})
        row = {
            "dataset": d_name.upper(),
            "samples": s.get("num_samples", 0),
            "Dice": s.get("mean_dice", 0.0),
            "IoU": s.get("mean_iou", 0.0),
            "AJI": s.get("mean_aji", 0.0),
            "PQ": s.get("mean_pq", 0.0),
        }
        if "mean_aji_plus" in s:
            row["AJI_Plus"] = s["mean_aji_plus"]
        if "mean_instance_dice" in s:
            row["Instance_Dice"] = s["mean_instance_dice"]
        if "mean_class_dice" in s:
            row["Phenotype_Dice"] = s["mean_class_dice"]
            row["Phenotype_AJI"] = s["mean_class_aji"]
        summary_rows.append(row)
        extra = f" | AJI+: {row.get('AJI_Plus', 0.0):.4f}" if "AJI_Plus" in row else ""
        print(f"[{row['dataset']}] ({row['samples']} samples) -> Dice: {row['Dice']:.4f} | IoU: {row['IoU']:.4f} | AJI: {row['AJI']:.4f} | PQ: {row['PQ']:.4f}{extra}")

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
    "extract_model_outputs",
    "load_model_for_evaluation",
    "colorize_instance_mask",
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
