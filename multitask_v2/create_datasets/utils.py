# create_datasets/utils.py
"""
Central Utilities for Dataset Creation, Training Preparation, and Patchification.
Provides unified, lean functions to read images, parse masks, compute instance SDFs,
calculate Omnipose HV flow maps, generate JCell 3-class/4-class semantic targets, and save/load full and patch data.
"""

from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple, Union
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, find_objects

try:
    from jcell import jcell_inst2sem2D
except ImportError:
    jcell_inst2sem2D = None

from omnipose_flow_generator import generate_omnipose_flows

MONUSAC_CLASS_TO_IDX = {
    "epithelial": 0,
    "lymphocyte": 1,
    "neutrophil": 2,
    "macrophage": 3,
}


def read_image(path: Union[str, Path]) -> np.ndarray:
    """Reads any image format (.bmp, .tif, .tiff, .png, .jpg, .svs) into RGB uint8 [H, W, 3]."""
    path = Path(path)
    if path.suffix.lower() == ".svs":
        try:
            import tifffile
            arr = tifffile.imread(str(path))
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            elif arr.ndim == 3 and arr.shape[2] >= 3:
                arr = arr[..., :3]
            elif arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] > 4:
                arr = np.transpose(arr[:3], (1, 2, 0))
            return np.ascontiguousarray(arr, dtype=np.uint8)
        except Exception:
            pass
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def read_ambiguous_mask(path: Union[str, Path], shape: Tuple[int, int]) -> np.ndarray:
    """
    Parses MoNuSAC XML 'Ambiguous' annotation polygons into a boolean [H, W] mask.
    Returns an all-False boolean mask if no Ambiguous annotations are present or path is not XML.
    """
    height, width = shape
    ambiguous = np.zeros((height, width), dtype=np.uint8)
    path = Path(path)
    if path.suffix.lower() != ".xml" or not path.exists():
        return ambiguous.astype(bool)

    tree = ET.parse(path)
    root = tree.getroot()
    for annotation in root.findall(".//Annotation"):
        is_ambiguous = any(
            attr.attrib.get("Name", "").strip().lower() == "ambiguous"
            for attr in annotation.findall(".//Attribute")
        )
        if not is_ambiguous:
            continue
        for region in annotation.findall(".//Region"):
            points = [
                [int(round(float(v.attrib["X"]))), int(round(float(v.attrib["Y"])))]
                for v in region.iter("Vertex")
            ]
            if len(points) >= 3:
                cv2.fillPoly(ambiguous, [np.array(points, dtype=np.int32)], color=1)
    return ambiguous.astype(bool)


def read_mask(path: Union[str, Path], shape: Optional[Tuple[int, int]] = None) -> np.ndarray:
    """
    Reads an instance mask or parses an XML annotation file:
      - Image file (.bmp, .png, etc.): returns [H, W] int32 instance mask.
      - XML file:
        * If cell class attributes are found (MoNuSAC): returns [4, H, W] int32 instance mask.
        * If standard polygon regions without class attributes (MoNuSeg): returns [H, W] int32 instance mask.
    """
    path = Path(path)
    ext = path.suffix.lower()

    if ext in [".bmp", ".png", ".jpg", ".tif", ".tiff"]:
        with Image.open(path) as img:
            return np.asarray(img, dtype=np.int32)

    if ext == ".xml":
        if shape is None:
            raise ValueError(f"Shape (height, width) must be provided to parse XML mask: {path}")
        height, width = shape
        tree = ET.parse(path)
        root = tree.getroot()

        # Check for MoNuSAC multi-class annotations
        has_classes = any(
            attr.attrib.get("Name", "").strip().lower() in MONUSAC_CLASS_TO_IDX
            for attr in root.findall(".//Attribute")
        )

        if has_classes:
            mask_4ch = np.zeros((4, height, width), dtype=np.int32)
            for annotation in root.findall(".//Annotation"):
                class_idx = None
                for attr in annotation.findall(".//Attribute"):
                    attr_name = attr.attrib.get("Name", "").strip().lower()
                    if attr_name in MONUSAC_CLASS_TO_IDX:
                        class_idx = MONUSAC_CLASS_TO_IDX[attr_name]
                        break
                if class_idx is None:
                    continue

                instance_id = 1
                for region in annotation.findall(".//Region"):
                    points = [
                        [int(round(float(v.attrib["X"]))), int(round(float(v.attrib["Y"])))]
                        for v in region.iter("Vertex")
                    ]
                    if len(points) >= 3:
                        cv2.fillPoly(mask_4ch[class_idx], [np.array(points, dtype=np.int32)], color=instance_id)
                        instance_id += 1
            return mask_4ch

        # Standard single-channel instance mask (MoNuSeg)
        mask = np.zeros((height, width), dtype=np.int32)
        instance_id = 1
        for region in root.iter("Region"):
            vertices = region.find("Vertices")
            if vertices is None:
                continue
            points = [
                [int(round(float(v.attrib["X"]))), int(round(float(v.attrib["Y"])))]
                for v in vertices.findall("Vertex")
            ]
            if len(points) >= 3:
                cv2.fillPoly(mask, [np.array(points, dtype=np.int32)], color=instance_id)
                instance_id += 1
        return mask

    raise ValueError(f"Unsupported mask format: {path}")


def merge_to_unified_instance_mask(mask_4ch: np.ndarray) -> np.ndarray:
    """Merges a [4, H, W] multi-class instance mask into a unified [H, W] int32 mask with unique IDs 1..N."""
    unified = np.zeros(mask_4ch.shape[1:], dtype=np.int32)
    next_id = 1
    for c in range(mask_4ch.shape[0]):
        c_mask = mask_4ch[c]
        uids = np.unique(c_mask)
        for uid in uids[uids > 0]:
            unified[c_mask == uid] = next_id
            next_id += 1
    return unified


def compute_instance_boundary_maps(
    instance_mask: np.ndarray,
    thickness: int = 1,
) -> np.ndarray:
    """
    Computes binary boundary ground truth maps calculated strictly per-instance.
    
    For each distinct instance i in instance_mask:
      - Extracts the single-instance binary mask: M_i = (instance_mask == i)
      - Computes its morphological erosion: E_i = erode(M_i)
      - Calculates its true 1-pixel (or thickness-wide) boundary: B_i = M_i and not E_i
    Aggregates all per-instance boundaries into a single unified boundary map:
      - B = Union_i(B_i) as uint8 {0, 1} array [H, W] (or [4, H, W] for 4-channel MoNuSAC).
    
    This guarantees that adjacent touching instances maintain their distinct instance boundaries
    without boundary cancellation or merger artifacts.

    Args:
        instance_mask: 2D integer array [H, W] of instance IDs, or 4D/3D [4, H, W] for MoNuSAC.
        thickness: Boundary thickness in pixels (default: 1).

    Returns:
        np.ndarray: uint8 array {0, 1} of shape [H, W] (or [4, H, W]) indicating instance boundaries.
    """
    if instance_mask.ndim == 3 and instance_mask.shape[0] == 4:
        boundary_4ch = np.zeros_like(instance_mask, dtype=np.uint8)
        for c in range(4):
            boundary_4ch[c] = compute_instance_boundary_maps(instance_mask[c], thickness=thickness)
        return boundary_4ch

    H, W = instance_mask.shape[:2]
    boundary_map = np.zeros((H, W), dtype=np.uint8)

    unique_ids = np.unique(instance_mask)
    unique_ids = unique_ids[unique_ids > 0]
    if len(unique_ids) == 0:
        return boundary_map

    slices = find_objects(instance_mask)
    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

    for inst_id in unique_ids:
        sl = slices[inst_id - 1] if (inst_id - 1 < len(slices)) else None
        if sl is None:
            inst_binary = (instance_mask == inst_id)
            if not np.any(inst_binary):
                continue
            pad_inst = np.pad(inst_binary, thickness, mode="constant", constant_values=0)
            eroded = cv2.erode(pad_inst.astype(np.uint8), kernel, iterations=thickness)[thickness:-thickness, thickness:-thickness]
            b_inst = inst_binary & (eroded == 0)
            boundary_map[b_inst] = 1
            continue

        inst_crop = (instance_mask[sl] == inst_id)
        if not np.any(inst_crop):
            continue

        pad_crop = np.pad(inst_crop, thickness, mode="constant", constant_values=0)
        eroded_crop = cv2.erode(pad_crop.astype(np.uint8), kernel, iterations=thickness)[thickness:-thickness, thickness:-thickness]
        b_crop = inst_crop & (eroded_crop == 0)

        sub_bm = boundary_map[sl]
        sub_bm[b_crop] = 1
        boundary_map[sl] = sub_bm

    return boundary_map


def compute_instance_sdf(instance_mask: np.ndarray) -> np.ndarray:
    """
    Computes per-instance Signed Distance Field (SDF) [H, W]:
      - Removes touching 1-pixel contact boundaries between distinct adjacent instances,
        introducing an artificial gap seam so that touching behavior is strictly penalized.
      - Foreground interior distance is negative (< 0).
      - Boundary/border pixels are strictly zero (= 0.0).
      - Background exterior distance (including cleaved touching seams) is strictly positive (> 0).

    Args:
      instance_mask: [H, W] integer instance mask (or [4, H, W] for MoNuSAC).
    """
    if instance_mask.ndim == 3 and instance_mask.shape[0] == 4:
        instance_mask = merge_to_unified_instance_mask(instance_mask)

    h, w = instance_mask.shape[:2]
    foreground = instance_mask > 0
    if not np.any(foreground):
        return distance_transform_edt(~foreground).astype(np.float32)

    # 1. Detect and cleave 1-pixel touching boundary regions between distinct instances
    touching_seam = np.zeros((h, w), dtype=bool)
    for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        shifted = np.pad(instance_mask, ((max(0, dy), max(0, -dy)), (max(0, dx), max(0, -dx))), mode="constant")
        nbr = shifted[max(0, -dy):max(0, -dy) + h, max(0, -dx):max(0, -dx) + w]
        touching_seam |= (instance_mask > 0) & (nbr > 0) & (instance_mask != nbr)

    cleaved_instances = instance_mask.copy()
    cleaved_instances[touching_seam] = 0
    cleaved_fg = cleaved_instances > 0

    # 2. Outside background (including the cleaved touching seams): positive distance to nearest boundary
    sdf = distance_transform_edt(~cleaved_fg).astype(np.float32)

    # 3. Inside instances: strictly negative distance (< 0) from instance boundary
    unique_ids = np.unique(cleaved_instances)
    unique_ids = unique_ids[unique_ids > 0]
    slices = find_objects(cleaved_instances)

    kernel = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)

    for inst_id in unique_ids:
        sl = slices[inst_id - 1] if (inst_id - 1 < len(slices)) else None
        if sl is None:
            continue
        obj = (cleaved_instances[sl] == inst_id)
        if not np.any(obj):
            continue
        pad_obj = np.pad(obj, 1, mode="constant", constant_values=0)
        eroded = cv2.erode(pad_obj.astype(np.uint8), kernel, iterations=1)[1:-1, 1:-1]
        b_inst = obj & (eroded == 0)
        interior = obj & (~b_inst)
        if np.any(interior):
            pad_b = np.pad(b_inst, 1, mode="constant", constant_values=0)
            d_interior = distance_transform_edt(~pad_b)[1:-1, 1:-1]
            sdf_crop = sdf[sl]
            sdf_crop[interior] = -d_interior[interior]
            sdf[sl] = sdf_crop
        # Boundary pixels are exactly 0.0
        sdf_crop = sdf[sl]
        sdf_crop[b_inst] = 0.0
        sdf[sl] = sdf_crop

    return sdf.astype(np.float32)


def compute_inside_distance_and_hv(
    instance_mask: np.ndarray,
    pad: int = 1,
    per_instance: bool = True,
    smooth: bool = False,
    normalize: bool = True,
    use_gpu: bool = False,
    gaussian_sigma: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes inside distance/potential and vertical/horizontal flow maps using Omnipose.
    Returns:
      (dist_map, gy, gx) as [H, W] float32 arrays (gy = Fy [y-axis], gx = Fx [x-axis]).
    """
    if instance_mask.ndim == 3 and instance_mask.shape[0] == 4:
        instance_mask = merge_to_unified_instance_mask(instance_mask)

    out = generate_omnipose_flows(
        instance_mask.astype(np.int32),
        pad=pad,
        per_instance=per_instance,
        smooth=smooth,
        normalize=normalize,
        use_gpu=use_gpu,
        gaussian_sigma=gaussian_sigma,
    )
    return out["distance"], out["flow_yx"][0], out["flow_yx"][1]


def compute_hv_maps(
    instance_mask: np.ndarray,
    pad: int = 1,
    per_instance: bool = True,
    smooth: bool = False,
    normalize: bool = True,
    use_gpu: bool = False,
    gaussian_sigma: float = 0.0,
) -> np.ndarray:
    """
    Computes and stacks flow maps [2, H, W] in (y, x) convention:
      channel 0 = Fy (dy), channel 1 = Fx (dx), bounded in [-1.0, 1.0].
    """
    _, gy, gx = compute_inside_distance_and_hv(
        instance_mask,
        pad=pad,
        per_instance=per_instance,
        smooth=smooth,
        normalize=normalize,
        use_gpu=use_gpu,
        gaussian_sigma=gaussian_sigma,
    )
    return np.stack([gy, gx], axis=0).astype(np.float32)


def compute_3class_target(
    instance_mask: np.ndarray,
    se1_radius: int = 0,
    use_full_boundary: bool = False,
    boundary_thickness: int = 1,
) -> np.ndarray:
    """
    Computes 3-class semantic target map [H, W]:
      0: Background
      1: Cell/Gland Interior
      2: Touching regions between distinct instances (default, via JCell `se2_radius=0`),
         OR full per-instance boundaries when `use_full_boundary=True` (e.g. for GLaS J-Reg).
    """
    if instance_mask.ndim == 3 and instance_mask.shape[0] == 4:
        instance_mask = merge_to_unified_instance_mask(instance_mask)

    if not np.any(instance_mask > 0):
        return np.zeros(instance_mask.shape[:2], dtype=np.uint8)

    if use_full_boundary:
        fg = instance_mask > 0
        boundary = compute_instance_boundary_maps(instance_mask, thickness=boundary_thickness) > 0
        target_3c = np.zeros(instance_mask.shape[:2], dtype=np.uint8)
        target_3c[fg & (~boundary)] = 1
        target_3c[boundary] = 2
        return target_3c

    if jcell_inst2sem2D is None:
        raise ImportError("jcell is required to compute 3-class target masks. Please install jcell.")

    return jcell_inst2sem2D(
        instance_mask.astype(np.int32),
        se1_radius=int(se1_radius),
        se2_radius=0,
    ).astype(np.uint8)


def compute_4class_target(
    instance_mask: np.ndarray,
    se1_radius: int = 0,
    se2_radius: int = 7,
    use_full_boundary: bool = False,
    boundary_thickness: int = 1,
) -> np.ndarray:
    """
    Computes 4-class semantic target map [H, W] using JCell (`jcell_inst2sem2D`):
      0: Background
      1: Cell/Gland Interior
      2: Touching regions between distinct instances (default), OR full per-instance
         boundaries when `use_full_boundary=True` (e.g. for GLaS J-Reg).
      3: Inter-instance Gap via JCell closing residue (strictly between distinct instances)
    """
    if instance_mask.ndim == 3 and instance_mask.shape[0] == 4:
        instance_mask = merge_to_unified_instance_mask(instance_mask)

    if not np.any(instance_mask > 0):
        return np.zeros(instance_mask.shape[:2], dtype=np.uint8)

    if jcell_inst2sem2D is None:
        raise ImportError("jcell is required to compute 4-class target masks. Please install jcell.")

    target_4c = jcell_inst2sem2D(
        instance_mask.astype(np.int32),
        se1_radius=int(se1_radius),
        se2_radius=int(se2_radius),
    ).astype(np.uint8)

    # Filter gap pixels (class 3) to guarantee they lie strictly between distinct instances,
    # eliminating spurious gap pixels inside concavities/cave regions of a single instance.
    if np.any(target_4c == 3):
        unique_insts = np.unique(instance_mask)
        unique_insts = unique_insts[unique_insts > 0]
        if len(unique_insts) < 2:
            # Only one instance present; cannot have inter-instance gaps
            target_4c[target_4c == 3] = 0
        else:
            r = max(1, int(se2_radius))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
            inst_coverage = np.zeros(instance_mask.shape[:2], dtype=np.int16)
            slices = find_objects(instance_mask)

            for inst_id in unique_insts:
                sl = slices[inst_id - 1] if (inst_id - 1 < len(slices)) else None
                if sl is None:
                    continue
                y_start = max(0, sl[0].start - r)
                y_stop = min(instance_mask.shape[0], sl[0].stop + r)
                x_start = max(0, sl[1].start - r)
                x_stop = min(instance_mask.shape[1], sl[1].stop + r)
                sub_sl = (slice(y_start, y_stop), slice(x_start, x_stop))

                sub_mask = (instance_mask[sub_sl] == inst_id).astype(np.uint8)
                dilated_sub = cv2.dilate(sub_mask, kernel)
                inst_coverage[sub_sl] += (dilated_sub > 0)

            # A true gap pixel must be within closing reach (radius r) of >= 2 different instances
            is_multi_instance_gap = (target_4c == 3) & (inst_coverage >= 2)
            # Revert intra-instance cave/concavity gap pixels back to background (0)
            target_4c[(target_4c == 3) & (~is_multi_instance_gap)] = 0

    if use_full_boundary:
        fg = instance_mask > 0
        boundary = compute_instance_boundary_maps(instance_mask, thickness=boundary_thickness) > 0
        # Preserve class 0 (background) and class 3 (inter-instance gap in background);
        # partition all foreground pixels into class 1 (interior) and class 2 (full boundary).
        target_4c[fg & (~boundary)] = 1
        target_4c[boundary] = 2

    return target_4c


def save_full_sample(
    sample_dir: Union[str, Path],
    image: np.ndarray,
    mask: np.ndarray,
    sdf: Optional[np.ndarray] = None,
    hv_map: Optional[np.ndarray] = None,
    target_3class: Optional[np.ndarray] = None,
    target_4class: Optional[np.ndarray] = None,
    boundary_map: Optional[np.ndarray] = None,
) -> None:
    """Saves full-size numpy arrays for a single sample into sample_dir."""
    sample_dir = Path(sample_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)

    np.save(sample_dir / "image.npy", image)
    np.save(sample_dir / "mask.npy", mask)
    if sdf is not None:
        np.save(sample_dir / "sdf.npy", sdf)
    if hv_map is not None:
        np.save(sample_dir / "hv_map.npy", hv_map)
    if target_3class is not None:
        np.save(sample_dir / "target_3class.npy", target_3class)
    if target_4class is not None:
        np.save(sample_dir / "target_4class.npy", target_4class)
    if boundary_map is not None:
        np.save(sample_dir / "boundary_map.npy", boundary_map)


def load_full_sample(sample_dir: Union[str, Path]) -> Dict[str, Optional[np.ndarray]]:
    """Loads all precomputed full-size numpy arrays from sample_dir."""
    sample_dir = Path(sample_dir)
    res = {}
    for name in ["image", "mask", "sdf", "hv_map", "target_3class", "target_4class", "boundary_map"]:
        p = sample_dir / f"{name}.npy"
        res[name] = np.load(p) if p.exists() else None
    return res


def get_patch_starts(dim_len: int, patch_size: int, stride: Optional[int] = None) -> List[int]:
    """
    Generates 1D start indices for sliding patches ensuring full dimension coverage.
    When `stride is None`, uses adaptive-stride extraction: computes the minimum
    number of patches N = ceil(dim_len / patch_size) and distributes start
    coordinates evenly across [0, dim_len - patch_size] via np.linspace.
    """
    if dim_len <= patch_size:
        return [0]
    if stride is None:
        n = int(np.ceil(dim_len / patch_size))
        if n <= 1:
            return [0]
        starts = np.linspace(0, dim_len - patch_size, n).round().astype(int).tolist()
        return sorted(list(dict.fromkeys(starts)))
    stride = int(stride)
    if stride <= 0:
        raise ValueError(f"stride must be positive, got {stride}")
    starts = list(range(0, dim_len - patch_size + 1, stride))
    last_start = dim_len - patch_size
    if starts[-1] < last_start:
        starts.append(last_start)
    return starts


def pad_and_recalculate_gt_if_needed(
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: int,
    sdf: Optional[np.ndarray] = None,
    hv_map: Optional[np.ndarray] = None,
    target_3class: Optional[np.ndarray] = None,
    target_4class: Optional[np.ndarray] = None,
    boundary_map: Optional[np.ndarray] = None,
    se1_radius: int = 0,
    se2_radius: int = 7,
    flow_pad: int = 1,
    flow_per_instance: bool = True,
    flow_smooth: bool = False,
    flow_normalize: bool = True,
    flow_use_gpu: bool = False,
    flow_gaussian_sigma: float = 0.0,
    use_full_boundary: bool = False,
    boundary_thickness: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    If a full-size image is smaller than the required patch_size in either dimension:
      1. Reflect-pads the image and instance mask to [max(h, patch_size), max(w, patch_size)].
      2. Recalculates all ground truth targets (target_3class, target_4class, sdf, hv_map, boundary_map)
         on the padded canvas.
      3. Generates a float32 loss_mask indicating exactly which region is the original GT (1.0)
         versus padded reflection (0.0) for the loss function to compute masked loss.
    """
    h, w = image.shape[:2]
    if boundary_map is None and mask is not None:
        boundary_map = compute_instance_boundary_maps(mask, thickness=boundary_thickness)

    if h >= patch_size and w >= patch_size:
        loss_mask = np.ones((h, w), dtype=np.float32)
        return image, mask, sdf, hv_map, target_3class, target_4class, boundary_map, loss_mask

    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)

    # 1. Reflect-pad image
    image_padded = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")

    # 2. Reflect-pad instance mask (2D [H, W] or 3D [4, H, W] for MoNuSAC)
    if mask.ndim == 3:
        mask_padded = np.pad(mask, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
    else:
        mask_padded = np.pad(mask, ((0, pad_h), (0, pad_w)), mode="reflect")

    # 3. Create loss_mask: 1.0 on original image region, 0.0 on padded reflection
    loss_mask = np.zeros((image_padded.shape[0], image_padded.shape[1]), dtype=np.float32)
    loss_mask[:h, :w] = 1.0

    # 4. Recalculate all GT on the padded canvas
    target_3class_padded = compute_3class_target(
        mask_padded,
        se1_radius=se1_radius,
        use_full_boundary=use_full_boundary,
        boundary_thickness=boundary_thickness,
    )
    target_4class_padded = compute_4class_target(
        mask_padded,
        se1_radius=se1_radius,
        se2_radius=se2_radius,
        use_full_boundary=use_full_boundary,
        boundary_thickness=boundary_thickness,
    )
    sdf_padded = compute_instance_sdf(mask_padded)
    hv_map_padded = compute_hv_maps(
        mask_padded,
        pad=flow_pad,
        per_instance=flow_per_instance,
        smooth=flow_smooth,
        normalize=flow_normalize,
        use_gpu=flow_use_gpu,
        gaussian_sigma=flow_gaussian_sigma,
    )
    boundary_map_padded = compute_instance_boundary_maps(mask_padded, thickness=boundary_thickness)

    return (
        image_padded,
        mask_padded,
        sdf_padded,
        hv_map_padded,
        target_3class_padded,
        target_4class_padded,
        boundary_map_padded,
        loss_mask,
    )


def pad_patch_reflect(
    image: np.ndarray,
    mask: np.ndarray,
    patch_size: int,
    sdf: Optional[np.ndarray] = None,
    hv_map: Optional[np.ndarray] = None,
    target_3class: Optional[np.ndarray] = None,
    target_4class: Optional[np.ndarray] = None,
    boundary_map: Optional[np.ndarray] = None,
    loss_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], np.ndarray]:
    """
    Pads a patch to [patch_size, patch_size] when smaller:
      - Image: reflected along borders (mode='symmetric') to preserve histological tissue statistics.
      - Instance/Binary Masks, Targets & Boundaries: constant zero padding (background).
      - SDF: padded with large distance (100.0) indicating background.
      - HV flow: padded with 0.0.
      - Loss Mask: padded with 0.0 (unsupervised padded region).
    """
    ph, pw = image.shape[:2]
    if loss_mask is None:
        loss_mask = np.ones((ph, pw), dtype=np.float32)

    if ph >= patch_size and pw >= patch_size:
        return image, mask, sdf, hv_map, target_3class, target_4class, boundary_map, loss_mask

    pad_h = patch_size - ph
    pad_w = patch_size - pw

    # Reflect padding on image
    image = np.pad(image, ((0, pad_h), (0, pad_w), (0, 0)), mode="symmetric")

    # Zero padding on masks (support both 2D [H, W] and 3D [C, H, W])
    if mask.ndim == 3:
        mask = np.pad(mask, ((0, 0), (0, pad_h), (0, pad_w)), constant_values=0)
    else:
        mask = np.pad(mask, ((0, pad_h), (0, pad_w)), constant_values=0)

    if sdf is not None:
        sdf = np.pad(sdf, ((0, pad_h), (0, pad_w)), constant_values=100.0)

    if hv_map is not None:
        hv_map = np.pad(hv_map, ((0, 0), (0, pad_h), (0, pad_w)), constant_values=0.0)

    if target_3class is not None:
        target_3class = np.pad(target_3class, ((0, pad_h), (0, pad_w)), constant_values=0)

    if target_4class is not None:
        target_4class = np.pad(target_4class, ((0, pad_h), (0, pad_w)), constant_values=0)

    if boundary_map is not None:
        if boundary_map.ndim == 3:
            boundary_map = np.pad(boundary_map, ((0, 0), (0, pad_h), (0, pad_w)), constant_values=0)
        else:
            boundary_map = np.pad(boundary_map, ((0, pad_h), (0, pad_w)), constant_values=0)

    loss_mask = np.pad(loss_mask, ((0, pad_h), (0, pad_w)), constant_values=0.0)

    return image, mask, sdf, hv_map, target_3class, target_4class, boundary_map, loss_mask


def save_patch(
    dirs: Dict[str, Path],
    patch_name: str,
    image: np.ndarray,
    mask: np.ndarray,
    sdf: Optional[np.ndarray] = None,
    hv_map: Optional[np.ndarray] = None,
    target_3class: Optional[np.ndarray] = None,
    target_4class: Optional[np.ndarray] = None,
    boundary_map: Optional[np.ndarray] = None,
    loss_mask: Optional[np.ndarray] = None,
) -> None:
    """Saves patch numpy arrays across standardized subdirectories."""
    for name, arr in (("image", image), ("sdf", sdf), ("hv_map", hv_map), ("loss_mask", loss_mask)):
        if arr is not None and not np.isfinite(arr).all():
            raise ValueError(f"Non-finite values in {name} for patch {patch_name}")

    if sdf is not None:
        sdf = np.clip(sdf, -100.0, 100.0).astype(np.float32)

    if "images" in dirs and image is not None:
        np.save(dirs["images"] / f"{patch_name}.npy", image)
    if "instance_masks" in dirs and mask is not None:
        np.save(dirs["instance_masks"] / f"{patch_name}.npy", mask)
    if "binary_masks" in dirs and mask is not None:
        # Save instance masks; loaders/trainers binarize on-the-fly depending on the loss task being calculated
        np.save(dirs["binary_masks"] / f"{patch_name}.npy", mask.astype(np.int32))
    if "boundary_masks" in dirs and boundary_map is not None:
        np.save(dirs["boundary_masks"] / f"{patch_name}.npy", boundary_map.astype(np.uint8))
    elif "boundaries" in dirs and boundary_map is not None:
        np.save(dirs["boundaries"] / f"{patch_name}.npy", boundary_map.astype(np.uint8))
    if "sdfs" in dirs and sdf is not None:
        np.save(dirs["sdfs"] / f"{patch_name}.npy", sdf)
    if "hv_maps" in dirs and hv_map is not None:
        np.save(dirs["hv_maps"] / f"{patch_name}.npy", hv_map)
    if "targets_3class" in dirs and target_3class is not None:
        np.save(dirs["targets_3class"] / f"{patch_name}.npy", target_3class)
    if "targets_4class" in dirs and target_4class is not None:
        np.save(dirs["targets_4class"] / f"{patch_name}.npy", target_4class)
    if "loss_masks" in dirs and loss_mask is not None:
        np.save(dirs["loss_masks"] / f"{patch_name}.npy", loss_mask.astype(np.float32))
    if "valid_masks" in dirs and loss_mask is not None:
        np.save(dirs["valid_masks"] / f"{patch_name}.npy", loss_mask.astype(np.float32))

