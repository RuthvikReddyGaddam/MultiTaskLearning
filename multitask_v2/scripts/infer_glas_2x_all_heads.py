# scripts/infer_glas_2x_all_heads.py
"""
Runs sliding-window inference on 2x-interpolated GLaS test images using a trained
multitask_v2 checkpoint and saves visualizations from every head:
  1. 2x Interpolated Input Image
  2. GLaS Head: 4-Class Map (bg / interior / boundary / gap)
  3. GLaS Head: Reconstructed Gland Instances
  4. Cell Seg Head: Binary Nuclear Mask
  5. Cell Flow Head: 2D HSV Flow Field
  6. Cell Class Head: Phenotype Instances (Epi / Lym / Neu / Mac)
"""

import argparse
import sys
from pathlib import Path
from typing import List
import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.script_utils import load_yaml_config
from utils.device import get_device
from utils.test_dataset_utils import discover_test_dataset, load_test_sample
from utils.test_utils import (
    load_model_for_evaluation,
    patchify_image,
    stitch_multiclass_probability_map,
    stitch_probability_map,
    stitch_flow_map,
    extract_model_outputs,
    j4_reconstruct_instances,
    filter_small_instances,
    remove_small_specs,
    flow_to_instances,
    assign_instance_classes_by_majority_vote,
    colorize_4class_map,
    colorize_instance_mask,
    colorize_flow_field,
    save_image_safe,
    resolve_min_instance_size,
)


def _add_label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.55, min(1.1, w / 950.0))
    bh = max(36, int(round(h * 0.048)))
    out[:bh, :, :] = (out[:bh, :, :] * 0.25).astype(np.uint8)
    cv2.putText(out, text, (12, bh - 10), font, scale, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _make_2x3_panel(
    img_2x: np.ndarray,
    gland_4c_rgb: np.ndarray,
    gland_inst_rgb: np.ndarray,
    cell_bin_rgb: np.ndarray,
    cell_flow_rgb: np.ndarray,
    cell_pheno_rgb: np.ndarray,
    max_dim: int = 1800,
) -> np.ndarray:
    p1 = _add_label(img_2x, "1. 2x GLaS Input (40x-equiv)")
    p2 = _add_label(gland_4c_rgb, "2. GLaS Head: 4-Class Map")
    p3 = _add_label(gland_inst_rgb, "3. GLaS Head: Gland Instances")
    p4 = _add_label(cell_bin_rgb, "4. Cell Seg Head: Binary Nuclei")
    p5 = _add_label(cell_flow_rgb, "5. Cell Flow Head: HSV Flow")
    p6 = _add_label(cell_pheno_rgb, "6. Cell Class Head: Phenotypes")

    grid = np.vstack([np.hstack([p1, p2, p3]), np.hstack([p4, p5, p6])])
    if max(grid.shape[:2]) > max_dim:
        scale = max_dim / float(max(grid.shape[:2]))
        grid = cv2.resize(
            grid,
            (int(round(grid.shape[1] * scale)), int(round(grid.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return grid


@torch.no_grad()
def infer_single_image_2x(
    model: torch.nn.Module,
    img_rgb: np.ndarray,
    device: torch.device,
    config: dict,
    batch_size: int = 4,
):
    # 1. Bicubic 2x interpolation
    img_2x = cv2.resize(img_rgb, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    h2, w2 = img_2x.shape[:2]

    # 2. GLaS Head (512x512 sliding window)
    g_patches, g_coords, g_orig, g_pad = patchify_image(img_2x, patch_size=512, stride=384)
    g_prob_patches = []
    for i in range(0, len(g_patches), batch_size):
        chunk = g_patches[i : i + batch_size].to(device)
        out = model(chunk, task="glas")
        seg, _ = extract_model_outputs(out, task="glas")
        if seg.shape[-2:] != chunk.shape[-2:]:
            seg = F.interpolate(seg, size=chunk.shape[-2:], mode="bilinear", align_corners=False)
        if seg.shape[1] > 1:
            probs = F.softmax(seg, dim=1).cpu().numpy()
        else:
            p1 = torch.sigmoid(seg).cpu().numpy()
            probs = np.concatenate([1.0 - p1, p1], axis=1)
        g_prob_patches.extend(probs)

    full_gland_prob = stitch_multiclass_probability_map(g_prob_patches, g_coords, g_orig, g_pad)
    gland_min_size = resolve_min_instance_size("glas", config=config) * 4  # scaled for 2x area
    if full_gland_prob.shape[0] == 4:
        gland_inst = j4_reconstruct_instances(full_gland_prob, min_size=gland_min_size, is_gland=True)
        gland_inst = filter_small_instances(gland_inst, min_size=gland_min_size)
        gland_4c = np.argmax(full_gland_prob, axis=0)
        gland_4c_rgb = colorize_4class_map(gland_4c)
    else:
        gland_bin = (full_gland_prob[1] > 0.5).astype(np.uint8)
        from utils.test_utils import binary_to_instances
        gland_inst = binary_to_instances(gland_bin, min_size=gland_min_size)
        gland_4c_rgb = np.stack([gland_bin * 255] * 3, axis=-1)

    # 3. Cell Heads: cell_seg + cell_flow + cell_class (256x256 sliding window)
    c_patches, c_coords, c_orig, c_pad = patchify_image(img_2x, patch_size=256, stride=192)
    c_seg_patches, c_flow_patches, c_cls_patches = [], [], []
    for i in range(0, len(c_patches), batch_size):
        chunk = c_patches[i : i + batch_size].to(device)
        out = model(chunk, task="monusac")
        seg, cls_, flow = extract_model_outputs(out, task="monusac", return_flow=True)
        if seg.shape[-2:] != chunk.shape[-2:]:
            seg = F.interpolate(seg, size=chunk.shape[-2:], mode="bilinear", align_corners=False)
        p_seg = (
            F.softmax(seg, dim=1)[:, 1:].sum(dim=1).cpu().numpy()
            if seg.shape[1] > 1
            else torch.sigmoid(seg)[:, 0].cpu().numpy()
        )
        c_seg_patches.extend(p_seg)

        if flow is not None:
            if flow.shape[-2:] != chunk.shape[-2:]:
                flow = F.interpolate(flow, size=chunk.shape[-2:], mode="bilinear", align_corners=False)
            c_flow_patches.extend(flow.cpu().numpy())

        if cls_ is not None:
            if cls_.shape[-2:] != chunk.shape[-2:]:
                cls_ = F.interpolate(cls_, size=chunk.shape[-2:], mode="bilinear", align_corners=False)
            c_cls_patches.extend(F.softmax(cls_, dim=1).cpu().numpy())

    full_cell_prob = stitch_probability_map(c_seg_patches, c_coords, c_orig, c_pad)
    full_cell_flow = stitch_flow_map(c_flow_patches, c_coords, c_orig, c_pad) if c_flow_patches else np.zeros((2, h2, w2), dtype=np.float32)
    full_cell_cls = stitch_multiclass_probability_map(c_cls_patches, c_coords, c_orig, c_pad) if c_cls_patches else np.zeros((5, h2, w2), dtype=np.float32)

    cell_min_size = resolve_min_instance_size("monusac", config=config)
    cell_bin = remove_small_specs((full_cell_prob > 0.5).astype(np.uint8), min_size=cell_min_size)
    clean_flow = full_cell_flow.copy()
    clean_flow[:, cell_bin == 0] = 0.0

    flow_method = (config.get("test", {}).get("flow_method") or "flow_cut")
    cell_inst = flow_to_instances(cell_bin, clean_flow, min_size=cell_min_size, method=flow_method)
    cell_inst[cell_bin == 0] = 0
    cell_inst = filter_small_instances(cell_inst, min_size=cell_min_size)
    cell_bin = (cell_inst > 0).astype(np.uint8)

    pred_class_masks, pheno_rgb, inst_to_cls = assign_instance_classes_by_majority_vote(
        instances=cell_inst,
        cls_prob=full_cell_cls,
        num_classes=4,
        binary_mask=cell_bin,
    )

    counts = {name: 0 for name in ["Epithelial", "Lymphocyte", "Neutrophil", "Macrophage"]}
    names = ["Epithelial", "Lymphocyte", "Neutrophil", "Macrophage"]
    for cid in inst_to_cls.values():
        if 0 <= cid < 4:
            counts[names[cid]] += 1

    return {
        "img_2x": img_2x,
        "gland_4c_rgb": gland_4c_rgb,
        "gland_inst": gland_inst,
        "gland_inst_rgb": colorize_instance_mask(gland_inst),
        "cell_bin": cell_bin,
        "cell_bin_rgb": np.stack([cell_bin * 255] * 3, axis=-1),
        "cell_flow_rgb": colorize_flow_field(clean_flow, bg_mask=(cell_bin == 0)),
        "cell_inst": cell_inst,
        "cell_pheno_rgb": pheno_rgb,
        "cell_counts": counts,
    }


def main():
    parser = argparse.ArgumentParser(description="2x GLaS multi-head inference visualization.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--sample_ids", nargs="*", default=["testA_1", "testA_2", "testB_1", "testB_2"])
    parser.add_argument("--out_dir", type=str, default="eval_results/glas_2x_all_heads")
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    device = get_device()
    model = load_model_for_evaluation(config=config, checkpoint_path=args.checkpoint, device=device)
    model.eval()

    samples = discover_test_dataset("glas")
    by_id = {s["id"]: s for s in samples}
    selected = [by_id[sid] for sid in args.sample_ids if sid in by_id]
    if not selected:
        selected = samples[:4]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[2x GLaS Inference] Device={device} | Samples={[s['id'] for s in selected]} | Out={out_dir.resolve()}")

    for s in selected:
        img_rgb, _, meta = load_test_sample(s)
        res = infer_single_image_2x(model, img_rgb, device=device, config=config, batch_size=args.batch_size)
        sid = meta["id"]
        panel = _make_2x3_panel(
            res["img_2x"],
            res["gland_4c_rgb"],
            res["gland_inst_rgb"],
            res["cell_bin_rgb"],
            res["cell_flow_rgb"],
            res["cell_pheno_rgb"],
        )
        save_image_safe(out_dir / f"{sid}_2x_all_heads_panel.png", panel)
        save_image_safe(out_dir / f"{sid}_2x_gland_4class.png", res["gland_4c_rgb"])
        save_image_safe(out_dir / f"{sid}_2x_gland_instances.png", res["gland_inst_rgb"])
        save_image_safe(out_dir / f"{sid}_2x_cell_binary.png", res["cell_bin_rgb"])
        save_image_safe(out_dir / f"{sid}_2x_cell_flow.png", res["cell_flow_rgb"])
        save_image_safe(out_dir / f"{sid}_2x_cell_phenotypes.png", res["cell_pheno_rgb"])

        n_gland = int(len(np.unique(res["gland_inst"])) - 1)
        n_cell = int(len(np.unique(res["cell_inst"])) - 1)
        print(
            f"  {sid}: orig={img_rgb.shape[:2]} -> 2x={res['img_2x'].shape[:2]} | "
            f"Glands={n_gland} | Cells={n_cell} | Phenotypes={res['cell_counts']}"
        )


if __name__ == "__main__":
    main()
