# scripts/test_4class_j.py
"""
Sliding-Window Testing & Evaluation Runner for 4-Class J-Regularization Segmentation.
Executes 4-class instance reconstruction (bottom-hat gap separation + lumen reclamation).
Evaluates on full-size images from GLaS, MoNuSeg, and/or MoNuSAC datasets
using uniform unweighted accumulation per-pixel average stitching.
Computes: Dice, IoU, AJI, and PQ.

Usage:
  python scripts/test_4class_j.py --config configs/4class_j/glas_4class_j.yaml
  python scripts/test_4class_j.py --config configs/4class_j/glas_4class_j.yaml --dataset monuseg
  python scripts/test_4class_j.py --config configs/4class_j/glas_4class_j.yaml --dataset all
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.script_utils import load_yaml_config
from utils.device import get_device
from utils.test_utils import (
    evaluate_4class_j_dataset,
    load_model_for_evaluation,
    normalize_dataset_name,
)
from utils.test_dataset_utils import resolve_test_dir, resolve_eval_save_dir


def run_4class_evaluation(
    config: Dict[str, Any],
    device: torch.device,
    dataset: Optional[str] = None,
    checkpoint_path: Optional[str] = None,
    data_dir: Optional[str] = None,
    tnbc_dir: Optional[str] = None,
    patch_size: Optional[int] = None,
    stride: Optional[int] = None,
    batch_size: int = 4,
    save_dir: Optional[str] = None,
    save_visuals: bool = False,
):
    test_cfg = config.get("test", {})
    chk_cfg = config.get("checkpoint", {})

    chk_path = checkpoint_path or test_cfg.get("checkpoint_path") or os.path.join(
        chk_cfg.get("path", "checkpoints/4class_j"),
        config.get("experiment", {}).get("name", "4class_j_run"),
        "best.pt"
    )

    p_size = patch_size or int(test_cfg.get("patch_size", 512))
    p_stride = stride or test_cfg.get("stride", p_size // 2)
    s_dir = save_dir or test_cfg.get("save_dir", "eval_results/4class_j")
    s_visuals = save_visuals or test_cfg.get("save_visuals", test_cfg.get("save_predictions", True))

    if dataset:
        target_datasets = ["glas", "monuseg", "monusac"] if dataset.lower() == "all" else [normalize_dataset_name(dataset)]
    else:
        cfg_ds = config.get("dataset", {}).get("name") or config.get("model", {}).get("task") or "glas"
        target_datasets = [normalize_dataset_name(cfg_ds)]

    # Automatically test on TNBC patches whenever MoNuSeg is evaluated
    if "monuseg" in target_datasets and "tnbc" not in target_datasets:
        tnbc_candidate = tnbc_dir or test_cfg.get("tnbc_data_dir")
        resolved_tnbc = resolve_test_dir("tnbc", tnbc_candidate)
        if resolved_tnbc is not None:
            print(f"[test_4class_j] MoNuSeg selected: automatically adding TNBC evaluation from {resolved_tnbc}")
            target_datasets.append("tnbc")

    print(f"[test_4class_j] Loading model from: {chk_path}")
    model = load_model_for_evaluation(config, chk_path, device)
    model.eval()

    all_results = {}
    for ds in target_datasets:
        if ds == "tnbc":
            ds_data_dir = tnbc_dir or test_cfg.get("tnbc_data_dir") or resolve_test_dir("tnbc")
            task_key = "monuseg"
        else:
            ds_data_dir = data_dir or test_cfg.get(f"{ds}_data_dir", test_cfg.get("data_dir"))
            task_key = ds
        ds_save_dir = resolve_eval_save_dir(
            save_dir_override=save_dir,
            config=config,
            default_technique="4class_j",
            dataset=ds,
            checkpoint_path=chk_path,
        )

        res = evaluate_4class_j_dataset(
            model=model,
            dataset_name=ds,
            device=device,
            config=config,
            data_dir=ds_data_dir,
            patch_size=p_size,
            stride=p_stride,
            batch_size=batch_size,
            save_dir=ds_save_dir,
            save_visuals=s_visuals,
            task_name=task_key,
        )
        all_results[ds] = res

    return all_results


def main():
    parser = argparse.ArgumentParser(description="Sliding-Window 4-Class J Evaluation.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint .pt file.")
    parser.add_argument("--dataset", type=str, default=None, choices=["glas", "monuseg", "monusac", "all"], help="Dataset to evaluate on.")
    parser.add_argument("--data_dir", type=str, default=None, help="Optional override path to test data directory.")
    parser.add_argument("--tnbc_dir", type=str, default=None, help="Optional override path to TNBC test directory.")
    parser.add_argument("--patch_size", type=int, default=None, help="Patch size (default from config or 512).")
    parser.add_argument("--stride", type=int, default=None, help="Patch stride (default patch_size // 2).")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for patch inference.")
    parser.add_argument("--save_dir", type=str, default=None, help="Directory to save evaluation results.")
    parser.add_argument("--save_visuals", action="store_true", help="Save visualization panels.")
    parser.add_argument("--device", type=str, default=None, help="Compute device (e.g. cuda, cpu).")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    device = torch.device(args.device) if args.device else get_device()

    run_4class_evaluation(
        config=config,
        device=device,
        dataset=args.dataset,
        checkpoint_path=args.checkpoint,
        data_dir=args.data_dir,
        tnbc_dir=args.tnbc_dir,
        patch_size=args.patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
        save_dir=args.save_dir,
        save_visuals=args.save_visuals,
    )


if __name__ == "__main__":
    main()
