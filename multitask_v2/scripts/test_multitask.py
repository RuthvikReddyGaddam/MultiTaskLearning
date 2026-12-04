# scripts/test_multitask.py
"""
Sliding-Window Testing & Evaluation Runner for Multi-Task Models.
Loads full-size test images and masks from GLaS, MoNuSeg, and MoNuSAC from where they are stored,
patchifies without a dataloader, runs task-specific multi-head model inference,
and stitches back full-size images using uniform unweighted accumulation (per-pixel average).

Tasks evaluated per dataset:
  1. GLaS: Gland Segmentation Head (Dice, IoU, AJI, PQ)
  2. MoNuSeg: Cell Nuclei Segmentation / Flow Head (Dice, IoU, AJI, PQ)
  3. MoNuSAC: Cell Nuclei Segmentation + 4-Class Phenotype Classification Head
              (Dice, IoU, AJI, PQ, per-phenotype metrics)

Usage:
  python scripts/test_multitask.py --config configs/multitask/multitask_sdenetpointgradexp_512.yaml
  python scripts/test_multitask.py --config configs/multitask/multitask_sdenetpointgradexp_512.yaml --datasets glas monuseg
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

from scripts.script_utils import load_yaml_config, TeeLogger, cleanup_experiment
from utils.device import get_device
from utils.test_utils import (
    evaluate_multitask_dataset,
    load_model_for_evaluation,
)
from utils.test_dataset_utils import resolve_eval_save_dir


def run_multitask_evaluation(
    config: Dict[str, Any],
    device: torch.device,
    datasets: Optional[List[str]] = None,
    checkpoint_path: Optional[str] = None,
    glas_data_dir: Optional[str] = None,
    monuseg_data_dir: Optional[str] = None,
    monusac_data_dir: Optional[str] = None,
    tnbc_data_dir: Optional[str] = None,
    patch_size: Optional[int] = None,
    stride: Optional[int] = None,
    batch_size: Optional[int] = None,
    save_dir: Optional[str] = None,
    save_visuals: bool = False,
):
    test_cfg = config.get("test", {})
    chk_cfg = config.get("checkpoint", {})
    exp_name = config.get("experiment", {}).get("name", "multitask_run")

    chk_path = checkpoint_path or test_cfg.get("checkpoint_path") or os.path.join(
        chk_cfg.get("path", "checkpoints/multitask"),
        exp_name,
        "best.pt",
    )

    eval_datasets = datasets or test_cfg.get("datasets", ["glas", "monuseg", "monusac", "tnbc"])
    eval_batch_size = int(batch_size if batch_size is not None else test_cfg.get("batch_size", 4))
    p_size = patch_size or int(test_cfg.get("patch_size", test_cfg.get("glas_patch_size", 512)))
    p_stride = stride if stride is not None else test_cfg.get("stride", None)
    s_dir = save_dir or test_cfg.get("save_dir", f"eval_results/multitask/{exp_name}")
    s_visuals = save_visuals or bool(test_cfg.get("save_visuals", test_cfg.get("save_predictions", True)))

    g_dir = glas_data_dir or test_cfg.get("glas_data_dir")
    m_dir = monuseg_data_dir or test_cfg.get("monuseg_data_dir")
    s_dir_data = monusac_data_dir or test_cfg.get("monusac_data_dir")
    t_dir_data = tnbc_data_dir or test_cfg.get("tnbc_data_dir")

    log_dir = config.get("experiment", {}).get("log_dir") or config.get("log_dir") or "logs/multitask"
    os.makedirs(log_dir, exist_ok=True)
    test_log_path = os.path.join(log_dir, f"{exp_name}_test.log")
    log_file = open(test_log_path, "a")
    sys.stdout = TeeLogger(sys.stdout, log_file)

    try:
        print(f"[test_multitask] Logging test evaluation to: {test_log_path}")
        print(f"[test_multitask] Loading multi-task model from: {chk_path}")
        model = load_model_for_evaluation(config, chk_path, device)
        model.eval()

        mt_save_dir = resolve_eval_save_dir(
            save_dir_override=s_dir,
            config=config,
            default_technique="multitask",
            dataset="",
            checkpoint_path=chk_path,
        )
        # Strip trailing slash if dataset was empty
        mt_save_dir = mt_save_dir.parent if mt_save_dir.name == "" else mt_save_dir

        results = evaluate_multitask_dataset(
            model=model,
            device=device,
            config=config,
            datasets=eval_datasets,
            glas_data_dir=g_dir,
            monuseg_data_dir=m_dir,
            monusac_data_dir=s_dir_data,
            tnbc_data_dir=t_dir_data,
            patch_size=p_size,
            stride=p_stride,
            batch_size=eval_batch_size,
            save_dir=mt_save_dir,
            save_visuals=s_visuals,
        )
        return results
    finally:
        cleanup_experiment(log_file)


def main():
    parser = argparse.ArgumentParser(description="Multi-Task Sliding-Window Evaluation across GLaS, MoNuSeg, and MoNuSAC.")
    parser.add_argument("--config", type=str, required=True, help="Path to multi-task YAML config file.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to multi-task checkpoint .pt file.")
    parser.add_argument("--datasets", nargs="+", default=None, help="List of datasets to evaluate on (default: from config test.datasets).")
    parser.add_argument("--glas_dir", type=str, default=None, help="Optional override for GLaS test data directory.")
    parser.add_argument("--monuseg_dir", type=str, default=None, help="Optional override for MoNuSeg test data directory.")
    parser.add_argument("--monusac_dir", type=str, default=None, help="Optional override for MoNuSAC test data directory.")
    parser.add_argument("--tnbc_dir", type=str, default=None, help="Optional override for TNBC test data directory.")
    parser.add_argument("--patch_size", type=int, default=None, help="Patch size (default from config or 512).")
    parser.add_argument("--stride", type=int, default=None, help="Patch stride (default patch_size // 2).")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size for patch inference (default: from config test.batch_size or 4).")
    parser.add_argument("--save_dir", type=str, default=None, help="Directory to save evaluation results.")
    parser.add_argument("--save_visuals", action="store_true", help="Save visualization panels.")
    parser.add_argument("--device", type=str, default=None, help="Compute device (e.g. cuda, cpu).")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    device = torch.device(args.device) if args.device else get_device()

    run_multitask_evaluation(
        config=config,
        device=device,
        datasets=args.datasets,
        checkpoint_path=args.checkpoint,
        glas_data_dir=args.glas_dir,
        monuseg_data_dir=args.monuseg_dir,
        monusac_data_dir=args.monusac_dir,
        tnbc_data_dir=args.tnbc_dir,
        patch_size=args.patch_size,
        stride=args.stride,
        batch_size=args.batch_size,
        save_dir=args.save_dir,
        save_visuals=args.save_visuals,
    )


if __name__ == "__main__":
    main()
