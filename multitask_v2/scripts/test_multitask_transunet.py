# scripts/test_multitask_transunet.py
"""
Independent Sliding-Window Evaluation Runner for TransUNet + ResSDENet Multi-Task Models.
Evaluates across GLaS, MoNuSeg, MoNuSAC, and cross-dataset TNBC.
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
from models.transunet_two_decoders import build_transunet_model
from utils.checkpoint import load_checkpoint
from utils.device import get_device
from utils.test_utils import evaluate_multitask_dataset
from utils.test_dataset_utils import resolve_eval_save_dir


def load_transunet_for_evaluation(config: Dict[str, Any], checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    model = build_transunet_model(config).to(device)
    load_checkpoint(model=model, path=checkpoint_path, device=device)
    model.eval()
    return model


def run_transunet_evaluation(
    config: Dict[str, Any],
    device: torch.device,
    datasets: Optional[List[str]] = None,
    checkpoint_path: Optional[str] = None,
    patch_size: Optional[int] = None,
    stride: Optional[int] = None,
    batch_size: Optional[int] = None,
    save_dir: Optional[str] = None,
    save_visuals: bool = False,
):
    test_cfg = config.get("test", {})
    chk_cfg = config.get("checkpoint", {})
    exp_name = config.get("experiment", {}).get("name", "transunet_run")

    chk_path = checkpoint_path or test_cfg.get("checkpoint_path") or os.path.join(
        chk_cfg.get("path", "checkpoints/multitask"),
        exp_name,
        "best.pt",
    )

    eval_datasets = datasets or test_cfg.get("datasets", ["glas", "monuseg", "monusac", "tnbc"])
    eval_batch_size = int(batch_size if batch_size is not None else test_cfg.get("batch_size", 4))
    p_size = patch_size or int(test_cfg.get("patch_size", test_cfg.get("glas_patch_size", 256)))
    p_stride = stride if stride is not None else test_cfg.get("stride", None)
    s_dir = save_dir or test_cfg.get("save_dir", f"eval_results/multitask/{exp_name}")
    s_visuals = save_visuals or bool(test_cfg.get("save_visuals", test_cfg.get("save_predictions", True)))

    log_dir = config.get("experiment", {}).get("log_dir") or config.get("log_dir") or "logs/multitask"
    os.makedirs(log_dir, exist_ok=True)
    test_log_path = os.path.join(log_dir, f"{exp_name}_test.log")
    log_file = open(test_log_path, "a")
    sys.stdout = TeeLogger(sys.stdout, log_file)

    try:
        print(f"[test_multitask_transunet] Logging test evaluation to: {test_log_path}")
        print(f"[test_multitask_transunet] Loading model from: {chk_path}")
        model = load_transunet_for_evaluation(config, chk_path, device)

        mt_save_dir = resolve_eval_save_dir(
            save_dir_override=s_dir,
            config=config,
            default_technique="multitask",
            dataset="",
            checkpoint_path=chk_path,
        )
        mt_save_dir = mt_save_dir.parent if mt_save_dir.name == "" else mt_save_dir

        return evaluate_multitask_dataset(
            model=model,
            device=device,
            config=config,
            datasets=eval_datasets,
            glas_data_dir=test_cfg.get("glas_data_dir"),
            monuseg_data_dir=test_cfg.get("monuseg_data_dir"),
            monusac_data_dir=test_cfg.get("monusac_data_dir"),
            tnbc_data_dir=test_cfg.get("tnbc_data_dir"),
            patch_size=p_size,
            stride=p_stride,
            batch_size=eval_batch_size,
            save_dir=mt_save_dir,
            save_visuals=s_visuals,
        )
    finally:
        cleanup_experiment(log_file)


def main():
    parser = argparse.ArgumentParser(description="Multi-Task Evaluation for TransUNet + ResSDENet Models.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional checkpoint .pt override.")
    parser.add_argument("--datasets", nargs="+", default=None, help="Datasets to evaluate.")
    parser.add_argument("--num_layers", type=int, default=None, help="Optional TransUNet layer count override.")
    parser.add_argument("--device", type=str, default=None, help="Compute device (e.g. cuda, cpu).")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    if args.num_layers is not None:
        config.setdefault("model", {}).setdefault("transunet", {})["num_layers"] = int(args.num_layers)
    device = torch.device(args.device) if args.device else get_device()

    run_transunet_evaluation(
        config=config,
        device=device,
        datasets=args.datasets,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()
