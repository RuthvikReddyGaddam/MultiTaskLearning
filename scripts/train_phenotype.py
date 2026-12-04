# scripts/train_phenotype.py
"""
Single-Task Training Runner for MoNuSAC Nuclear Segmentation and Phenotype Classification.
Usage:
  python scripts/train_phenotype.py --config configs/phenotype/monusac_phenotype.yaml
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.script_utils import (
    load_yaml_config,
    setup_experiment,
    cleanup_experiment,
    build_optimizer,
    build_scheduler,
    print_model_summary,
)
from scripts.build_models import build_model
from scripts.build_losses import build_loss
from datasets.dataset_phenotype import create_phenotype_dataloader
from training.trainer_phenotype import PhenotypeTrainer


def main():
    parser = argparse.ArgumentParser(description="MoNuSAC Phenotype Classification & Segmentation Training.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--epochs", type=int, default=None, help="Override number of training epochs.")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    if args.epochs is not None:
        if "training" not in config:
            config["training"] = {}
        config["training"]["epochs"] = args.epochs

    device, exp_dir, log_file = setup_experiment(config, dataset_name="monusac")

    try:
        model = build_model(config)
        model.to(device)
        print_model_summary(model, config=config, device=device)

        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config)

        train_loader = create_phenotype_dataloader(config)
        print(f"[train_phenotype] DataLoader initialized with {len(train_loader.dataset)} patches ({len(train_loader)} batches).")

        val_loader = None
        val_data_dir = config.get("dataset", {}).get("val_data_dir")
        if not val_data_dir:
            default_val = PROJECT_ROOT / "data" / "monusac_val_patch_512"
            if default_val.exists():
                val_data_dir = str(default_val)
        if val_data_dir and Path(val_data_dir).exists():
            cfg_val = dict(config)
            cfg_val["dataset"] = dict(config.get("dataset", {}))
            cfg_val["dataset"]["val_data_dir"] = str(val_data_dir)
            val_loader = create_phenotype_dataloader(cfg_val, is_val=True)
            print(f"[train_phenotype] MoNuSAC validation DataLoader initialized with {len(val_loader.dataset)} patches ({len(val_loader)} batches).")

        criterion = build_loss(config).to(device)

        trainer = PhenotypeTrainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            device=device,
            config=config,
            scheduler=scheduler,
            exp_dir=exp_dir,
            val_loader=val_loader,
        )
        trainer.fit()

    finally:
        cleanup_experiment(log_file)


if __name__ == "__main__":
    main()

