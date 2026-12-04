# scripts/train_multitask.py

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
from datasets.dataset_multitask import create_multitask_dataloader, create_multitask_val_dataloader
from scripts.build_losses import build_loss
from training.trainer_multitask import MultiTaskTrainer


def main():
    parser = argparse.ArgumentParser(description="Multi-Task Training for GLaS, MoNuSeg, and MoNuSAC (512x512).")
    parser.add_argument("--config", type=str, required=True, help="Path to multi-task YAML configuration file.")
    args = parser.parse_args()

    # 1. Load configuration and initialize experiment environment
    config = load_yaml_config(args.config)
    device, exp_dir, log_file = setup_experiment(config, dataset_name="multitask")

    try:
        # 2. Build Multi-Task Model (all 7 prediction heads)
        model = build_model(config)
        model.to(device)

        print_model_summary(model, config=config, device=device)

        # 3. Optimizer & Learning Rate Scheduler
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config)

        # 4. Multi-Task Balanced DataLoader (512x512 with EqualTaskBatchSampler)
        training_cfg = config.get("training", {})
        batch_size = int(training_cfg.get("batch_size", 8))

        train_loader = create_multitask_dataloader(config)

        dataset = train_loader.dataset
        sac_ds = dataset.monusac_dataset
        sac_info = f"{len(sac_ds)} patches"
        num_batches = len(train_loader)
        total_patches_epoch = num_batches * batch_size
        has_monuseg = getattr(dataset, "has_monuseg", True)

        print("\n" + "=" * 80)
        print("                  MULTI-TASK DATALOADER STATISTICS")
        print("=" * 80)
        print("Raw Dataset Patch Pools:")
        print(f"  - GLaS (Gland Segmentation):           {len(dataset.glas_dataset):>6d} patches")
        if has_monuseg:
            print(f"  - MoNuSeg (Nuclei Segmentation):       {len(dataset.monuseg_dataset):>6d} patches")
        print(f"  - MoNuSAC (Nuclei + Phenotype):        {len(sac_ds):>6d} patches ({sac_info})")
        print(f"  - Total Combined Unique Pool:          {len(dataset):>6d} patches")
        print("-" * 80)
        if has_monuseg:
            k_glas = batch_size // 2
            k_monuseg = batch_size // 4
            k_monusac = batch_size // 4
            print("Batch Sampling (Strict 2:1:1 Balanced Ratio, Shuffled):")
            print(f"  - Batch Size:                          {batch_size:>6d} patches/batch")
            print(f"    * GLaS (task 0):                     {k_glas:>6d} patches/batch ({k_glas/batch_size*100:.0f}%)")
            print(f"    * MoNuSeg (task 1):                  {k_monuseg:>6d} patches/batch ({k_monuseg/batch_size*100:.0f}%)")
            print(f"    * MoNuSAC (task 2):                  {k_monusac:>6d} patches/batch ({k_monusac/batch_size*100:.0f}%)")
        else:
            k_glas = batch_size // 2
            k_monuseg = 0
            k_monusac = batch_size // 2
            print("Batch Sampling (Strict 1:1 Balanced Ratio, Shuffled):")
            print(f"  - Batch Size:                          {batch_size:>6d} patches/batch")
            print(f"    * GLaS (task 0):                     {k_glas:>6d} patches/batch ({k_glas/batch_size*100:.0f}%)")
            print(f"    * MoNuSAC (task 2):                  {k_monusac:>6d} patches/batch ({k_monusac/batch_size*100:.0f}%)")
        print("-" * 80)
        print("Epoch Throughput Statistics:")
        print(f"  - Total Batches per Epoch:             {num_batches:>6d} batches")
        print(f"  - Total Patches processed per Epoch:   {total_patches_epoch:>6d} patches")
        print(f"    * GLaS patches per epoch:            {num_batches * k_glas:>6d} patches/epoch")
        if has_monuseg:
            print(f"    * MoNuSeg patches per epoch:         {num_batches * k_monuseg:>6d} patches/epoch")
        print(f"    * MoNuSAC patches per epoch:         {num_batches * k_monusac:>6d} patches/epoch")
        print("=" * 80 + "\n")

        # 5. Multi-Task Loss Function
        criterion = build_loss(config).to(device)

        # 6. Multi-Task Validation DataLoader
        val_loader = create_multitask_val_dataloader(config)
        if val_loader is not None:
            print(f"[MultiTaskTrainer] Validation DataLoader initialized with {len(val_loader.dataset)} patches ({len(val_loader)} batches).")
        else:
            print("[MultiTaskTrainer] No validation DataLoader configured (val_loader=None).")

        # 7. Run MultiTaskTrainer
        trainer = MultiTaskTrainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            config=config,
            scheduler=scheduler,
            exp_dir=exp_dir,
        )

        trainer.fit()

    finally:
        cleanup_experiment(log_file)


if __name__ == "__main__":
    main()

