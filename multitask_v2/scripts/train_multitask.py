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
    cleanup_distributed,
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
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP

        is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        rank = dist.get_rank() if is_dist else 0

        # 2. Build Multi-Task Model (and wrap with DDP when running on 2+ GPUs)
        model = build_model(config)
        model.to(device)
        if is_dist:
            local_rank = device.index if device.type == "cuda" else 0
            model = DDP(
                model,
                device_ids=[local_rank] if device.type == "cuda" else None,
                output_device=local_rank if device.type == "cuda" else None,
                find_unused_parameters=True,
            )

        if rank == 0:
            print_model_summary(model.module if is_dist else model, config=config, device=device)

        # 3. Optimizer & Learning Rate Scheduler
        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config)

        # 4. Multi-Task Balanced DataLoader (512px GLaS / 256px Cells with EqualTaskBatchSampler)
        training_cfg = config.get("training", {})
        batch_size = int(training_cfg.get("batch_size", 8))

        train_loader = create_multitask_dataloader(config)

        dataset = train_loader.dataset
        sac_ds = dataset.monusac_dataset
        sac_info = f"{len(sac_ds)} patches"
        num_batches = len(train_loader)
        total_patches_epoch = num_batches * batch_size
        has_monuseg = getattr(dataset, "has_monuseg", True)

        if rank == 0:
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
            sampler = getattr(train_loader, "batch_sampler", None)
            ratio_list = getattr(sampler, "task_ratio", [1, 2, 2] if has_monuseg else [1, 1])
            ratio_str = ":".join(str(r) for r in ratio_list)
            if has_monuseg:
                k_glas = getattr(sampler, "k_glas", batch_size // 5)
                k_monuseg = getattr(sampler, "k_monuseg", (batch_size * 2) // 5)
                k_monusac = getattr(sampler, "k_monusac", (batch_size * 2) // 5)
                print(f"Batch Sampling (Strict {ratio_str} Balanced Ratio, Shuffled):")
                print(f"  - Batch Size per GPU:                  {batch_size:>6d} patches/batch")
                print(f"    * GLaS (task 0):                     {k_glas:>6d} patches/batch ({k_glas/batch_size*100:.0f}%)")
                print(f"    * MoNuSeg (task 1):                  {k_monuseg:>6d} patches/batch ({k_monuseg/batch_size*100:.0f}%)")
                print(f"    * MoNuSAC (task 2):                  {k_monusac:>6d} patches/batch ({k_monusac/batch_size*100:.0f}%)")
            else:
                k_glas = getattr(sampler, "k_glas", batch_size // 2)
                k_monuseg = 0
                k_monusac = getattr(sampler, "k_monusac", batch_size // 2)
                print(f"Batch Sampling (Strict {ratio_str} Balanced Ratio, Shuffled):")
                print(f"  - Batch Size per GPU:                  {batch_size:>6d} patches/batch")
                print(f"    * GLaS (task 0):                     {k_glas:>6d} patches/batch ({k_glas/batch_size*100:.0f}%)")
                print(f"    * MoNuSAC (task 2):                  {k_monusac:>6d} patches/batch ({k_monusac/batch_size*100:.0f}%)")
            print("-" * 80)
            print("Epoch Throughput Statistics (per GPU):")
            print(f"  - Batches per GPU / Epoch:             {num_batches:>6d} batches")
            print(f"  - Patches per GPU / Epoch:             {total_patches_epoch:>6d} patches")
            print(f"    * GLaS patches/GPU/epoch:            {num_batches * k_glas:>6d}")
            if has_monuseg:
                print(f"    * MoNuSeg patches/GPU/epoch:         {num_batches * k_monuseg:>6d}")
            print(f"    * MoNuSAC patches/GPU/epoch:         {num_batches * k_monusac:>6d}")
            print("=" * 80 + "\n")

        # 5. Multi-Task Loss Function
        criterion = build_loss(config).to(device)

        # 6. Multi-Task Validation DataLoader
        val_loader = create_multitask_val_dataloader(config)
        if rank == 0:
            if val_loader is not None:
                print(f"[MultiTaskTrainer] Validation DataLoader initialized with {len(val_loader.dataset)} patches ({len(val_loader)} batches/GPU).")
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
        cleanup_distributed()


if __name__ == "__main__":
    main()

