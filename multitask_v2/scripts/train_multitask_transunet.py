# scripts/train_multitask_transunet.py
"""
Independent Uniform 256x256 Training Runner for TransUNet + ResSDENet Multi-Task Models.
Supports configurable `--num_layers` override and trains on GLaS + MoNuSeg + MoNuSAC
(`2:1:1`, `batch_size=16`) using `datasets/dataset_multitask_256.py`.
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
    cleanup_distributed,
    build_optimizer,
    build_scheduler,
    print_model_summary,
)
from models.transunet_two_decoders import build_transunet_model
from datasets.dataset_multitask_256 import (
    create_multitask_256_dataloader,
    create_multitask_256_val_dataloader,
)
from scripts.build_losses import build_loss
from training.trainer_multitask import MultiTaskTrainer


def main():
    parser = argparse.ArgumentParser(description="Multi-Task 256x256 Training for TransUNet + ResSDENet Models.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML configuration file.")
    parser.add_argument("--num_layers", type=int, default=None, help="Optional override for TransUNet transformer layers.")
    args = parser.parse_args()

    config = load_yaml_config(args.config)
    if args.num_layers is not None:
        config.setdefault("model", {}).setdefault("transunet", {})["num_layers"] = int(args.num_layers)

    device, exp_dir, log_file = setup_experiment(config, dataset_name="multitask")

    try:
        import torch.distributed as dist
        from torch.nn.parallel import DistributedDataParallel as DDP

        is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        rank = dist.get_rank() if is_dist else 0

        model = build_transunet_model(config)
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
            print_model_summary(model.module if is_dist else model, config=config, patch_size=256, device=device)

        optimizer = build_optimizer(model, config)
        scheduler = build_scheduler(optimizer, config)

        train_loader = create_multitask_256_dataloader(config)
        val_loader = create_multitask_256_val_dataloader(config)
        criterion = build_loss(config).to(device)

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
