# training/trainer_4class_j.py
"""
Dedicated Trainer for 4-Class J-Regularization Segmentation.
Optimizes CE + Dice + J-Reg (with zero diagonal) on 4-channel logits.
Logs true segmentation foreground Dice and individual loss components.
"""

import os
import csv
import time
from typing import Dict, Any, Optional
import torch
import torch.nn.functional as F

from training.trainer_utils import format_loss_components


class JReg4ClassTrainer:
    """Trainer for 4-Class J-Reg segmentation across GLaS, MoNuSeg, and MoNuSAC."""

    def __init__(
        self,
        model: torch.nn.Module,
        criterion: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        train_loader,
        device: torch.device,
        config: Dict[str, Any],
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        exp_dir: Optional[str] = None,
        val_loader = None,
    ):
        self.model = model
        self.criterion = criterion.to(device)
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        self.scheduler = scheduler

        training_cfg = config.get("training", {})
        self.epochs = int(training_cfg.get("epochs", config.get("epochs", 50)))
        self.grad_accum_steps = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))

        if exp_dir is not None:
            self.exp_dir = exp_dir
        else:
            chk_path = config.get("checkpoint", {}).get("path", "checkpoints/4class_j")
            exp_name = config.get("experiment", {}).get("name", "4class_j_run")
            self.exp_dir = os.path.join(chk_path, exp_name)
        os.makedirs(self.exp_dir, exist_ok=True)

        self.best_checkpoint_path = os.path.join(self.exp_dir, "best.pt")
        self.last_checkpoint_path = os.path.join(self.exp_dir, "latest.pt")
        self.history_path = os.path.join(self.exp_dir, "history.csv")

        self.resume = config.get("checkpoint", {}).get("resume", True)
        self.start_epoch = 1
        self.best_score = float("-inf")
        self.best_epoch = 0

        self._resume_if_needed()

    def _resume_if_needed(self) -> None:
        if not self.resume or not os.path.exists(self.last_checkpoint_path):
            return
        chk = torch.load(self.last_checkpoint_path, map_location=self.device)
        self.model.load_state_dict(chk["model_state_dict"])
        self.optimizer.load_state_dict(chk["optimizer_state_dict"])
        if self.scheduler is not None and "scheduler_state_dict" in chk and chk["scheduler_state_dict"]:
            self.scheduler.load_state_dict(chk["scheduler_state_dict"])
        self.start_epoch = chk.get("epoch", 0) + 1
        self.best_score = chk.get("best_score", float("-inf"))
        self.best_epoch = chk.get("best_epoch", 0)
        print(f"[JReg4ClassTrainer] Resumed from epoch {self.start_epoch - 1} (best score: {self.best_score:.4f})")

    def _save_checkpoint(self, epoch: int, score: float, is_best: bool = False) -> None:
        state = {
            "epoch": epoch,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "config": self.config,
        }
        torch.save(state, self.last_checkpoint_path)
        if is_best:
            torch.save(state, self.best_checkpoint_path)

        # Export self-contained standalone model for inference without model class code
        try:
            from utils.checkpoint import export_standalone_model
            last_standalone = os.path.splitext(self.last_checkpoint_path)[0] + "_standalone.pt"
            export_standalone_model(self.model, save_path=last_standalone)
            if is_best:
                best_standalone = os.path.splitext(self.best_checkpoint_path)[0] + "_standalone.pt"
                export_standalone_model(self.model, save_path=best_standalone)
        except Exception as e:
            print(f"[JReg4ClassTrainer] Warning: Standalone model export skipped: {e}")

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        ds = getattr(self.train_loader, "dataset", None)
        if ds is not None and hasattr(ds, "resample"):
            ds.resample()
        total_loss = 0.0
        loss_components_accum: Dict[str, float] = {}
        num_batches = len(self.train_loader)

        self.optimizer.zero_grad()

        for step, batch in enumerate(self.train_loader, start=1):
            image = batch["image"].to(self.device)
            target = batch["target_4class"].to(self.device)
            sdf = batch["sdf"].to(self.device) if "sdf" in batch and batch["sdf"] is not None else None
            mask = batch["loss_mask"].to(self.device) if "loss_mask" in batch and batch["loss_mask"] is not None else (
                batch["mask"].to(self.device) if "mask" in batch and batch["mask"] is not None else None
            )

            # 1. Forward Pass -> 4-channel logits [B, 4, H, W] (+ optional [B, 5, H, W] class_logits)
            outputs = self.model(image)
            if isinstance(outputs, (tuple, list)):
                logits = outputs[0]
                class_logits = outputs[1] if len(outputs) > 1 else None
            elif isinstance(outputs, dict):
                logits = outputs.get("seg", outputs.get("seg_logits", outputs.get("logits")))
                class_logits = outputs.get("classification", outputs.get("class", outputs.get("class_logits")))
            else:
                logits = outputs
                class_logits = None

            gt_class = batch["class_map"].to(self.device) if "class_map" in batch and batch["class_map"] is not None else None

            # 2. 4-Class J-Reg loss computation (and optional phenotype classification)
            loss, logs = self.criterion(logits, target, sdf=sdf, mask=mask, pred_class=class_logits, gt_class=gt_class)
            loss_scaled = loss / self.grad_accum_steps
            loss_scaled.backward()

            if step % self.grad_accum_steps == 0 or step == num_batches:
                self.optimizer.step()
                self.optimizer.zero_grad()

            total_loss += loss.item()
            for k, v in logs.items():
                if k not in ("total", "total_loss"):
                    val = float(v.detach() if isinstance(v, torch.Tensor) else v)
                    loss_components_accum[k] = loss_components_accum.get(k, 0.0) + val

        avg_loss = total_loss / max(1, num_batches)
        metrics = {"loss": avg_loss}
        for k, v in loss_components_accum.items():
            metrics[f"loss_{k}"] = v / max(1, num_batches)

        # 3. Derive Dice score directly from 1.0 - loss_dice
        if "dice" in loss_components_accum:
            dice = max(0.0, 1.0 - (loss_components_accum["dice"] / max(1, num_batches)))
        elif "loss_dice" in metrics:
            dice = max(0.0, 1.0 - metrics["loss_dice"])
        else:
            dice = 0.0
        metrics["dice"] = dice

        return metrics

    def validate_epoch(self, epoch: int) -> Dict[str, float]:
        if self.val_loader is None:
            return {}
        self.model.eval()
        total_loss = 0.0
        loss_components_accum: Dict[str, float] = {}
        total_fg_dice = 0.0
        num_batches = len(self.val_loader)

        with torch.no_grad():
            for step, batch in enumerate(self.val_loader, start=1):
                image = batch["image"].to(self.device)
                target_4class = batch["target_4class"].to(self.device)
                sdf = batch["sdf"].to(self.device) if "sdf" in batch and batch["sdf"] is not None else None
                mask = batch["loss_mask"].to(self.device) if "loss_mask" in batch and batch["loss_mask"] is not None else (batch["mask"].to(self.device) if "mask" in batch and batch["mask"] is not None else None)

                outputs = self.model(image)
                if isinstance(outputs, (tuple, list)):
                    logits = outputs[0]
                    class_logits = outputs[1] if len(outputs) > 1 else None
                elif isinstance(outputs, dict):
                    logits = outputs.get("seg", outputs.get("seg_logits", outputs.get("logits")))
                    class_logits = outputs.get("classification", outputs.get("class", outputs.get("class_logits")))
                else:
                    logits = outputs
                    class_logits = None

                gt_class = batch["class_map"].to(self.device) if "class_map" in batch and batch["class_map"] is not None else None
                loss, logs = self.criterion(logits, target_4class, sdf=sdf, mask=mask, pred_class=class_logits, gt_class=gt_class)
                total_loss += loss.item()
                for k, v in logs.items():
                    if k not in ("total", "total_loss"):
                        val = float(v.detach() if isinstance(v, torch.Tensor) else v)
                        loss_components_accum[k] = loss_components_accum.get(k, 0.0) + val

                # Foreground Dice: classes 1, 2, 3 (core, touching, gap) vs 0 (bg)
                probs = F.softmax(logits, dim=1)
                pred_fg = (probs[:, 1:, :, :].sum(dim=1) > 0.5).float()
                gt_fg = (target_4class > 0).float()
                if mask is not None:
                    m = mask.squeeze(1) if mask.ndim == 4 else mask
                    pred_fg = pred_fg * m
                    gt_fg = gt_fg * m
                inter = (pred_fg * gt_fg).sum(dim=(-2, -1))
                union = pred_fg.sum(dim=(-2, -1)) + gt_fg.sum(dim=(-2, -1))
                dice_batch = ((2.0 * inter + 1e-6) / (union + 1e-6)).mean().item()
                total_fg_dice += dice_batch

        avg_loss = total_loss / max(1, num_batches)
        avg_dice = total_fg_dice / max(1, num_batches)
        return {"val_loss": avg_loss, "val_dice": avg_dice}

    def fit(self) -> None:
        file_exists = os.path.exists(self.history_path)
        csv_header_written = file_exists

        print(f"\n[JReg4ClassTrainer] Starting training: epochs={self.epochs}, output={self.exp_dir}")
        for epoch in range(self.start_epoch, self.epochs + 1):
            t0 = time.time()
            metrics = self.train_epoch(epoch)
            elapsed = time.time() - t0

            lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler:
                self.scheduler.step()

            # If validation loader is present (MoNuSeg holdout val), score and save best based on val_dice
            if self.val_loader is not None:
                val_metrics = self.validate_epoch(epoch)
                metrics.update(val_metrics)
                score = val_metrics["val_dice"]
            else:
                score = metrics["dice"]

            is_best = score > self.best_score
            if is_best:
                self.best_score = score
                self.best_epoch = epoch

            self._save_checkpoint(epoch, score, is_best=is_best)

            loss_comps = {k: metrics[k] for k in metrics if k.startswith("loss_")}
            extra_keys = ["val_loss", "val_dice"] if self.val_loader is not None else []
            fieldnames = ["epoch", "loss", "dice"] + extra_keys + sorted(loss_comps.keys()) + ["lr", "time_sec"]

            write_mode = "a" if csv_header_written else "w"
            with open(self.history_path, mode=write_mode, newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if not csv_header_written:
                    writer.writeheader()
                    csv_header_written = True
                row = {
                    "epoch": epoch,
                    "loss": f"{metrics['loss']:.4f}",
                    "dice": f"{metrics['dice']:.4f}",
                    "lr": f"{lr:.6e}",
                    "time_sec": f"{elapsed:.1f}",
                }
                if self.val_loader is not None:
                    row["val_loss"] = f"{metrics.get('val_loss', 0.0):.4f}"
                    row["val_dice"] = f"{metrics.get('val_dice', 0.0):.4f}"
                for k, v in loss_comps.items():
                    row[k] = f"{v:.4f}"
                writer.writerow(row)
                f.flush()

            comp_str = format_loss_components(loss_comps)
            best_marker = " *" if is_best else ""
            val_str = f" | Val Loss: {metrics.get('val_loss', 0.0):.4f} | Val Dice: {metrics.get('val_dice', 0.0):.4f}" if self.val_loader is not None else ""
            print(f"Epoch {epoch:03d}/{self.epochs:03d} | Loss: {metrics['loss']:.4f} | Dice: {metrics['dice']:.4f}{val_str} | LR: {lr:.2e} | Time: {elapsed:.1f}s{best_marker}")
            print(f"  [Performance] Dice: {metrics['dice']:.4f}{val_str}")
            if comp_str:
                print(f"  [Loss Components] {comp_str}")

        metric_name = "Val Dice" if self.val_loader is not None else "Dice"
        print(f"\n[JReg4ClassTrainer] Training complete. Best {metric_name}: {self.best_score:.4f} at epoch {self.best_epoch}")

