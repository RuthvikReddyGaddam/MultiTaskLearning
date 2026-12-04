# training/trainer_phenotype.py
"""
Dedicated Trainer for MoNuSAC Nuclear Segmentation and Phenotype Classification.
Optimizes Segmentation (BCE/CE + Dice) + Phenotype Classification (CrossEntropy).
Logs nuclear segmentation Dice, phenotype pixel accuracy, and individual loss components.
"""

import os
import csv
import time
from typing import Dict, Any, Optional
import torch
import torch.nn.functional as F

from training.trainer_utils import format_loss_components


class PhenotypeTrainer:
    """Trainer for MoNuSAC segmentation + phenotype classification."""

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
        self.device = device
        self.config = config
        self.scheduler = scheduler
        self.val_loader = val_loader

        training_cfg = config.get("training", {})
        self.epochs = int(training_cfg.get("epochs", config.get("epochs", 50)))
        self.grad_accum_steps = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))

        if exp_dir is not None:
            self.exp_dir = exp_dir
        else:
            chk_path = config.get("checkpoint", {}).get("path", "checkpoints/phenotype")
            exp_name = config.get("experiment", {}).get("name", "phenotype_run")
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
        print(f"[PhenotypeTrainer] Resumed from epoch {self.start_epoch - 1} (best score: {self.best_score:.4f})")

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
            print(f"[PhenotypeTrainer] Warning: Standalone model export skipped: {e}")

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        ds = getattr(self.train_loader, "dataset", None)
        if ds is not None and hasattr(ds, "resample"):
            ds.resample()
        total_loss = 0.0
        correct_cls = 0
        total_cls_pixels = 0
        loss_components_accum: Dict[str, float] = {}
        num_batches = len(self.train_loader)

        self.optimizer.zero_grad()

        for step, batch in enumerate(self.train_loader, start=1):
            image = batch["image"].to(self.device)
            binary_mask = (batch["binary_mask"].to(self.device) > 0).float()
            class_map = batch["class_map"].to(self.device)
            target_4class = batch.get("target_4class")
            if target_4class is not None:
                target_4class = target_4class.to(self.device)
            sdf = batch["sdf"].to(self.device) if "sdf" in batch and batch["sdf"] is not None else None
            mask = batch["loss_mask"].to(self.device) if "loss_mask" in batch and batch["loss_mask"] is not None else (
                batch["mask"].to(self.device) if "mask" in batch and batch["mask"] is not None else None
            )

            # 1. Forward Pass -> seg_logits and class_logits
            outputs = self.model(image)
            if isinstance(outputs, (tuple, list)):
                seg_logits = outputs[0]
                class_logits = outputs[1] if len(outputs) > 1 else None
            elif isinstance(outputs, dict):
                seg_logits = outputs.get("seg", outputs.get("monusac_seg"))
                class_logits = outputs.get("class", outputs.get("monusac_class"))
            else:
                seg_logits = outputs
                class_logits = None

            # 2. Determine target based on head channel dimension
            if seg_logits.shape[1] == 1:
                seg_target = binary_mask
            elif seg_logits.shape[1] == 3 and "target_3class" in batch and batch["target_3class"] is not None:
                seg_target = batch["target_3class"].to(self.device)
            else:
                seg_target = target_4class if target_4class is not None else binary_mask.squeeze(1).long()

            # 3. Compute combined loss (optional Topology)
            loss, logs = self.criterion(
                seg_logits, seg_target, sdf=sdf, pred_class=class_logits, gt_class=class_map, mask=mask
            )

            # Measure classification pixel accuracy over foreground pixels
            if class_logits is not None:
                fg_mask = (class_map > 0)
                if fg_mask.any():
                    pred_labels = class_logits.argmax(dim=1)
                    correct_cls += (pred_labels[fg_mask] == class_map[fg_mask]).sum().item()
                    total_cls_pixels += fg_mask.sum().item()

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
        cls_acc = (correct_cls / max(1, total_cls_pixels)) if total_cls_pixels > 0 else 0.0

        metrics = {"loss": avg_loss, "cls_acc": cls_acc}
        for k, v in loss_components_accum.items():
            metrics[f"loss_{k}"] = v / max(1, num_batches)

        # 4. Derive Dice score directly from 1.0 - loss_dice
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
        total_correct = 0
        total_valid = 0
        dice_accum = 0.0
        num_batches = len(self.val_loader)

        with torch.no_grad():
            for batch in self.val_loader:
                batch_gpu = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                images = batch_gpu["image"]

                outputs = self.model(images)
                loss, logs = self.criterion(outputs, batch_gpu)
                total_loss += float(loss.detach())

                if isinstance(outputs, dict) and "classification" in outputs:
                    logits = outputs["classification"]
                    gt = batch_gpu.get("class_map", batch_gpu.get("target_4class"))
                    if gt is not None:
                        pred_cls = torch.argmax(logits, dim=1)
                        valid_mask = (gt > 0)
                        if valid_mask.any():
                            total_correct += int((pred_cls[valid_mask] == gt[valid_mask]).sum().item())
                            total_valid += int(valid_mask.sum().item())

                if "dice" in logs:
                    d_val = float(logs["dice"].detach() if isinstance(logs["dice"], torch.Tensor) else logs["dice"])
                    dice_accum += max(0.0, 1.0 - d_val)

        val_loss = total_loss / max(1, num_batches)
        val_acc = float(total_correct) / float(max(1, total_valid)) if total_valid > 0 else 0.0
        val_dice = dice_accum / max(1, num_batches) if dice_accum > 0 else 0.0
        val_score = 0.5 * val_dice + 0.5 * val_acc

        return {
            "val_loss": val_loss,
            "val_dice": val_dice,
            "val_cls_acc": val_acc,
            "val_score": val_score,
        }

    def fit(self) -> None:
        file_exists = os.path.exists(self.history_path)
        csv_header_written = file_exists

        print(f"\n[PhenotypeTrainer] Starting training: epochs={self.epochs}, output={self.exp_dir}")
        for epoch in range(self.start_epoch, self.epochs + 1):
            t0 = time.time()
            metrics = self.train_epoch(epoch)
            val_metrics = self.validate_epoch(epoch) if self.val_loader is not None else {}
            elapsed = time.time() - t0

            lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler:
                self.scheduler.step()

            # Score tracking: use validation score if val_loader present, else training score
            if self.val_loader is not None and val_metrics:
                score = val_metrics.get("val_score", 0.0)
            else:
                score = 0.5 * metrics["dice"] + 0.5 * metrics["cls_acc"]

            is_best = score > self.best_score
            if is_best:
                self.best_score = score
                self.best_epoch = epoch

            self._save_checkpoint(epoch, score, is_best=is_best)

            loss_comps = {k: metrics[k] for k in metrics if k.startswith("loss_")}
            extra_val_fields = ["val_loss", "val_dice", "val_cls_acc", "val_score"] if self.val_loader is not None else []
            fieldnames = ["epoch", "loss", "dice", "cls_acc"] + extra_val_fields + sorted(loss_comps.keys()) + ["lr", "time_sec"]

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
                    "cls_acc": f"{metrics['cls_acc']:.4f}",
                    "lr": f"{lr:.6e}",
                    "time_sec": f"{elapsed:.1f}",
                }
                if self.val_loader is not None and val_metrics:
                    row["val_loss"] = f"{val_metrics['val_loss']:.4f}"
                    row["val_dice"] = f"{val_metrics['val_dice']:.4f}"
                    row["val_cls_acc"] = f"{val_metrics['val_cls_acc']:.4f}"
                    row["val_score"] = f"{val_metrics['val_score']:.4f}"
                for k, v in loss_comps.items():
                    row[k] = f"{v:.4f}"
                writer.writerow(row)
                f.flush()

            comp_str = format_loss_components(loss_comps)
            best_marker = " *" if is_best else ""
            val_str = ""
            if self.val_loader is not None and val_metrics:
                val_str = f" | Val Loss: {val_metrics['val_loss']:.4f} | Val Dice: {val_metrics['val_dice']:.4f} | Val ClsAcc: {val_metrics['val_cls_acc']:.4f}"
            print(f"Epoch {epoch:03d}/{self.epochs:03d} | Loss: {metrics['loss']:.4f} | Dice: {metrics['dice']:.4f} | ClsAcc: {metrics['cls_acc']:.4f}{val_str} | LR: {lr:.2e} | Time: {elapsed:.1f}s{best_marker}")
            print(f"  [Performance] Dice: {metrics['dice']:.4f} | ClsAcc: {metrics['cls_acc']:.4f}")
            if comp_str:
                print(f"  [Loss Components] {comp_str}")

        metric_name = "Val Score" if self.val_loader is not None else "Best Score"
        print(f"\n[PhenotypeTrainer] Training complete. {metric_name}: {self.best_score:.4f} at epoch {self.best_epoch}")

