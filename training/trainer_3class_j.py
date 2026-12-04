# training/trainer_3class_j.py
"""
Dedicated Trainer for 3-Class J-Regularization Segmentation.
Optimizes CE + Dice + J-Reg on 3-channel logits (0: BG, 1: Interior, 2: Touching).
Logs true segmentation foreground Dice and individual loss components.
"""

import os
import csv
import time
from typing import Dict, Any, Optional
import torch
import torch.nn.functional as F

from training.trainer_utils import format_loss_components


class JReg3ClassTrainer:
    """Trainer for 3-Class J-Reg segmentation across GLaS, MoNuSeg, and MoNuSAC."""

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
            chk_path = config.get("checkpoint", {}).get("path", "checkpoints/3class_j")
            exp_name = config.get("experiment", {}).get("name", "3class_j_run")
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
        print(f"[JReg3ClassTrainer] Resumed from epoch {self.start_epoch - 1} (best score: {self.best_score:.4f})")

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
            print(f"[JReg3ClassTrainer] Warning: Standalone model export skipped: {e}")

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        ds = getattr(self.train_loader, "dataset", None)
        if ds is not None and hasattr(ds, "resample"):
            ds.resample()
        total_loss = 0.0
        total_fg_dice = 0.0
        loss_component_sums: Dict[str, float] = {}
        num_batches = len(self.train_loader)
        self.optimizer.zero_grad()

        for step, batch in enumerate(self.train_loader, start=1):
            images = batch["image"].to(self.device, non_blocking=True)
            target_3class = batch["target_3class"].to(self.device, non_blocking=True)
            sdf = batch["sdf"].to(self.device, non_blocking=True) if "sdf" in batch and batch["sdf"] is not None else None
            loss_mask = batch.get("loss_mask")
            if loss_mask is not None:
                loss_mask = loss_mask.to(self.device, non_blocking=True)

            outputs = self.model(images)
            if isinstance(outputs, (tuple, list)):
                logits = outputs[0]
                class_logits = outputs[1] if len(outputs) > 1 else None
            elif isinstance(outputs, dict):
                logits = outputs.get("seg_logits", outputs.get("logits", outputs.get("seg", list(outputs.values())[0])))
                class_logits = outputs.get("classification", outputs.get("class", outputs.get("class_logits")))
            else:
                logits = outputs
                class_logits = None

            gt_class = batch["class_map"].to(self.device, non_blocking=True) if "class_map" in batch and batch["class_map"] is not None else None

            if hasattr(self.criterion, "forward"):
                import inspect
                sig = inspect.signature(self.criterion.forward)
                kwargs = {}
                if "sdf" in sig.parameters:
                    kwargs["sdf"] = sdf
                if "mask" in sig.parameters:
                    kwargs["mask"] = loss_mask
                if "pred_class" in sig.parameters:
                    kwargs["pred_class"] = class_logits
                if "gt_class" in sig.parameters:
                    kwargs["gt_class"] = gt_class
                loss_out = self.criterion(logits, target_3class, **kwargs)
            else:
                loss_out = self.criterion(logits, target_3class)

            if isinstance(loss_out, tuple):
                loss, logs = loss_out[0], loss_out[1]
            else:
                loss, logs = loss_out, {}

            loss_scaled = loss / self.grad_accum_steps
            loss_scaled.backward()

            if step % self.grad_accum_steps == 0 or step == num_batches:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                self.optimizer.zero_grad()

            total_loss += loss.item()
            for k, v in logs.items():
                val = v.item() if isinstance(v, torch.Tensor) else float(v)
                loss_component_sums[k] = loss_component_sums.get(k, 0.0) + val

            # True foreground Dice: foreground = (class 1 | class 2)
            with torch.no_grad():
                probs = F.softmax(logits, dim=1)
                pred_fg = (probs[:, 1:, :, :].sum(dim=1) > 0.5).float()
                gt_fg = (target_3class > 0).float()
                if loss_mask is not None:
                    m = loss_mask.squeeze(1) if loss_mask.ndim == 4 else loss_mask
                    pred_fg = pred_fg * m
                    gt_fg = gt_fg * m
                inter = (pred_fg * gt_fg).sum(dim=(-2, -1))
                union = pred_fg.sum(dim=(-2, -1)) + gt_fg.sum(dim=(-2, -1))
                dice_batch = ((2.0 * inter + 1e-6) / (union + 1e-6)).mean().item()
                total_fg_dice += dice_batch

        avg_loss = total_loss / max(1, num_batches)
        avg_fg_dice = total_fg_dice / max(1, num_batches)
        avg_components = {k: v / max(1, num_batches) for k, v in loss_component_sums.items()}

        if self.scheduler is not None:
            self.scheduler.step()

        metrics = {"loss": avg_loss, "fg_dice": avg_fg_dice, **avg_components}
        return metrics

    def validate_epoch(self, epoch: int) -> Dict[str, float]:
        if self.val_loader is None:
            return {}
        self.model.eval()
        total_loss = 0.0
        loss_component_sums: Dict[str, float] = {}
        total_fg_dice = 0.0
        num_batches = len(self.val_loader)

        with torch.no_grad():
            for batch in self.val_loader:
                images = batch["image"].to(self.device)
                target_3class = batch["target_3class"].to(self.device)
                sdf = batch.get("sdf")
                if sdf is not None:
                    sdf = sdf.to(self.device)
                loss_mask = batch.get("loss_mask")
                if loss_mask is not None:
                    loss_mask = loss_mask.to(self.device)

                outputs = self.model(images)
                if isinstance(outputs, (tuple, list)):
                    logits = outputs[0]
                    class_logits = outputs[1] if len(outputs) > 1 else None
                elif isinstance(outputs, dict):
                    logits = outputs.get("seg_logits", outputs.get("logits", outputs.get("seg", list(outputs.values())[0])))
                    class_logits = outputs.get("classification", outputs.get("class", outputs.get("class_logits")))
                else:
                    logits = outputs
                    class_logits = None

                gt_class = batch["class_map"].to(self.device) if "class_map" in batch and batch["class_map"] is not None else None
                loss, logs = self.criterion(
                    logits, target_3class, sdf=sdf, mask=loss_mask, pred_class=class_logits, gt_class=gt_class
                )

                total_loss += loss.item()
                for k, v in logs.items():
                    val = v.item() if isinstance(v, torch.Tensor) else float(v)
                    loss_component_sums[k] = loss_component_sums.get(k, 0.0) + val

                probs = F.softmax(logits, dim=1)
                pred_fg = (probs[:, 1:, :, :].sum(dim=1) > 0.5).float()
                gt_fg = (target_3class > 0).float()
                if loss_mask is not None:
                    m = loss_mask.squeeze(1) if loss_mask.ndim == 4 else loss_mask
                    pred_fg = pred_fg * m
                    gt_fg = gt_fg * m
                inter = (pred_fg * gt_fg).sum(dim=(-2, -1))
                union = pred_fg.sum(dim=(-2, -1)) + gt_fg.sum(dim=(-2, -1))
                dice_batch = ((2.0 * inter + 1e-6) / (union + 1e-6)).mean().item()
                total_fg_dice += dice_batch

        avg_loss = total_loss / max(1, num_batches)
        avg_fg_dice = total_fg_dice / max(1, num_batches)
        return {"val_loss": avg_loss, "val_dice": avg_fg_dice}

    def fit(self) -> None:
        print(f"\n[JReg3ClassTrainer] Starting training for {self.epochs} epochs...")
        print(f"[JReg3ClassTrainer] Checkpoints: {self.exp_dir}")

        for epoch in range(self.start_epoch, self.epochs + 1):
            t0 = time.time()
            metrics = self.train_epoch(epoch)
            elapsed = time.time() - t0

            loss = metrics["loss"]
            fg_dice = metrics["fg_dice"]
            comp_str = format_loss_components({k: v for k, v in metrics.items() if k not in ("loss", "fg_dice", "val_loss", "val_dice")})

            lr = self.optimizer.param_groups[0]["lr"]

            # If validation loader is present (MoNuSeg holdout val), score and save best based on val_dice
            if self.val_loader is not None:
                val_metrics = self.validate_epoch(epoch)
                metrics.update(val_metrics)
                score = val_metrics["val_dice"]
                val_str = f" | Val Loss: {val_metrics['val_loss']:.4f} | Val Dice: {score:.4f}"
            else:
                score = fg_dice
                val_str = ""

            print(f"Epoch {epoch:03d}/{self.epochs:03d} [{elapsed:.1f}s] - Loss: {loss:.4f} | FG Dice: {fg_dice:.4f}{val_str} | LR: {lr:.2e} {comp_str}")

            is_best = score > self.best_score
            if is_best:
                self.best_score = score
                self.best_epoch = epoch
                metric_name = "Val Dice" if self.val_loader is not None else "FG Dice"
                print(f"  --> Best {metric_name} updated: {self.best_score:.4f} at epoch {epoch}")

            self._save_checkpoint(epoch, score=score, is_best=is_best)
            self._write_history(epoch, metrics, elapsed, lr)

        metric_name = "Val Dice" if self.val_loader is not None else "FG Dice"
        print(f"\n[JReg3ClassTrainer] Training complete. Best {metric_name}: {self.best_score:.4f} at epoch {self.best_epoch}\n")

    def _write_history(self, epoch: int, metrics: Dict[str, float], elapsed: float, lr: float) -> None:
        file_exists = os.path.exists(self.history_path)
        with open(self.history_path, mode="a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                header = ["epoch", "loss", "fg_dice", "lr", "time"] + [k for k in metrics if k not in ("loss", "fg_dice")]
                writer.writerow(header)
            row = [epoch, f"{metrics['loss']:.5f}", f"{metrics['fg_dice']:.5f}", f"{lr:.2e}", f"{elapsed:.1f}"] + [f"{metrics[k]:.5f}" for k in metrics if k not in ("loss", "fg_dice")]
            writer.writerow(row)
