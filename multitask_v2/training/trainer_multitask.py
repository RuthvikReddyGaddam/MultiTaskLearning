# training/trainer_multitask.py

import os
import csv
import time
from typing import Dict, Any, Optional
import torch
import torch.nn.functional as F

from metrics.monusac_training_metrics import compute_dice_iou_binary, compute_multiclass_metrics
from training.trainer_utils import format_loss_components


class MultiTaskTrainer:
    """
    Dedicated Multi-Task Trainer for:
      - GLaS (Gland segmentation + 2D flow field)
      - MoNuSeg (Nuclei segmentation + 2D flow field)
      - MoNuSAC (Nuclei segmentation + 2D flow field + 4-class classification)

    Features:
      - Sliced forward pass with task_ids
      - Strict zero-gradient preservation for inactive heads
      - Epoch-boundary resampling for minority cell types in MoNuSAC
      - Comprehensive per-task and aggregate metric tracking
      - Checkpoint saving (best.pt, latest.pt) and history.csv logging
    """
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
        self.device = device
        import torch.distributed as dist
        self.is_distributed = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        self.rank = dist.get_rank() if self.is_distributed else 0
        self.world_size = dist.get_world_size() if self.is_distributed else 1
        self.is_main_process = (self.rank == 0)
        self.raw_model = model.module if hasattr(model, "module") else model
        self.criterion = criterion.to(device) if hasattr(criterion, "to") else criterion
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.scheduler = scheduler

        # Training epochs & gradient accumulation
        training_cfg = config.get("training", {})
        self.epochs = int(training_cfg.get("epochs", config.get("epochs", 50)))
        self.grad_accum_steps = max(1, int(training_cfg.get("gradient_accumulation_steps", 1)))

        # Experiment output directory
        if exp_dir is not None:
            self.exp_dir = exp_dir
        else:
            chk_path = config.get("checkpoint", {}).get("path", "checkpoints/multitask")
            exp_name = config.get("experiment", {}).get("name", "multitask_512_run")
            self.exp_dir = os.path.join(chk_path, exp_name)
        os.makedirs(self.exp_dir, exist_ok=True)

        self.best_checkpoint_path = os.path.join(self.exp_dir, "best.pt")
        self.last_checkpoint_path = os.path.join(self.exp_dir, "latest.pt")
        self.history_path = os.path.join(self.exp_dir, "history.csv")

        # Resume state
        self.resume = config.get("checkpoint", {}).get("resume", True)
        self.start_epoch = 1
        self.best_score = float("-inf")
        self.best_epoch = 0

        self._resume_if_needed()

    def _resume_if_needed(self) -> None:
        """Loads last checkpoint if resume is True and file exists, else starts from scratch."""
        if not self.resume:
            print("[MultiTaskTrainer] Starting training from scratch at epoch 1.")
            return

        if not os.path.exists(self.last_checkpoint_path):
            print(f"[MultiTaskTrainer] No checkpoint found at {self.last_checkpoint_path}. Starting from scratch.")
            return

        print(f"[MultiTaskTrainer] Resuming from checkpoint: {self.last_checkpoint_path}")
        checkpoint = torch.load(self.last_checkpoint_path, map_location=self.device)

        self.raw_model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

        self.start_epoch = checkpoint.get("epoch", 0) + 1
        self.best_score = checkpoint.get("best_score", float("-inf"))
        self.best_epoch = checkpoint.get("best_epoch", 0)
        print(f"[MultiTaskTrainer] Resumed from epoch {self.start_epoch - 1} (best score: {self.best_score:.4f} at epoch {self.best_epoch})")

    def _save_checkpoint(self, epoch: int, is_best: bool, metrics: Dict[str, float]) -> None:
        """Saves latest and best checkpoints (rank 0 only)."""
        if not self.is_main_process:
            return
        checkpoint = {
            "epoch": epoch,
            "best_score": self.best_score,
            "best_epoch": self.best_epoch,
            "metrics": metrics,
            "model_state_dict": self.raw_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
        }
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()

        torch.save(checkpoint, self.last_checkpoint_path)
        if is_best:
            torch.save(checkpoint, self.best_checkpoint_path)
            print(f"[*] Best checkpoint updated at epoch {epoch} (score: {self.best_score:.4f})")

        # Export self-contained standalone model for inference without model class code
        try:
            from utils.checkpoint import export_standalone_model
            last_standalone = os.path.splitext(self.last_checkpoint_path)[0] + "_standalone.pt"
            export_standalone_model(self.raw_model, save_path=last_standalone)
            if is_best:
                best_standalone = os.path.splitext(self.best_checkpoint_path)[0] + "_standalone.pt"
                export_standalone_model(self.raw_model, save_path=best_standalone)
        except Exception as e:
            print(f"[MultiTaskTrainer] Warning: Standalone model export skipped: {e}")

    def _log_history(self, epoch: int, metrics: Dict[str, float], run_time: float) -> None:
        """Appends one epoch metrics row to CSV file (rank 0 only), safely expanding headers if new columns appear."""
        if not self.is_main_process:
            return
        file_exists = os.path.exists(self.history_path)
        new_fieldnames = ["epoch", "time_sec", "lr"] + list(metrics.keys())

        lr = self.optimizer.param_groups[0]["lr"]
        row = {"epoch": epoch, "time_sec": f"{run_time:.2f}", "lr": f"{lr:.6e}"}
        for k, v in metrics.items():
            row[k] = f"{v:.4f}" if isinstance(v, float) else v

        if not file_exists:
            with open(self.history_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=new_fieldnames)
                writer.writeheader()
                writer.writerow(row)
            return

        with open(self.history_path, mode="r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            missing_fields = [k for k in new_fieldnames if k not in existing_fields]
            existing_rows = list(reader) if missing_fields else None

        if missing_fields:
            merged_fields = existing_fields + missing_fields
            with open(self.history_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=merged_fields, extrasaction="ignore")
                writer.writeheader()
                for prev in (existing_rows or []):
                    writer.writerow(prev)
                writer.writerow(row)
        else:
            with open(self.history_path, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=existing_fields, extrasaction="ignore")
                writer.writerow(row)

    @staticmethod
    def _log_nan_diagnostics(
        stage: str,
        batch_idx: int,
        batch: Dict[str, Any],
        images: torch.Tensor,
        preds: Dict[str, Any],
        batch_logs: Dict[str, Any],
        bad_param: Optional[str] = None,
    ) -> None:
        patch_names = batch.get("patch_names", [])
        img_finite = bool(torch.isfinite(images).all().item())
        img_min = float(images.min().item()) if images.numel() > 0 else 0.0
        img_max = float(images.max().item()) if images.numel() > 0 else 0.0

        pred_stats = {}
        if isinstance(preds, dict):
            seen_ids = set()
            for k, v in preds.items():
                if torch.is_tensor(v) and id(v) not in seen_ids:
                    seen_ids.add(id(v))
                    absmax = float(torch.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0).abs().max().item())
                    pred_stats[k] = f"finite={bool(torch.isfinite(v).all().item())},absmax={absmax:.3e}"

        scalar_logs = {
            k: round(float(v.detach().item() if torch.is_tensor(v) else v), 5)
            for k, v in (batch_logs or {}).items()
        }
        print(
            f"\n[Warning] Batch {batch_idx + 1} skipped ({stage} non-finite). "
            f"patches={patch_names}, img_finite={img_finite} [{img_min:.4f}, {img_max:.4f}], "
            f"bad_param={bad_param}, preds={pred_stats}, logs={scalar_logs}"
        )

    def _prepare_subbatch(self, sub: Dict[str, Any]) -> Dict[str, Any]:
        images = sub["image"].to(self.device, non_blocking=True)
        task_ids = sub["task_id"].to(self.device, non_blocking=True)
        target_4class = sub["target_4class"].to(self.device, non_blocking=True)
        binary_masks = (sub["binary_mask"].to(self.device, non_blocking=True) > 0).float()
        class_maps = sub["class_map"].to(self.device, non_blocking=True)

        batch_gpu = {
            "image": images,
            "task_id": task_ids,
            "task_ids": task_ids,
            "target_4class": target_4class,
            "target_3class": sub["target_3class"].to(self.device, non_blocking=True) if "target_3class" in sub else target_4class,
            "binary_mask": binary_masks,
            "class_map": class_maps,
            "hv_map": sub["hv_map"].to(self.device, non_blocking=True) if "hv_map" in sub and sub["hv_map"] is not None else None,
            "sdf": sub["sdf"].to(self.device, non_blocking=True) if "sdf" in sub and sub["sdf"] is not None else None,
            "is_gland": sub.get("is_gland"),
            "is_monuseg": sub.get("is_monuseg"),
            "is_monusac": sub.get("is_monusac"),
        }
        if "class_mask" in sub and sub["class_mask"] is not None:
            batch_gpu["class_mask"] = sub["class_mask"].to(self.device, non_blocking=True)
        if "boundary_mask" in sub and sub["boundary_mask"] is not None:
            batch_gpu["boundary_mask"] = sub["boundary_mask"].to(self.device, non_blocking=True)
        if "loss_mask" in sub and sub["loss_mask"] is not None:
            batch_gpu["loss_mask"] = sub["loss_mask"].to(self.device, non_blocking=True)
        elif "mask" in sub and sub["mask"] is not None:
            batch_gpu["loss_mask"] = sub["mask"].to(self.device, non_blocking=True)
        return batch_gpu

    def _forward_subbatch(self, batch_gpu: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        images = batch_gpu["image"]
        task_ids = batch_gpu["task_ids"]
        try:
            outputs = self.model(images, task_ids=task_ids)
        except TypeError:
            outputs = self.model(images)

        if isinstance(outputs, dict):
            return outputs
        if isinstance(outputs, (tuple, list)):
            seg_out = outputs[0]
            flow_out = None
            cls_out = None
            if len(outputs) >= 3:
                flow_out = outputs[1] if (outputs[1] is not None and outputs[1].shape[1] == 2) else outputs[2]
                cls_out = outputs[2] if flow_out is outputs[1] else outputs[1]
            elif len(outputs) == 2 and outputs[1] is not None:
                if outputs[1].shape[1] == 2:
                    flow_out = outputs[1]
                else:
                    cls_out = outputs[1]
            preds = {
                "glas_seg": seg_out, "gland_seg": seg_out,
                "monuseg_seg": seg_out, "monusac_seg": seg_out,
                "segmentation": seg_out, "cell_seg": seg_out,
            }
            if flow_out is not None:
                preds.update({
                    "monuseg_flow": flow_out, "monusac_flow": flow_out, "cell_flow": flow_out,
                })
            if cls_out is not None:
                preds.update({
                    "monusac_class": cls_out, "cell_class": cls_out, "classification": cls_out,
                })
            return preds
        return {
            "glas_seg": outputs, "gland_seg": outputs,
            "monuseg_seg": outputs, "monusac_seg": outputs,
            "segmentation": outputs, "cell_seg": outputs,
        }

    def train_one_epoch(self, epoch: int = 1) -> Dict[str, float]:
        """Runs one full training epoch across the multi-task balanced dataloader (uniform or mixed-resolution)."""
        self.model.train()
        if hasattr(self.criterion, "train"):
            self.criterion.train()

        # Sync epoch across DDP batch sampler & resample minority MoNuSAC classes deterministically
        batch_sampler = getattr(self.train_loader, "batch_sampler", None)
        if batch_sampler is not None and hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(epoch)
        dataset = getattr(self.train_loader, "dataset", None)
        if dataset is not None and hasattr(dataset, "monusac_dataset") and hasattr(dataset.monusac_dataset, "resample"):
            dataset.monusac_dataset.resample()

        total_loss = 0.0
        loss_components_accum: Dict[str, float] = {}
        num_batches = len(self.train_loader)

        glas_dice_sum, glas_iou_sum, n_glas = 0.0, 0.0, 0
        monuseg_dice_sum, monuseg_iou_sum, n_monuseg = 0.0, 0.0, 0
        monusac_dice_sum, monusac_iou_sum, n_monusac = 0.0, 0.0, 0
        monusac_cls_dice_sum, monusac_cls_iou_sum = 0.0, 0.0
        glas_neg_bg_sum, n_glas_neg = 0.0, 0

        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(self.train_loader):
            # Support both mixed-resolution (gland 512px + cell 256px) and uniform-resolution batches
            if batch.get("mixed_resolution", False):
                sub_batches = [batch[k] for k in ("gland", "cell") if k in batch and batch[k]]
            else:
                sub_batches = [batch]

            batch_total_loss = 0.0
            batch_valid = True
            last_images = None
            last_preds = None
            last_logs = {}

            for sub_idx, sub in enumerate(sub_batches):
                batch_gpu = self._prepare_subbatch(sub)
                images = batch_gpu["image"]
                task_ids = batch_gpu["task_ids"]
                binary_masks = batch_gpu["binary_mask"]
                class_maps = batch_gpu["class_map"]

                # Under DDP, defer gradient all-reduce on intermediate sub-batches (gland)
                # and synchronize once on the final sub-batch (cell) of the optimizer step.
                is_sync_step = (
                    (sub_idx == len(sub_batches) - 1)
                    and ((batch_idx + 1) % self.grad_accum_steps == 0 or (batch_idx + 1) == num_batches)
                )
                use_no_sync = self.is_distributed and hasattr(self.model, "no_sync") and not is_sync_step
                if use_no_sync:
                    with self.model.no_sync():
                        preds = self._forward_subbatch(batch_gpu)
                        loss, batch_logs = self.criterion(preds, batch_gpu)
                        if torch.isfinite(loss):
                            loss_scaled = loss / self.grad_accum_steps
                            loss_scaled.backward()
                else:
                    preds = self._forward_subbatch(batch_gpu)
                    loss, batch_logs = self.criterion(preds, batch_gpu)
                    if torch.isfinite(loss):
                        loss_scaled = loss / self.grad_accum_steps
                        loss_scaled.backward()

                last_images = images
                last_preds = preds
                last_logs = batch_logs

                if not torch.isfinite(loss):
                    self._log_nan_diagnostics("loss", batch_idx, sub, images, preds, batch_logs)
                    self.optimizer.zero_grad(set_to_none=True)
                    batch_valid = False
                    del loss, preds, batch_gpu
                    break

                batch_total_loss += float(loss.detach())
                for k, v in batch_logs.items():
                    if k == "total_loss":
                        continue
                    loss_components_accum[k] = loss_components_accum.get(k, 0.0) + float(
                        v.detach() if isinstance(v, torch.Tensor) else v
                    )

                with torch.no_grad():
                    is_gland = (task_ids == 0)
                    is_monuseg = (task_ids == 1)
                    is_monusac = (task_ids == 2)
                    is_cell = is_monuseg | is_monusac

                    k_g = int(is_gland.sum().item())
                    p_gland = preds.get("gland_seg", preds.get("glas_seg"))
                    if k_g > 0 and p_gland is not None:
                        if p_gland.shape[0] == images.shape[0]:
                            p_gland = p_gland[is_gland]
                        p_argmax = p_gland.argmax(dim=1) if p_gland.shape[1] > 1 else (torch.sigmoid(p_gland) > 0.5).long().squeeze(1)
                        p_bin = ((p_argmax == 1) | (p_argmax == 2)).float().unsqueeze(1) if p_gland.shape[1] > 1 else p_argmax.float().unsqueeze(1)
                        d, i = compute_dice_iou_binary(p_bin, binary_masks[is_gland])
                        glas_dice_sum += d * k_g
                        glas_iou_sum += i * k_g
                        n_glas += k_g

                    k_m = int(is_monuseg.sum().item())
                    p_cell_monuseg = preds.get("monuseg_seg")
                    if p_cell_monuseg is not None and p_cell_monuseg.shape[0] == images.shape[0]:
                        p_cell_monuseg = p_cell_monuseg[is_monuseg]
                    elif p_cell_monuseg is None and "cell_seg" in preds:
                        p_c = preds["cell_seg"]
                        if p_c.shape[0] == images.shape[0]:
                            p_cell_monuseg = p_c[is_monuseg]
                        elif is_cell.any() and p_c.shape[0] == is_cell.sum().item():
                            p_cell_monuseg = p_c[task_ids[is_cell] == 1]
                        else:
                            p_cell_monuseg = p_c

                    if k_m > 0 and p_cell_monuseg is not None:
                        p_argmax = p_cell_monuseg.argmax(dim=1) if p_cell_monuseg.shape[1] > 1 else (torch.sigmoid(p_cell_monuseg) > 0.5).long().squeeze(1)
                        p_bin = ((p_argmax == 1) | (p_argmax == 2)).float().unsqueeze(1) if p_cell_monuseg.shape[1] > 1 else p_argmax.float().unsqueeze(1)
                        d, i = compute_dice_iou_binary(p_bin, binary_masks[is_monuseg])
                        monuseg_dice_sum += d * k_m
                        monuseg_iou_sum += i * k_m
                        n_monuseg += k_m

                    k_s = int(is_monusac.sum().item())
                    p_cell_monusac = preds.get("monusac_seg")
                    if p_cell_monusac is not None and p_cell_monusac.shape[0] == images.shape[0]:
                        p_cell_monusac = p_cell_monusac[is_monusac]
                    elif p_cell_monusac is None and "cell_seg" in preds:
                        p_c = preds["cell_seg"]
                        if p_c.shape[0] == images.shape[0]:
                            p_cell_monusac = p_c[is_monusac]
                        elif is_cell.any() and p_c.shape[0] == is_cell.sum().item():
                            p_cell_monusac = p_c[task_ids[is_cell] == 2]
                        else:
                            p_cell_monusac = p_c

                    if k_s > 0:
                        if p_cell_monusac is not None:
                            p_argmax = p_cell_monusac.argmax(dim=1) if p_cell_monusac.shape[1] > 1 else (torch.sigmoid(p_cell_monusac) > 0.5).long().squeeze(1)
                            p_bin = ((p_argmax == 1) | (p_argmax == 2)).float().unsqueeze(1) if p_cell_monusac.shape[1] > 1 else p_argmax.float().unsqueeze(1)
                            d, i = compute_dice_iou_binary(p_bin, binary_masks[is_monusac])
                            monusac_dice_sum += d * k_s
                            monusac_iou_sum += i * k_s
                            n_monusac += k_s

                        p_cls = preds.get("cell_class", preds.get("monusac_class"))
                        if p_cls is not None:
                            if p_cls.shape[0] == images.shape[0]:
                                p_cls = p_cls[is_monusac]
                            cls_metrics = compute_multiclass_metrics(p_cls, class_maps[is_monusac])
                            monusac_cls_dice_sum += cls_metrics["cell_dice"] * k_s
                            monusac_cls_iou_sum += cls_metrics["cell_iou"] * k_s

                    if "gland_neg" in preds:
                        neg_pred_bg = (preds["gland_neg"].argmax(dim=1) == 0).float().mean()
                        k_neg = preds["gland_neg"].shape[0]
                        glas_neg_bg_sum += float(neg_pred_bg.item()) * k_neg
                        n_glas_neg += k_neg

                del loss, loss_scaled, preds, batch_gpu

            if not batch_valid:
                continue

            if (batch_idx + 1) % self.grad_accum_steps == 0 or (batch_idx + 1) == num_batches:
                bad_param = None
                for p_name, param in self.model.named_parameters():
                    if param.grad is not None and not torch.isfinite(param.grad).all():
                        bad_param = p_name
                        break

                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                if bad_param is not None or not torch.isfinite(grad_norm):
                    self._log_nan_diagnostics("grad", batch_idx, sub_batches[-1], last_images, last_preds, last_logs, bad_param=bad_param)
                    self.optimizer.zero_grad(set_to_none=True)
                    continue

                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)

            total_loss += batch_total_loss
            loss_components_accum["total_loss"] = loss_components_accum.get("total_loss", 0.0) + batch_total_loss

            if self.device.type == "cuda" and (batch_idx + 1) % 50 == 0:
                torch.cuda.empty_cache()

        total_cell_n = n_monuseg + n_monusac
        # Derive task Dice scores directly from 1.0 - loss_dice when available (fallback to accumulator)
        if "glas_dice" in loss_components_accum:
            glas_bin_dice = max(0.0, 1.0 - (loss_components_accum["glas_dice"] / max(1, num_batches)))
            glas_bin_iou = glas_bin_dice / (2.0 - glas_bin_dice + 1e-6)
        else:
            glas_bin_dice = glas_dice_sum / max(1, n_glas)
            glas_bin_iou = glas_iou_sum / max(1, n_glas)

        if "monuseg_dice" in loss_components_accum:
            monuseg_bin_dice = max(0.0, 1.0 - (loss_components_accum["monuseg_dice"] / max(1, num_batches)))
            monuseg_bin_iou = monuseg_bin_dice / (2.0 - monuseg_bin_dice + 1e-6)
        else:
            monuseg_bin_dice = monuseg_dice_sum / max(1, n_monuseg)
            monuseg_bin_iou = monuseg_iou_sum / max(1, n_monuseg)

        if "monusac_dice" in loss_components_accum:
            monusac_bin_dice = max(0.0, 1.0 - (loss_components_accum["monusac_dice"] / max(1, num_batches)))
            monusac_bin_iou = monusac_bin_dice / (2.0 - monusac_bin_dice + 1e-6)
        else:
            monusac_bin_dice = monusac_dice_sum / max(1, n_monusac)
            monusac_bin_iou = monusac_iou_sum / max(1, n_monusac)

        has_monuseg = getattr(dataset, "has_monuseg", True)
        if has_monuseg:
            overall_cell_dice = (monuseg_bin_dice + monusac_bin_dice) / 2.0
            overall_cell_iou = (monuseg_bin_iou + monusac_bin_iou) / 2.0
        else:
            overall_cell_dice = monusac_bin_dice
            overall_cell_iou = monusac_bin_iou

        metrics = {
            "loss": total_loss / max(1, num_batches),
            "glas_bin_dice": glas_bin_dice,
            "glas_bin_iou": glas_bin_iou,
            "monuseg_bin_dice": monuseg_bin_dice,
            "monuseg_bin_iou": monuseg_bin_iou,
            "monusac_bin_dice": monusac_bin_dice,
            "monusac_bin_iou": monusac_bin_iou,
            "cell_bin_dice": overall_cell_dice,
            "cell_bin_iou": overall_cell_iou,
            "monusac_cell_dice": monusac_cls_dice_sum / max(1, n_monusac),
            "monusac_cell_iou": monusac_cls_iou_sum / max(1, n_monusac),
            "glas_neg_bg_ratio": glas_neg_bg_sum / max(1, n_glas_neg),
        }

        # Average loss components
        for k, v in loss_components_accum.items():
            metrics[k] = v / max(1, num_batches)

        return metrics

    def _print_dataloader_stats(self) -> None:
        """Reports detailed patch pool, batch composition, and per-epoch throughput."""
        dataset = getattr(self.train_loader, "dataset", None)
        num_batches = len(self.train_loader)
        batch_size = int(self.config.get("training", {}).get("batch_size", 8))
        total_patches_epoch = num_batches * batch_size
        has_monuseg = getattr(dataset, "has_monuseg", True)

        print("\n" + "=" * 80)
        print("           [MultiTaskTrainer] DataLoader & Dataset Statistics")
        print("=" * 80)
        if dataset is not None:
            n_glas = len(getattr(dataset, "glas_dataset", []))
            monuseg_ds = getattr(dataset, "monuseg_dataset", None)
            n_monuseg = len(monuseg_ds) if monuseg_ds is not None else 0
            sac_ds = getattr(dataset, "monusac_dataset", [])
            n_monusac = len(sac_ds)
            if hasattr(sac_ds, "patches_per_class"):
                ppc = sac_ds.patches_per_class
                sac_desc = f"{n_monusac:>6d} pseudo-patches ({ppc}/class: {ppc} Epi, {ppc} Lym, {ppc} Neu, {ppc} Mac - 1:1:1:1)"
            else:
                sac_desc = f"{n_monusac:>6d} patches"
            print("Dataset Patch Pool:")
            print(f"  - GLaS (Glands):         {n_glas:>6d} patches")
            if has_monuseg:
                print(f"  - MoNuSeg (Nuclei):      {n_monuseg:>6d} patches")
            print(f"  - MoNuSAC (Phenotypes):  {sac_desc}")
            total_pool = n_glas + n_monuseg + n_monusac if has_monuseg else n_glas + n_monusac
            print(f"  - Combined Unique Pool:  {total_pool:>6d} patches")
            print("-" * 80)

        batch_sampler = getattr(self.train_loader, "batch_sampler", None)
        ratio_list = getattr(batch_sampler, "task_ratio", [1, 2, 2] if has_monuseg else [1, 1])
        ratio_str = ":".join(str(r) for r in ratio_list)
        if has_monuseg:
            k_glas = getattr(batch_sampler, "k_glas", batch_size // 5)
            k_monuseg = getattr(batch_sampler, "k_monuseg", (batch_size * 2) // 5)
            k_monusac = getattr(batch_sampler, "k_monusac", (batch_size * 2) // 5)
            print(f"Per-Batch Composition ({ratio_str} Ratio, Randomly Shuffled):")
            print(f"  - Batch Size:            {batch_size:>6d} patches/batch")
            print(f"    * GLaS (task 0):       {k_glas:>6d} patches ({k_glas/batch_size*100:.0f}%)")
            print(f"    * MoNuSeg (task 1):    {k_monuseg:>6d} patches ({k_monuseg/batch_size*100:.0f}%)")
            print(f"    * MoNuSAC (task 2):    {k_monusac:>6d} patches ({k_monusac/batch_size*100:.0f}%)")
        else:
            k_glas = getattr(batch_sampler, "k_glas", batch_size // 2)
            k_monuseg = 0
            k_monusac = getattr(batch_sampler, "k_monusac", batch_size // 2)
            print(f"Per-Batch Composition ({ratio_str} Ratio, Randomly Shuffled):")
            print(f"  - Batch Size:            {batch_size:>6d} patches/batch")
            print(f"    * GLaS (task 0):       {k_glas:>6d} patches ({k_glas/batch_size*100:.0f}%)")
            print(f"    * MoNuSAC (task 2):    {k_monusac:>6d} patches ({k_monusac/batch_size*100:.0f}%)")
        print("-" * 80)
        print("Per-Epoch Sampling Statistics:")
        print(f"  - Total Batches / Epoch: {num_batches:>6d} batches")
        print(f"  - Total Patches / Epoch: {total_patches_epoch:>6d} patches")
        print(f"    * GLaS Sampled:        {num_batches * k_glas:>6d} patches/epoch")
        if has_monuseg:
            print(f"    * MoNuSeg Sampled:     {num_batches * k_monuseg:>6d} patches/epoch")
        print(f"    * MoNuSAC Sampled:     {num_batches * k_monusac:>6d} patches/epoch")
        print("=" * 80 + "\n")

    def fit(self) -> None:
        """Runs the multi-task training loop across all epochs."""
        if self.start_epoch > self.epochs:
            print(f"[MultiTaskTrainer] Training already completed ({self.start_epoch - 1}/{self.epochs} epochs).")
            return

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        if self.is_main_process:
            self._print_dataloader_stats()
            print(f"[MultiTaskTrainer] Starting multi-task training: epochs {self.start_epoch} to {self.epochs} (world_size={self.world_size})")
            print("-" * 80)

        for epoch in range(self.start_epoch, self.epochs + 1):
            t0 = time.time()
            metrics = self.train_one_epoch(epoch=epoch)
            val_metrics = self.validate_one_epoch(epoch) if self.val_loader is not None else {}

            if self.scheduler is not None:
                self.scheduler.step()

            run_time = time.time() - t0
            # Composite score across tasks: prefer validation score if available, else training score
            dataset = getattr(self.train_loader, "dataset", None)
            has_monuseg = getattr(dataset, "has_monuseg", True)
            if self.val_loader is not None and val_metrics:
                score = val_metrics.get("val_score", 0.0)
            else:
                score = (
                    metrics["glas_bin_dice"]
                    + (metrics["monuseg_bin_dice"] if has_monuseg else 0.0)
                    + metrics["monusac_bin_dice"]
                    + metrics["monusac_cell_dice"]
                )
            is_best = score > self.best_score
            if is_best:
                self.best_score = score
                self.best_epoch = epoch

            combined_metrics = dict(metrics)
            if val_metrics:
                for vk, vv in val_metrics.items():
                    combined_metrics[f"val_{vk}" if not vk.startswith("val_") else vk] = vv

            self._save_checkpoint(epoch, is_best, combined_metrics)
            self._log_history(epoch, combined_metrics, run_time)

            non_loss_keys = {
                "loss", "glas_bin_dice", "glas_bin_iou", "monuseg_bin_dice",
                "monuseg_bin_iou", "monusac_bin_dice", "monusac_bin_iou",
                "cell_bin_dice", "cell_bin_iou", "monusac_cell_dice",
                "monusac_cell_iou", "glas_neg_bg_ratio"
            }
            loss_comps = {k: metrics[k] for k in metrics if k not in non_loss_keys}
            comp_str = format_loss_components(loss_comps)
            lr = self.optimizer.param_groups[0]["lr"]
            best_marker = " *" if is_best else ""

            val_str = ""
            if self.val_loader is not None and val_metrics:
                val_str = f" | Val Loss: {val_metrics.get('val_loss', 0.0):.4f} | Val Score: {val_metrics.get('val_score', 0.0):.4f}"

            if self.is_main_process:
                print(
                    f"[Epoch {epoch:03d}/{self.epochs:03d}] "
                    f"Loss: {metrics['loss']:.4f}{val_str} | "
                    f"Score: {score:.4f}{best_marker} | "
                    f"LR: {lr:.2e} | "
                    f"Time: {run_time:.1f}s"
                )
                perf_parts = [
                    f"GLaS: {metrics['glas_bin_dice']:.4f}",
                ]
                if has_monuseg:
                    perf_parts.append(f"MoNuSeg: {metrics['monuseg_bin_dice']:.4f}")
                perf_parts.extend([
                    f"MoNuSAC Seg: {metrics['monusac_bin_dice']:.4f}",
                    f"MoNuSAC Pheno: {metrics['monusac_cell_dice']:.4f}",
                    f"Shared Cell: {metrics['cell_bin_dice']:.4f}",
                ])
                print("  [Performance] " + " | ".join(perf_parts))
                if self.val_loader is not None and val_metrics:
                    val_parts = [f"GLaS: {val_metrics.get('val_glas_dice', 0.0):.4f}"]
                    if has_monuseg:
                        val_parts.append(f"MoNuSeg: {val_metrics.get('val_monuseg_dice', 0.0):.4f}")
                    val_parts.extend([
                        f"MoNuSAC Seg: {val_metrics.get('val_monusac_dice', 0.0):.4f}",
                        f"MoNuSAC Pheno: {val_metrics.get('val_monusac_cell_dice', 0.0):.4f}",
                    ])
                    print("  [Validation] " + " | ".join(val_parts))
                if comp_str:
                    print(f"  [Loss Components] {comp_str}")
                if self.val_loader is not None and val_metrics:
                    val_loss_comps = {
                        vk[len("val_loss_"):]: vv
                        for vk, vv in val_metrics.items()
                        if vk.startswith("val_loss_")
                    }
                    val_comp_str = format_loss_components(val_loss_comps)
                    if val_comp_str:
                        print(f"  [Val Loss Components] {val_comp_str}")

        metric_name = "Best Val Score" if self.val_loader is not None else "Best composite score"
        if self.is_main_process:
            print("-" * 80)
            print(f"[MultiTaskTrainer] Multi-task training completed. {metric_name}: {self.best_score:.4f} at epoch {self.best_epoch}")

    def validate_one_epoch(self, epoch: int) -> Dict[str, float]:
        if self.val_loader is None:
            return {}

        self.model.eval()
        if hasattr(self.criterion, "eval"):
            self.criterion.eval()
        total_loss = 0.0
        val_loss_comp_sum: Dict[str, float] = {}
        val_loss_comp_cnt: Dict[str, int] = {}
        glas_dice_sum, n_glas = 0.0, 0
        monuseg_dice_sum, n_monuseg = 0.0, 0
        monusac_dice_sum, n_monusac = 0.0, 0
        monusac_cls_dice_sum = 0.0
        num_batches = len(self.val_loader)

        with torch.no_grad():
            for batch in self.val_loader:
                if batch.get("mixed_resolution", False):
                    sub_batches = [batch[k] for k in ("gland", "cell") if k in batch and batch[k]]
                else:
                    sub_batches = [batch]

                for sub in sub_batches:
                    batch_gpu = self._prepare_subbatch(sub)
                    images = batch_gpu["image"]
                    task_ids = batch_gpu["task_ids"]
                    binary_masks = batch_gpu["binary_mask"]
                    class_maps = batch_gpu["class_map"]

                    preds = self._forward_subbatch(batch_gpu)
                    loss, val_logs = self.criterion(preds, batch_gpu)
                    total_loss += float(loss.detach())
                    if isinstance(val_logs, dict):
                        for lk, lv in val_logs.items():
                            if lk == "total_loss":
                                continue
                            val_f = float(lv.detach().item() if isinstance(lv, torch.Tensor) else lv)
                            if val_f == val_f:
                                val_loss_comp_sum[lk] = val_loss_comp_sum.get(lk, 0.0) + val_f
                                val_loss_comp_cnt[lk] = val_loss_comp_cnt.get(lk, 0) + 1

                    is_gland = (task_ids == 0)
                    is_monuseg = (task_ids == 1)
                    is_monusac = (task_ids == 2)
                    is_cell = is_monuseg | is_monusac

                    k_g = int(is_gland.sum().item())
                    p_gland = preds.get("gland_seg", preds.get("glas_seg"))
                    if k_g > 0 and p_gland is not None:
                        if p_gland.shape[0] == images.shape[0]:
                            p_gland = p_gland[is_gland]
                        p_argmax = p_gland.argmax(dim=1) if p_gland.shape[1] > 1 else (torch.sigmoid(p_gland) > 0.5).long().squeeze(1)
                        p_bin = ((p_argmax == 1) | (p_argmax == 2)).float().unsqueeze(1) if p_gland.shape[1] > 1 else p_argmax.float().unsqueeze(1)
                        d, _ = compute_dice_iou_binary(p_bin, binary_masks[is_gland])
                        glas_dice_sum += d * k_g
                        n_glas += k_g

                    k_m = int(is_monuseg.sum().item())
                    p_cell_monuseg = preds.get("monuseg_seg")
                    if p_cell_monuseg is not None and p_cell_monuseg.shape[0] == images.shape[0]:
                        p_cell_monuseg = p_cell_monuseg[is_monuseg]
                    elif p_cell_monuseg is None and "cell_seg" in preds:
                        p_c = preds["cell_seg"]
                        if p_c.shape[0] == images.shape[0]:
                            p_cell_monuseg = p_c[is_monuseg]
                        elif is_cell.any() and p_c.shape[0] == is_cell.sum().item():
                            p_cell_monuseg = p_c[task_ids[is_cell] == 1]
                        else:
                            p_cell_monuseg = p_c
                    if k_m > 0 and p_cell_monuseg is not None:
                        p_argmax = p_cell_monuseg.argmax(dim=1) if p_cell_monuseg.shape[1] > 1 else (torch.sigmoid(p_cell_monuseg) > 0.5).long().squeeze(1)
                        p_bin = ((p_argmax == 1) | (p_argmax == 2)).float().unsqueeze(1) if p_cell_monuseg.shape[1] > 1 else p_argmax.float().unsqueeze(1)
                        d, _ = compute_dice_iou_binary(p_bin, binary_masks[is_monuseg])
                        monuseg_dice_sum += d * k_m
                        n_monuseg += k_m

                    k_s = int(is_monusac.sum().item())
                    p_cell_monusac = preds.get("monusac_seg")
                    if p_cell_monusac is not None and p_cell_monusac.shape[0] == images.shape[0]:
                        p_cell_monusac = p_cell_monusac[is_monusac]
                    elif p_cell_monusac is None and "cell_seg" in preds:
                        p_c = preds["cell_seg"]
                        if p_c.shape[0] == images.shape[0]:
                            p_cell_monusac = p_c[is_monusac]
                        elif is_cell.any() and p_c.shape[0] == is_cell.sum().item():
                            p_cell_monusac = p_c[task_ids[is_cell] == 2]
                        else:
                            p_cell_monusac = p_c
                    if k_s > 0:
                        if p_cell_monusac is not None:
                            p_argmax = p_cell_monusac.argmax(dim=1) if p_cell_monusac.shape[1] > 1 else (torch.sigmoid(p_cell_monusac) > 0.5).long().squeeze(1)
                            p_bin = ((p_argmax == 1) | (p_argmax == 2)).float().unsqueeze(1) if p_cell_monusac.shape[1] > 1 else p_argmax.float().unsqueeze(1)
                            d, _ = compute_dice_iou_binary(p_bin, binary_masks[is_monusac])
                            monusac_dice_sum += d * k_s
                            n_monusac += k_s

                        p_cls = preds.get("cell_class", preds.get("monusac_class"))
                        if p_cls is not None:
                            if p_cls.shape[0] == images.shape[0]:
                                p_cls = p_cls[is_monusac]
                            cls_m = compute_multiclass_metrics(p_cls, class_maps[is_monusac])
                            monusac_cls_dice_sum += cls_m["cell_dice"] * k_s

        if self.is_distributed:
            import torch.distributed as dist

            val_stats = torch.tensor(
                [
                    total_loss,
                    float(num_batches),
                    glas_dice_sum,
                    float(n_glas),
                    monuseg_dice_sum,
                    float(n_monuseg),
                    monusac_dice_sum,
                    float(n_monusac),
                    monusac_cls_dice_sum,
                ],
                dtype=torch.float64,
                device=self.device,
            )
            dist.all_reduce(val_stats, op=dist.ReduceOp.SUM)
            (
                total_loss,
                num_batches_f,
                glas_dice_sum,
                n_glas_f,
                monuseg_dice_sum,
                n_monuseg_f,
                monusac_dice_sum,
                n_monusac_f,
                monusac_cls_dice_sum,
            ) = val_stats.tolist()
            num_batches = int(round(num_batches_f))
            n_glas = int(round(n_glas_f))
            n_monuseg = int(round(n_monuseg_f))
            n_monusac = int(round(n_monusac_f))

            gathered_comps = [None for _ in range(self.world_size)]
            dist.all_gather_object(gathered_comps, (val_loss_comp_sum, val_loss_comp_cnt))
            val_loss_comp_sum = {}
            val_loss_comp_cnt = {}
            for r_sum, r_cnt in gathered_comps:
                for lk, lv in r_sum.items():
                    val_loss_comp_sum[lk] = val_loss_comp_sum.get(lk, 0.0) + lv
                for lk, lc in r_cnt.items():
                    val_loss_comp_cnt[lk] = val_loss_comp_cnt.get(lk, 0) + lc

        val_glas_dice = glas_dice_sum / max(1, n_glas)
        val_monusac_dice = monusac_dice_sum / max(1, n_monusac)
        val_monusac_cell_dice = monusac_cls_dice_sum / max(1, n_monusac)
        val_dataset = getattr(self.val_loader, "dataset", None)
        has_monuseg = getattr(val_dataset, "has_monuseg", True)

        if has_monuseg:
            val_monuseg_dice = monuseg_dice_sum / max(1, n_monuseg)
            val_score = (val_glas_dice + val_monuseg_dice + val_monusac_dice + val_monusac_cell_dice) / 4.0
            val_dict = {
                "val_loss": total_loss / max(1, num_batches),
                "val_glas_dice": val_glas_dice,
                "val_monuseg_dice": val_monuseg_dice,
                "val_monusac_dice": val_monusac_dice,
                "val_monusac_cell_dice": val_monusac_cell_dice,
                "val_score": val_score,
            }
        else:
            val_score = (val_glas_dice + val_monusac_dice + val_monusac_cell_dice) / 3.0
            val_dict = {
                "val_loss": total_loss / max(1, num_batches),
                "val_glas_dice": val_glas_dice,
                "val_monusac_dice": val_monusac_dice,
                "val_monusac_cell_dice": val_monusac_cell_dice,
                "val_score": val_score,
            }

        for lk, lsum in sorted(val_loss_comp_sum.items()):
            val_dict[f"val_loss_{lk}"] = lsum / max(1, val_loss_comp_cnt.get(lk, 1))

        return val_dict

