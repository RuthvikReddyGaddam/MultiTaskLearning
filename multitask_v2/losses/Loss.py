# losses/Loss.py
"""
Task-Specific and Multi-Task Loss Combiner.
Imports individual loss components and combines active losses based on user configuration.
Supports combinations of:
  - BCE Loss
  - Dice Loss
  - Topology Loss (with SDF)
  - 4-Class J-Reg Loss
  - 3-Class J-Reg Loss
  - Cell Classification: Cross-Entropy + Multiclass Dice
  - Flow Loss (MSE + Cosine)
"""

from typing import Dict, Any, Tuple, Optional, Union, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from losses.BCELoss import BCELoss
from losses.DiceLoss import DiceLoss
from losses.TopologyLoss import TopologyLoss
from losses.JRegLoss import JRegLoss, WCE_J_SIMPL_Loss
from losses.FlowLoss import FlowLoss
import training.trainer_utils


class TaskSpecificLoss(nn.Module):
    """
    Combines task-specific loss components:
      - Binary: BCE + Dice (+ optional Topology)
      - 4-Class J-Reg: CE + Dice + 4-Class J-Reg (+ optional Topology)
      - 3-Class J-Reg: CE + Dice + 3-Class J-Reg (+ optional Topology)
      - Cell Classification: Cross-Entropy + Multiclass Dice
      - Flow: Flow regression (MSE + Cosine) + Binary Segmentation (BCE + Dice) (+ optional Topology)
    """
    def __init__(
        self,
        bce_weight: float = 0.0,
        dice_weight: float = 0.0,
        topo_weight: float = 0.0,
        j_reg_weight: float = 0.0,
        num_j_classes: int = 4,
        flow_weight: float = 0.0,
        ce_weight: float = 0.0,
        class_ce_weight: float = 0.0,
        class_dice_weight: float = 0.0,
        class_j_weight: float = 0.0,
        pos_weight: Optional[float] = None,
        topology_weight: Optional[float] = None,
        lambda_const: Optional[float] = 0.5,
        lambda_dict: Optional[Dict] = None,
        lambda_vect: Optional[List] = None,
        pair_weights: Optional[Any] = None,
        power: int = 1,
        approach: Optional[str] = None,
        **kwargs,
    ):
        super().__init__()
        self.approach = approach
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.topo_weight = float(topology_weight if topology_weight is not None else topo_weight)
        self.j_reg_weight = float(j_reg_weight)
        self.num_j_classes = int(num_j_classes)
        self.flow_weight = float(flow_weight)
        self.ce_weight = float(ce_weight)
        self.class_ce_weight = float(class_ce_weight)
        self.class_dice_weight = float(class_dice_weight)
        self.class_j_weight = float(class_j_weight)

        # 1. Binary Cross Entropy
        self.bce = BCELoss(pos_weight=pos_weight) if self.bce_weight > 0 else None

        # 2. Segmentation Dice Loss
        self.dice = DiceLoss() if self.dice_weight > 0 else None

        # 3. Topology Loss (with signed distance functions)
        self.topo = (
            TopologyLoss(
                alpha=float(kwargs.get("topo_alpha", 0.5)),
                beta=float(kwargs.get("topo_beta", 0.5)),
                a=float(kwargs.get("topo_a", 3.0)),
                k=float(kwargs.get("topo_k", 1.0)),
                s=float(kwargs.get("topo_s", 2.0)),
            )
            if self.topo_weight > 0
            else None
        )

        # 4. J-Regularization Loss (supports 3-class or 4-class via jcell WCE_JReg engine)
        self.j_reg = (
            JRegLoss(
                num_classes=self.num_j_classes,
                lambda_const=lambda_const,
                lambda_dict=lambda_dict,
                lambda_vect=lambda_vect,
                pair_weights=pair_weights,
                power=power,
            )
            if self.j_reg_weight > 0
            else None
        )

        # 5. Multiclass Segmentation Cross Entropy (used when J-reg is inactive)
        self.ce = nn.CrossEntropyLoss(ignore_index=-1) if self.ce_weight > 0 else None

        # 6. Cell Classification Multiclass Dice (batch-aggregated foreground-only by default) and J-Regularization
        self.class_label_smoothing = float(kwargs.get("class_label_smoothing", 0.05))
        raw_cw = kwargs.get("class_weights", None)
        if raw_cw is not None:
            self.register_buffer("class_weights", torch.tensor(raw_cw, dtype=torch.float32))
        else:
            self.class_weights = None

        self.class_dice = (
            DiceLoss(
                include_background=bool(kwargs.get("class_dice_include_background", False)),
                batch_dice=bool(kwargs.get("class_dice_batch_dice", True)),
                ignore_empty_classes=bool(kwargs.get("class_dice_ignore_empty", True)),
            )
            if self.class_dice_weight > 0
            else None
        )
        self.class_j_reg = (
            JRegLoss(
                num_classes=5,
                lambda_const=lambda_const,
                lambda_dict=lambda_dict,
                lambda_vect=lambda_vect,
                pair_weights=pair_weights,
                power=power,
            )
            if self.class_j_weight > 0
            else None
        )

        # 7. Flow Loss (Medial Axis Skeleton Flow with L1, Cosine, Vector Norm, and BG Suppression)
        self.flow = (
            FlowLoss(
                l1_weight=float(kwargs.get("flow_l1_weight", kwargs.get("l1_weight", 1.0))),
                norm_weight=float(kwargs.get("flow_norm_weight", kwargs.get("norm_weight", 1.0))),
                cosine_weight=float(kwargs.get("flow_cosine_weight", kwargs.get("cosine_weight", 0.5))),
                bg_weight=float(kwargs.get("flow_bg_weight", kwargs.get("bg_weight", 0.5))),
            )
            if self.flow_weight > 0
            else None
        )

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        sdf: Optional[torch.Tensor] = None,
        pred_flow: Optional[torch.Tensor] = None,
        gt_flow: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        pred_class: Optional[torch.Tensor] = None,
        gt_class: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        total_loss = torch.tensor(0.0, device=logits.device, dtype=logits.dtype)
        logs = {}

        # 1. BCE Loss
        if self.bce is not None:
            l_bce = self.bce(logits, target, mask=mask)
            total_loss = total_loss + self.bce_weight * l_bce
            logs["bce"] = l_bce.detach()

        # 2. Segmentation Dice Loss
        if self.dice is not None:
            l_dice = self.dice(logits, target, mask=mask)
            total_loss = total_loss + self.dice_weight * l_dice
            logs["dice"] = l_dice.detach()

        # 3. Topology Loss
        if self.topo is not None and sdf is not None:
            l_topo = self.topo(logits, target, sdf, mask=mask)
            total_loss = total_loss + self.topo_weight * l_topo
            logs["topology"] = l_topo.detach()
            logs["topo"] = l_topo.detach()

        # 4 & 5. J-Regularization Loss and Segmentation Cross-Entropy
        if self.j_reg is not None:
            _, l_ce, l_jreg = self.j_reg(logits, target, mask=mask, return_components=True)
            if self.ce_weight > 0.0:
                total_loss = total_loss + self.ce_weight * l_ce
                logs["ce"] = l_ce.detach()
            total_loss = total_loss + self.j_reg_weight * l_jreg
            logs["j_reg"] = l_jreg.detach()
        elif self.ce is not None:
            if logits.shape[1] == 1:
                target_bin = (target > 0).to(dtype=logits.dtype)
                l_ce = F.binary_cross_entropy_with_logits(logits, target_bin, reduction="none")
                if mask is not None:
                    m = mask if mask.ndim == logits.ndim else mask.unsqueeze(1)
                    l_ce = (l_ce * m).sum() / m.expand_as(l_ce).sum().clamp_min(1.0)
                else:
                    l_ce = l_ce.mean()
            else:
                l_ce = F.cross_entropy(logits, target, reduction="none", ignore_index=-1)
                if mask is not None:
                    m = mask.squeeze(1) if mask.ndim == 4 else mask
                    l_ce = (l_ce * m).sum() / m.sum().clamp_min(1.0)
                else:
                    l_ce = l_ce.mean()
            total_loss = total_loss + self.ce_weight * l_ce
            logs["ce"] = l_ce.detach()

        # 6. Cell Classification: Gather logits/targets across DDP ranks (if >1 GPU) then compute CE + J-Reg / Dice
        if pred_class is not None and gt_class is not None:
            cls_pred = pred_class
            cls_gt = gt_class
            cls_mask_in = mask

            import torch.distributed as dist
            if self.training and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                import torch.distributed.nn.functional as dist_fn
                cls_pred = torch.cat(dist_fn.all_gather(pred_class), dim=0)

                gt_list = [torch.zeros_like(gt_class) for _ in range(dist.get_world_size())]
                dist.all_gather(gt_list, gt_class.contiguous())
                cls_gt = torch.cat(gt_list, dim=0)

                if mask is not None:
                    m_list = [torch.zeros_like(mask) for _ in range(dist.get_world_size())]
                    dist.all_gather(m_list, mask.contiguous())
                    cls_mask_in = torch.cat(m_list, dim=0)

            # Classification Cross Entropy / J-Regularization
            if self.class_j_reg is not None and self.class_j_weight > 0.0:
                _, l_cls_ce, l_cls_j = self.class_j_reg(cls_pred, cls_gt, mask=cls_mask_in, return_components=True)
                if self.class_ce_weight > 0.0:
                    total_loss = total_loss + self.class_ce_weight * l_cls_ce
                    logs["class_ce"] = l_cls_ce.detach()
                total_loss = total_loss + self.class_j_weight * l_cls_j
                logs["class_j_reg"] = l_cls_j.detach()
                logs["class_j"] = l_cls_j.detach()
            elif self.class_ce_weight > 0.0:
                num_cls = cls_pred.shape[1]
                if cls_mask_in is not None:
                    m_cls = cls_mask_in.squeeze(1) if cls_mask_in.ndim == 4 else cls_mask_in
                    valid = (cls_gt >= 0) & (cls_gt < num_cls) & (m_cls > 0)
                else:
                    valid = (cls_gt >= 0) & (cls_gt < num_cls)

                if valid.any():
                    weight_t = self.class_weights.to(device=cls_pred.device, dtype=cls_pred.dtype) if self.class_weights is not None else None
                    l_cls = F.cross_entropy(
                        cls_pred,
                        cls_gt.clamp(0, num_cls - 1),
                        weight=weight_t,
                        label_smoothing=self.class_label_smoothing,
                        reduction="none",
                    )
                    l_cls = (l_cls * valid).sum() / valid.sum().clamp_min(1.0)
                else:
                    l_cls = cls_pred.sum() * 0.0
                total_loss = total_loss + self.class_ce_weight * l_cls
                logs["class_ce"] = l_cls.detach()

            # Classification Multiclass Dice
            if self.class_dice is not None and self.class_dice_weight > 0.0:
                num_cls = cls_pred.shape[1]
                valid_cls = (cls_gt >= 0) & (cls_gt < num_cls)
                cls_mask = valid_cls.unsqueeze(1).to(dtype=cls_pred.dtype)
                if cls_mask_in is not None:
                    m_d = cls_mask_in if cls_mask_in.ndim == 4 else cls_mask_in.unsqueeze(1)
                    cls_mask = cls_mask * m_d.to(dtype=cls_pred.dtype)
                l_cls_dice = self.class_dice(cls_pred, cls_gt.clamp(0, num_cls - 1), mask=cls_mask)
                total_loss = total_loss + self.class_dice_weight * l_cls_dice
                logs["class_dice"] = l_cls_dice.detach()

        # 7. Flow Loss
        if self.flow is not None and pred_flow is not None and gt_flow is not None:
            fg_mask = (target > 0.5).to(dtype=pred_flow.dtype) if target is not None else None
            l_flow = self.flow(pred_flow, gt_flow, mask=mask, fg_mask=fg_mask)
            total_loss = total_loss + self.flow_weight * l_flow
            logs["flow"] = l_flow.detach()

        logs["total"] = total_loss.detach()
        return total_loss, logs


class MultiTaskLoss(nn.Module):
    """
    Multi-Task Loss combining task-specific losses for GLaS, MoNuSeg, and MoNuSAC.
    """
    def __init__(
        self,
        glas_loss: TaskSpecificLoss,
        monuseg_loss: TaskSpecificLoss,
        monusac_loss: TaskSpecificLoss,
        task_weights: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.glas_loss = glas_loss
        self.monuseg_loss = monuseg_loss
        self.monusac_loss = monusac_loss
        weights = task_weights or {"glas": 1.0, "monuseg": 1.0, "monusac": 1.0}
        self.w_glas = float(weights.get("glas", 1.0))
        self.w_monuseg = float(weights.get("monuseg", 1.0))
        self.w_monusac = float(weights.get("monusac", 1.0))

    @staticmethod
    def _slice_task_tensor(
        tensor: Optional[torch.Tensor],
        task_mask: torch.Tensor,
        batch_size: int,
        is_cell: Optional[torch.Tensor] = None,
        cell_submask: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if tensor is None:
            return None
        if tensor.shape[0] == batch_size:
            return tensor[task_mask]
        if (
            is_cell is not None
            and cell_submask is not None
            and tensor.shape[0] == int(is_cell.sum().item())
            and int(task_mask.sum().item()) != int(is_cell.sum().item())
        ):
            return tensor[cell_submask]
        return tensor

    def forward(
        self,
        preds: Dict[str, torch.Tensor],
        batch: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        task_ids = batch.get("task_ids")
        B = task_ids.shape[0]
        is_glas = (task_ids == 0)
        is_monuseg = (task_ids == 1)
        is_monusac = (task_ids == 2)
        is_cell = is_monuseg | is_monusac
        loss_mask = batch.get("loss_mask", batch.get("mask"))

        total_loss = torch.tensor(0.0, device=task_ids.device, dtype=torch.float32)
        logs = {}

        # 1. GLaS (Gland Segmentation)
        if is_glas.any():
            logits = preds.get("glas_seg", preds.get("gland_seg", preds.get("glas_binary", preds.get("glas_4class"))))
            logits = self._slice_task_tensor(logits, is_glas, B)
            if logits is not None:
                if logits.shape[1] == 1:
                    target = batch["binary_mask"][is_glas]
                elif logits.shape[1] == 3:
                    target = batch["target_3class"][is_glas]
                else:
                    target = batch["target_4class"][is_glas]
                sdf = batch["sdf"][is_glas] if "sdf" in batch and batch["sdf"] is not None else None
                pred_flow = self._slice_task_tensor(preds.get("glas_flow", preds.get("gland_flow")), is_glas, B)
                flow_gt_src = batch.get("hv_map", batch.get("flow"))
                gt_flow = flow_gt_src[is_glas] if flow_gt_src is not None else None
                mask_glas = loss_mask[is_glas] if loss_mask is not None else None

                l_glas, l_glas_logs = self.glas_loss(
                    logits, target, sdf=sdf, pred_flow=pred_flow, gt_flow=gt_flow, mask=mask_glas
                )
                total_loss = total_loss + self.w_glas * l_glas
                for k, v in l_glas_logs.items():
                    logs[f"glas_{k}"] = v

        # 2. MoNuSeg (Cell Nuclei Segmentation)
        if is_monuseg.any():
            cell_sub_monuseg = (task_ids[is_cell] == 1) if is_cell.any() else None
            logits_raw = preds.get("monuseg_seg")
            if logits_raw is None:
                logits_raw = preds.get("cell_seg", preds.get("monuseg_binary"))
                logits = self._slice_task_tensor(logits_raw, is_monuseg, B, is_cell=is_cell, cell_submask=cell_sub_monuseg)
            else:
                logits = self._slice_task_tensor(logits_raw, is_monuseg, B)

            if logits is not None:
                if logits.shape[1] == 1:
                    target = batch["binary_mask"][is_monuseg]
                elif logits.shape[1] == 3:
                    target = batch["target_3class"][is_monuseg]
                else:
                    target = batch["target_4class"][is_monuseg]
                sdf_monuseg = batch["sdf"][is_monuseg] if "sdf" in batch and batch["sdf"] is not None else None
                flow_raw = preds.get("monuseg_flow")
                if flow_raw is None:
                    flow_raw = preds.get("cell_flow")
                    pred_flow = self._slice_task_tensor(flow_raw, is_monuseg, B, is_cell=is_cell, cell_submask=cell_sub_monuseg)
                else:
                    pred_flow = self._slice_task_tensor(flow_raw, is_monuseg, B)
                flow_gt_src = batch.get("hv_map", batch.get("flow"))
                gt_flow = flow_gt_src[is_monuseg] if flow_gt_src is not None else None
                mask_monuseg = loss_mask[is_monuseg] if loss_mask is not None else None

                l_monuseg, l_monuseg_logs = self.monuseg_loss(
                    logits, target, sdf=sdf_monuseg, pred_flow=pred_flow, gt_flow=gt_flow, mask=mask_monuseg
                )
                total_loss = total_loss + self.w_monuseg * l_monuseg
                for k, v in l_monuseg_logs.items():
                    logs[f"monuseg_{k}"] = v

        # 3. MoNuSAC (Cell Nuclei Segmentation + Phenotype Classification)
        if is_monusac.any():
            cell_sub_monusac = (task_ids[is_cell] == 2) if is_cell.any() else None
            logits_raw = preds.get("monusac_seg")
            if logits_raw is None:
                logits_raw = preds.get("cell_seg", preds.get("monusac_binary"))
                logits = self._slice_task_tensor(logits_raw, is_monusac, B, is_cell=is_cell, cell_submask=cell_sub_monusac)
            else:
                logits = self._slice_task_tensor(logits_raw, is_monusac, B)

            if logits is not None:
                if logits.shape[1] == 1:
                    target = batch["binary_mask"][is_monusac]
                elif logits.shape[1] == 3:
                    target = batch["target_3class"][is_monusac]
                else:
                    target = batch["target_4class"][is_monusac]
                sdf_monusac = batch["sdf"][is_monusac] if "sdf" in batch and batch["sdf"] is not None else None
                flow_raw = preds.get("monusac_flow")
                if flow_raw is None:
                    flow_raw = preds.get("cell_flow")
                    pred_flow = self._slice_task_tensor(flow_raw, is_monusac, B, is_cell=is_cell, cell_submask=cell_sub_monusac)
                else:
                    pred_flow = self._slice_task_tensor(flow_raw, is_monusac, B)
                flow_gt_src = batch.get("hv_map", batch.get("flow"))
                gt_flow = flow_gt_src[is_monusac] if flow_gt_src is not None else None
                mask_monusac = loss_mask[is_monusac] if loss_mask is not None else None

                cls_logits = preds.get(
                    "monusac_class",
                    preds.get("cell_class", preds.get("monusac_classes", preds.get("classification"))),
                )
                c_logits = self._slice_task_tensor(cls_logits, is_monusac, B)
                c_gt = batch["class_map"][is_monusac] if "class_map" in batch and batch["class_map"] is not None else None

                l_monusac, l_monusac_logs = self.monusac_loss(
                    logits, target, sdf=sdf_monusac, pred_flow=pred_flow, gt_flow=gt_flow, mask=mask_monusac,
                    pred_class=c_logits, gt_class=c_gt,
                )
                total_loss = total_loss + self.w_monusac * l_monusac
                for k, v in l_monusac_logs.items():
                    logs[f"monusac_{k}"] = v
                    if k == "class_ce":
                        logs["monusac_cls_ce"] = v
                        logs["monusac_phenotype_ce"] = v
                    elif k == "class_dice":
                        logs["monusac_cls_dice"] = v
                        logs["monusac_phenotype_dice"] = v

        logs["total_loss"] = total_loss.detach()
        return total_loss, logs


def build_task_loss(cfg: Dict[str, Any], approach: Optional[str] = None) -> TaskSpecificLoss:
    """
    Unified task-specific loss constructor that figures out the methodology:
      - 'binary': BCE + Dice (+ optional Topology)
      - '4class_j': Cross-Entropy + Dice + 4-Class J-Reg (+ optional Topology)
      - '3class_j': Cross-Entropy + Dice + 3-Class J-Reg (+ optional Topology)
      - 'phenotype' / 'classification': Segmentation (CE/BCE + Dice) + Cell Classification (Cross-Entropy + Multiclass Dice)
      - 'flow': Flow Regression (MSE + Cosine) + Binary Segmentation (BCE + Dice) (+ optional Topology)
    Any explicitly configured weights in cfg will override defaults.
    """
    approach = str(approach or cfg.get("approach", "")).lower().strip()

    # Determine num_j_classes (3 or 4)
    if "3class" in approach or "3_class" in approach or cfg.get("num_j_classes") == 3 or cfg.get("num_classes") == 3:
        num_j_classes = 3
    else:
        num_j_classes = int(cfg.get("num_j_classes", 4))

    # Base weights inferred from approach with explicit cfg overrides
    bce_w = float(cfg.get("bce_weight", 1.0 if approach in ("binary", "single", "flow") else 0.0))
    ce_w = float(cfg.get("ce_weight", 1.0 if ("4class" in approach or "3class" in approach or approach in ("phenotype", "classification")) else 0.0))
    dice_w = float(cfg.get("dice_weight", 1.0))
    topo_w = float(cfg.get("topology_weight", cfg.get("topo_weight", 0.0)))
    j_reg_w = float(cfg.get("j_reg_weight", cfg.get("j_weight", 0.1 if ("4class" in approach or "3class" in approach) else 0.0)))
    flow_w = float(cfg.get("flow_weight", 1.0 if approach in ("flow", "hovernet") else 0.0))
    class_ce_w = float(
        cfg.get(
            "class_ce_weight",
            cfg.get(
                "classification_ce_weight",
                cfg.get(
                    "cls_ce_weight",
                    cfg.get("cls_weight", 1.0 if ("phenotype" in approach or "classification" in approach or "monusac" in approach) else 0.0),
                ),
            ),
        )
    )
    class_dice_w = float(
        cfg.get(
            "class_dice_weight",
            cfg.get(
                "classification_dice_weight",
                cfg.get(
                    "cls_dice_weight",
                    1.0 if ("phenotype" in approach or "classification" in approach or "monusac" in approach) else 0.0,
                ),
            ),
        )
    )
    class_j_w = float(
        cfg.get(
            "class_j_weight",
            cfg.get(
                "class_j_reg_weight",
                cfg.get(
                    "classification_j_weight",
                    cfg.get("cls_j_weight", 0.0),
                ),
            ),
        )
    )

    # jcell WCE_JReg parameters
    lambda_const = cfg.get("lambda_const", cfg.get("lambda", 0.5))
    power = int(cfg.get("power", 1))
    pair_weights = cfg.get("pair_weights", None)
    lambda_dict = cfg.get("lambda_dict", None)
    lambda_vect = cfg.get("lambda_vect", None)

    # Flow loss sub-component weights
    flow_l1_w = float(cfg.get("flow_l1_weight", cfg.get("l1_weight", 1.0)))
    flow_norm_w = float(cfg.get("flow_norm_weight", cfg.get("norm_weight", 1.0)))
    flow_cosine_w = float(cfg.get("flow_cosine_weight", cfg.get("cosine_weight", 0.5)))
    flow_bg_w = float(cfg.get("flow_bg_weight", cfg.get("bg_weight", 0.5)))

    return TaskSpecificLoss(
        bce_weight=bce_w,
        dice_weight=dice_w,
        topo_weight=topo_w,
        j_reg_weight=j_reg_w,
        num_j_classes=num_j_classes,
        flow_weight=flow_w,
        ce_weight=ce_w,
        class_ce_weight=class_ce_w,
        class_dice_weight=class_dice_w,
        class_j_weight=class_j_w,
        pos_weight=cfg.get("pos_weight", None),
        lambda_const=lambda_const,
        lambda_dict=lambda_dict,
        lambda_vect=lambda_vect,
        pair_weights=pair_weights,
        power=power,
        approach=approach,
        flow_l1_weight=flow_l1_w,
        flow_norm_weight=flow_norm_w,
        flow_cosine_weight=flow_cosine_w,
        flow_bg_weight=flow_bg_w,
        topo_alpha=float(cfg.get("topo_alpha", 0.5)),
        topo_beta=float(cfg.get("topo_beta", 0.5)),
        topo_a=float(cfg.get("topo_a", 3.0)),
        topo_k=float(cfg.get("topo_k", 1.0)),
        topo_s=float(cfg.get("topo_s", 2.0)),
        class_weights=cfg.get("class_weights", None),
        class_label_smoothing=float(cfg.get("class_label_smoothing", 0.05)),
        class_dice_include_background=bool(cfg.get("class_dice_include_background", False)),
        class_dice_batch_dice=bool(cfg.get("class_dice_batch_dice", True)),
        class_dice_ignore_empty=bool(cfg.get("class_dice_ignore_empty", True)),
    )


def build_loss(config: Dict[str, Any]) -> nn.Module:
    """
    Single unified entry-point that inspects configuration to identify the task-specific
    methodology and constructs the exact combination of loss components.
    """
    loss_cfg = config.get("loss", {})
    loss_name = str(loss_cfg.get("name", "")).lower().strip()
    model_cfg = config.get("model", {})
    is_multitask = bool(
        loss_name == "multitask"
        or (model_cfg.get("multitask", False) and loss_name not in ("single", "glas", "monuseg", "monusac"))
    )

    if is_multitask:
        approach = str(model_cfg.get("approach", "4class_j")).lower().strip()
        enable_cell_flow = bool(model_cfg.get("enable_cell_flow", False))

        glas_cfg = dict(loss_cfg.get("glas", loss_cfg))
        monuseg_cfg = dict(loss_cfg.get("monuseg", loss_cfg))
        monusac_cfg = dict(loss_cfg.get("monusac", loss_cfg))

        # Cell-only flow: never supervise flow on GLaS, always enable flow on MoNuSeg & MoNuSAC
        if enable_cell_flow or approach in ("cell_flow", "mixed_flow"):
            glas_cfg["flow_weight"] = 0.0
            if "flow_weight" not in monuseg_cfg:
                monuseg_cfg["flow_weight"] = float(loss_cfg.get("cell_flow_weight", 1.0))
            if "flow_weight" not in monusac_cfg:
                monusac_cfg["flow_weight"] = float(loss_cfg.get("cell_flow_weight", 1.0))
            glas_approach = str(glas_cfg.get("approach", "binary" if approach in ("cell_flow", "mixed_flow") else approach))
            cell_approach = str(monuseg_cfg.get("approach", "flow"))
        else:
            glas_approach = str(glas_cfg.get("approach", approach))
            cell_approach = str(monuseg_cfg.get("approach", approach))

        glas_loss = build_task_loss(glas_cfg, approach=glas_approach)
        monuseg_loss = build_task_loss(monuseg_cfg, approach=cell_approach)

        if not any(k in monusac_cfg for k in ("class_ce_weight", "classification_ce_weight", "cls_ce_weight", "cls_weight")):
            monusac_cfg["class_ce_weight"] = 1.0
        if not any(k in monusac_cfg for k in ("class_dice_weight", "classification_dice_weight", "cls_dice_weight")):
            monusac_cfg["class_dice_weight"] = 1.0
        if not any(k in monusac_cfg for k in ("class_j_weight", "class_j_reg_weight", "classification_j_weight", "cls_j_weight")):
            if "class_j_weight" in loss_cfg:
                monusac_cfg["class_j_weight"] = loss_cfg["class_j_weight"]
            elif "j_classification_weight" in loss_cfg:
                monusac_cfg["class_j_weight"] = loss_cfg["j_classification_weight"]
        monusac_loss = build_task_loss(monusac_cfg, approach=str(monusac_cfg.get("approach", cell_approach)))

        task_weights = loss_cfg.get(
            "task_weights",
            {
                "glas": float(loss_cfg.get("glas_weight", 1.0)),
                "monuseg": float(loss_cfg.get("monuseg_weight", 1.0)),
                "monusac": float(loss_cfg.get("monusac_weight", 1.0)),
            },
        )
        return MultiTaskLoss(glas_loss, monuseg_loss, monusac_loss, task_weights=task_weights)

    # Single-task loss
    approach = str(
        model_cfg.get("approach")
        or config.get("approach")
        or loss_cfg.get("approach")
        or config.get("dataset", {}).get("name")
        or "4class_j"
    ).lower().strip()

    task = config.get("model", {}).get("task") or config.get("dataset", {}).get("name") or approach
    task_cfg = loss_cfg.get(task, loss_cfg)
    return build_task_loss(task_cfg, approach=approach)


def build_multitask_loss(cfg: Dict[str, Any]) -> MultiTaskLoss:
    """Builds a MultiTaskLoss from configuration dictionary."""
    return build_loss({"loss": dict(cfg, name="multitask"), "model": {"multitask": True}})


__all__ = [
    "TaskSpecificLoss",
    "MultiTaskLoss",
    "build_task_loss",
    "build_multitask_loss",
    "build_loss",
    "JRegLoss",
    "WCE_J_SIMPL_Loss",
]
