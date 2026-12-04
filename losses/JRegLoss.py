# losses/JRegLoss.py
"""
Pairwise Soft Youden's J-Regularization Loss using the official jcell WCE_J_SIMPL algorithm,
enhanced with valid loss mask support for padded regions.

Reference:
    Guerrero-Pena et al. (ISBI 2020)
    J Regularization Improves Imbalanced Multiclass Segmentation
"""

from typing import Optional, Union, Dict, Tuple, List
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class WCE_J_SIMPL(nn.Module):
    """
    Direct implementation of jcell's WCE_J_SIMPL loss function with valid mask support.
    """

    def __init__(
        self,
        lambda_dict: Optional[Dict[int, Dict[int, float]]] = None,
        power: int = 1,
        lambda_vect: Optional[List[float]] = None,
        lambda_const: Optional[float] = None,
    ):
        super(WCE_J_SIMPL, self).__init__()
        self.power = power
        self.lambda_mat = dict()

        if (
            lambda_dict is not None
            and lambda_vect is not None
            and lambda_const is not None
        ):
            raise ValueError("Please provide only one lambda parameter")

        if lambda_dict is None and lambda_vect is None:
            self.lambda_mat = None

        if lambda_dict is not None:
            c = len(list(lambda_dict.keys()))
            self.lambda_mat = self.ones_dict(c, c)
            for key1, row in lambda_dict.items():
                if int(key1) not in list(self.lambda_mat.keys()):
                    self.lambda_mat[int(key1)] = dict()
                for key2, value in row.items():
                    self.lambda_mat[int(key1)][int(key2)] = float(value)

        elif lambda_vect is not None:
            llv = len(lambda_vect)
            if np.round(np.sqrt(llv)) ** 2 == llv:
                c = np.round(np.sqrt(llv)).astype(int)
                self.lambda_mat = self.ones_dict(c, c)
                k = 0
                for i in range(c):
                    for j in range(c):
                        self.lambda_mat[i][j] = lambda_vect[k]
                        k += 1
            else:
                c = -1
                for i in range(1000):
                    if ((2 * llv) / (i + 1)) == i:
                        c = i
                        break
                if c == -1:
                    raise ValueError("Please provide a valid lambda vector")

                self.lambda_mat = self.ones_dict(c, c)
                k = 0
                for i in range(c):
                    for j in range(i, c):
                        self.lambda_mat[i][j] = lambda_vect[k]
                        self.lambda_mat[j][i] = lambda_vect[k]
                        k += 1

        elif lambda_const is not None:
            self.const = lambda_const
        else:
            self.const = 0.5

    def ones_dict(self, d1: int, d2: int) -> Dict[int, Dict[int, float]]:
        lambda_mat = dict()
        for i in range(d1):
            if i not in list(lambda_mat.keys()):
                lambda_mat[i] = dict()
            for j in range(d2):
                lambda_mat[i][j] = float(1)
        return lambda_mat

    def zf_dict(self, d1: int, d2: int) -> Dict[int, Dict[int, float]]:
        lambda_mat = dict()
        for i in range(d1):
            if i not in list(lambda_mat.keys()):
                lambda_mat[i] = dict()
            for j in range(d2):
                lambda_mat[i][j] = float(self.const)
        return lambda_mat

    def crop(self, w: int, h: int, target: torch.Tensor) -> torch.Tensor:
        nt, ht, wt = target.size()
        offset_w, offset_h = (wt - w) // 2, (ht - h) // 2
        if offset_w > 0 and offset_h > 0:
            target = target[:, offset_h:-offset_h, offset_w:-offset_w].clone()
        return target

    def to_one_hot(self, target: torch.Tensor, size: torch.Size) -> torch.Tensor:
        n, c, h, w = size
        ymask = torch.FloatTensor(size).zero_().to(target.device)
        new_target = torch.LongTensor(n, 1, h, w).to(target.device)
        new_target[:, 0, :, :] = torch.clamp(target.detach(), 0, c - 1)
        ymask.scatter_(1, new_target, 1.0)
        return ymask

    def forward(
        self,
        input: torch.Tensor,
        target: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        eps = 1e-6

        n, c, h, w = input.size()
        if self.lambda_mat is None:
            lamb = self.zf_dict(c, c)
        else:
            assert len(list(self.lambda_mat.keys())) == c, (
                f"Lambda is expected to have dimension {c}x{c} but got "
                f"{len(list(self.lambda_mat.keys()))}x{len(list(self.lambda_mat.keys()))} instead"
            )
            lamb = self.lambda_mat

        log_p = F.log_softmax(input, dim=1)
        target = self.crop(w, h, target)
        ymask = self.to_one_hot(target, log_p.size()).float()

        p = F.softmax(input, dim=1)

        p = p.permute(0, 2, 3, 1).reshape((-1, c))
        log_p = log_p.permute(0, 2, 3, 1).reshape((-1, c))
        ymask = ymask.permute(0, 2, 3, 1).reshape((-1, c))

        # Apply valid mask (e.g., loss_mask for unpadded regions)
        if valid_mask is not None:
            vm = valid_mask.squeeze(1) if valid_mask.ndim == 4 and valid_mask.shape[1] == 1 else valid_mask
            vm = self.crop(w, h, vm)
            vm_flat = vm.to(device=input.device, dtype=torch.float32).reshape((-1, 1))
            p = p * vm_flat
            ymask = ymask * vm_flat

        all_sums = ymask.sum(0)
        lossd = 0

        final_mat = torch.matmul(p.T, ymask)
        for i in range(c):
            ni = all_sums[i]
            for j in range(c):
                nj = all_sums[j]
                if i == j:
                    continue

                if (ni * nj).item() > 0:
                    j_term = (
                        0.5 * (final_mat[i, i] / ni - final_mat[i, j] / nj)
                        + 0.5
                    ).clamp(min=eps, max=1.0)
                    tmp_loss = -lamb[i][j] * torch.log((j_term ** self.power).clamp(min=eps))
                else:
                    tmp_loss = (
                        torch.zeros((1,)).float().to(final_mat.device)
                    )[0]

                lossd += tmp_loss

        # weighted cross entropy
        if weight is not None:
            weight = self.crop(w, h, weight).reshape((-1, 1))
            for classes in range(c):
                ymask[..., classes] = (
                    ymask[..., classes].clone()
                    * lamb[classes][classes]
                    * (weight)
                )

        if valid_mask is not None:
            # Normalize cross-entropy by sum of valid pixels
            loss = -((log_p * ymask).sum(1)).sum() / vm_flat.sum().clamp_min(1.0)
        else:
            loss = -((log_p * ymask).sum(1)).mean()

        total = loss + lossd
        return total, loss, lossd


class JRegLoss(nn.Module):
    """
    Pairwise Soft Youden's J-Regularization Loss wrapper around WCE_J_SIMPL with valid mask support.

    Args:
        num_classes: Number of segmentation classes (typically 3 or 4).
        lambda_const: Constant penalty weight applied to all off-diagonal class pairs (default: 0.5).
        lambda_dict: Optional nested dictionary specifying pair-specific lambda weights.
        lambda_vect: Optional flat list specifying pair-specific lambda weights.
        pair_weights: Optional [C, C] tensor or array for backward compatibility.
        power: Power exponent for the J-regularization term (default: 1).
        eps: Numerical stability constant (default: 1e-8).
    """

    def __init__(
        self,
        num_classes: int = 4,
        lambda_const: Optional[float] = 0.5,
        lambda_dict: Optional[Dict[int, Dict[int, float]]] = None,
        lambda_vect: Optional[List[float]] = None,
        pair_weights=None,
        power: int = 1,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.power = power
        self.eps = eps

        # Convert pair_weights matrix to lambda_dict if provided
        if pair_weights is not None and lambda_dict is None and lambda_vect is None:
            pw = torch.as_tensor(pair_weights, dtype=torch.float32)
            c = pw.shape[0]
            lambda_dict = {}
            for i in range(c):
                lambda_dict[i] = {}
                for j in range(c):
                    lambda_dict[i][j] = float(pw[i, j].item())
            lambda_const = None

        if lambda_dict is not None:
            self.jcell_loss = WCE_J_SIMPL(lambda_dict=lambda_dict, power=self.power)
        elif lambda_vect is not None:
            self.jcell_loss = WCE_J_SIMPL(lambda_vect=lambda_vect, power=self.power)
        else:
            self.jcell_loss = WCE_J_SIMPL(lambda_const=lambda_const if lambda_const is not None else 0.5, power=self.power)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        weight: Optional[torch.Tensor] = None,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Forward pass computing J-regularized weighted cross entropy over valid mask pixels.

        Args:
            logits: [B, C, H, W] class logits.
            target: [B, H, W], [B, 1, H, W], or [B, C, H, W] target labels.
            mask: Optional [B, 1, H, W] or [B, H, W] binary mask where 1 indicates valid pixels.
            valid_mask: Alias for mask.
            weight: Optional pixel-level loss weighting map.
            return_components: If True, returns (total_loss, total_loss, 0.0) for logging.
        """
        if logits.ndim != 4:
            raise ValueError(f"Expected logits shape [B, C, H, W], got {logits.shape}")

        # Normalize target to [B, H, W]
        if target.ndim == 4 and target.shape[1] == 1:
            target = target.squeeze(1)
        elif target.ndim == 4 and target.shape[1] == logits.shape[1]:
            target = target.argmax(dim=1)

        vmask = valid_mask if valid_mask is not None else mask

        total_loss, ce_loss, j_loss = self.jcell_loss(
            input=logits,
            target=target,
            weight=weight,
            valid_mask=vmask,
        )

        if return_components:
            return total_loss, ce_loss, j_loss
        return total_loss


# Export aliases
WCE_JReg = WCE_J_SIMPL
WCE_J_SIMPL_Loss = JRegLoss
__all__ = ["WCE_J_SIMPL", "JRegLoss", "WCE_J_SIMPL_Loss", "WCE_JReg"]
