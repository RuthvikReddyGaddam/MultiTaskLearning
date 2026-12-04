# models/concat_downsample_attention/model_two_decoders.py
"""
Compact Two-Decoder Concat-Downsample-Attention Multi-Task Models for `multitask_v2`.

Exactly two models, auto-selected from YAML encoder blocks:
  1. ThreeEncoderTwoDecoderModel:
       - Discrete encoders: image_encoder + edgemap_encoder + geometric_encoder
       - Decoders: TriModalDecoder (gland_decoder + cell_decoder)
  2. TwoEncoderTwoDecoderModel:
       - Discrete encoders: image_encoder + aux_encoder (GeometricEncoder or EdgeMapEncoder)
       - Decoders: Decoder (gland_decoder + cell_decoder)

Shared Two-Decoder Multi-Head Structure:
  - gland_decoder (512px GLaS):
      * gland_head: SegmentationHead(64 -> 1 ch, 1 conv layer) [binary + TopologyLoss, flow-free]
  - cell_decoder (256px MoNuSeg + MoNuSAC):
      * cell_seg_head:   SegmentationHead(64 -> 1 ch, 1 conv layer)
      * cell_flow_head:  FlowHead(64 -> 2 ch, 1 conv layer + Tanh)
      * cell_class_head: SegmentationHead(64 -> 5 ch, 2 conv layers; MoNuSAC-only gradient isolation)

Canonical Output Keys:
  - gland_seg, cell_seg, cell_flow, cell_class
"""

from typing import Optional, Dict, Any, Tuple
import torch
from torch import nn

from models.encoders.image_encoder import ImageEncoder
from models.encoders.edgemap_encoder import EdgeMapEncoder
from models.encoders.geometric_encoder import GeometricEncoder
from models.concat_downsample_attention.decoder.decoder import Decoder
from models.concat_downsample_attention.decoder.trimodal_decoder import TriModalDecoder
from models.heads.prediction_head import SegmentationHead, FlowHead


def _slice_features(feat_dict: Dict[str, Any], idxs: torch.Tensor) -> Dict[str, Any]:
    """Slices multi-scale feature dicts along batch dimension."""
    res = {}
    for k, v in feat_dict.items():
        if isinstance(v, dict):
            res[k] = {sub_k: sub_v[idxs] for sub_k, sub_v in v.items()}
        elif isinstance(v, torch.Tensor):
            res[k] = v[idxs]
        else:
            res[k] = v
    return res


class _TwoDecoderBase(nn.Module):
    """Minimal shared routing and normalized multi-layer heads for both 2-encoder and 3-encoder models."""

    def _init_heads(
        self,
        head_in_channels: int = 64,
        gland_in_channels: Optional[int] = None,
        cell_in_channels: Optional[int] = None,
        num_gland_classes: int = 1,
        num_cell_classes: int = 1,
        num_classification_classes: int = 5,
        gland_head_layers: int = 1,
        cell_seg_head_layers: int = 1,
        cell_flow_head_layers: int = 1,
        cell_class_head_layers: int = 2,
    ) -> None:
        self.num_gland_classes = int(num_gland_classes)
        self.num_cell_classes = int(num_cell_classes)
        self.num_classification_classes = int(num_classification_classes)

        g_in = int(gland_in_channels if gland_in_channels is not None else head_in_channels)
        c_in = int(cell_in_channels if cell_in_channels is not None else head_in_channels)

        self.gland_head = SegmentationHead(
            in_channels=g_in,
            num_classes=self.num_gland_classes,
            num_layers=int(gland_head_layers),
        )
        self.cell_seg_head = SegmentationHead(
            in_channels=c_in,
            num_classes=self.num_cell_classes,
            num_layers=int(cell_seg_head_layers),
        )
        self.cell_flow_head = FlowHead(
            in_channels=c_in,
            num_classes=2,
            num_layers=int(cell_flow_head_layers),
        )
        self.cell_class_head = SegmentationHead(
            in_channels=c_in,
            num_classes=self.num_classification_classes,
            num_layers=int(cell_class_head_layers),
        )

    def _encode(self, x: torch.Tensor) -> Tuple[Dict[str, Any], ...]:
        raise NotImplementedError

    def forward(
        self,
        x: torch.Tensor,
        task: Optional[str] = None,
        task_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if x.ndim != 4:
            raise ValueError(f"Input must have shape [B, C, H, W], but received {x.shape}.")

        feats = self._encode(x)

        # 1. Single-task evaluation mode
        if task is not None and task_ids is None:
            if task in ("glas", "gland"):
                feat_gland = self.gland_decoder(*feats)
                return {"gland_seg": self.gland_head(feat_gland)}
            if task in ("monuseg", "monusac", "cell"):
                feat_cell = self.cell_decoder(*feats)
                return {
                    "cell_seg": self.cell_seg_head(feat_cell),
                    "cell_flow": self.cell_flow_head(feat_cell),
                    "cell_class": self.cell_class_head(feat_cell),
                }

        # 2. Dense evaluation mode (eval without task or task_ids)
        if not self.training and task_ids is None:
            feat_gland = self.gland_decoder(*feats)
            feat_cell = self.cell_decoder(*feats)
            return {
                "gland_seg": self.gland_head(feat_gland),
                "cell_seg": self.cell_seg_head(feat_cell),
                "cell_flow": self.cell_flow_head(feat_cell),
                "cell_class": self.cell_class_head(feat_cell),
            }

        # 3. Sliced multi-task training/validation mode
        if task_ids is None:
            raise ValueError("task_ids must be provided during training.")

        is_gland_idx = (task_ids == 0).nonzero(as_tuple=True)[0]
        is_cell_idx = ((task_ids == 1) | (task_ids == 2)).nonzero(as_tuple=True)[0]
        outputs: Dict[str, torch.Tensor] = {}

        # GLaS branch (flow-free, zero gradient to cell decoder/heads)
        if len(is_gland_idx) > 0:
            g_feats = feats if len(is_gland_idx) == x.shape[0] else tuple(_slice_features(f, is_gland_idx) for f in feats)
            outputs["gland_seg"] = self.gland_head(self.gland_decoder(*g_feats))

        # Cell branch (MoNuSeg + MoNuSAC; cell_class_head strictly receives MoNuSAC features only)
        if len(is_cell_idx) > 0:
            c_feats = feats if len(is_cell_idx) == x.shape[0] else tuple(_slice_features(f, is_cell_idx) for f in feats)
            feat_cell = self.cell_decoder(*c_feats)

            outputs["cell_seg"] = self.cell_seg_head(feat_cell)
            outputs["cell_flow"] = self.cell_flow_head(feat_cell)

            sub_monusac = (task_ids[is_cell_idx] == 2)
            if sub_monusac.any():
                outputs["cell_class"] = self.cell_class_head(feat_cell[sub_monusac])

        return outputs


class ThreeEncoderTwoDecoderModel(_TwoDecoderBase):
    """
    3-Encoder (Image + EdgeMap + Geometric) + 2-Decoder (TriModalDecoder) Multi-Task Model.
    Discrete encoder attributes: image_encoder, edgemap_encoder, geometric_encoder.
    """
    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels=(64, 128, 128, 256),
        edgemap_in_channels: int = 3,
        edgemap_encoder_channels=None,
        geometric_in_channels: int = 3,
        geometric_encoder_channels=None,
        decoder_channels=(256, 128, 128, 64),
        skip_channels=(128, 128, 64),
        embed_dim: int = 128,
        num_heads: int = 4,
        sde_block=("SE_only", "Full", "Full"),
        r=(16, 16, 8),
        gland_pooled_sizes=((16, 16), (16, 16), (32, 32), (32, 32)),
        cell_pooled_sizes=((16, 16), (16, 16), (32, 32), (32, 32)),
        dropout: float = 0.1,
        image_sde_r: int = 3,
        image_sde_block: str = "Full",
        image_sd_conv_type: str = "learned",
        bottleneck_kernel: int = 3,
        num_gland_classes: int = 1,
        num_cell_classes: int = 1,
        num_classification_classes: int = 5,
        gland_decoder_cfg: Optional[Dict[str, Any]] = None,
        cell_decoder_cfg: Optional[Dict[str, Any]] = None,
        gland_head_layers: int = 1,
        cell_seg_head_layers: int = 1,
        cell_flow_head_layers: int = 1,
        cell_class_head_layers: int = 2,
    ):
        super().__init__()
        edge_ch = tuple(edgemap_encoder_channels or encoder_channels)
        geom_ch = tuple(geometric_encoder_channels or encoder_channels)

        self.num_encoders = 3
        self.image_encoder = ImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=image_sde_r,
            bottleneck_kernel=bottleneck_kernel,
            sde_block=image_sde_block,
            sd_conv_type=image_sd_conv_type,
        )
        self.edgemap_encoder = EdgeMapEncoder(in_channels=edgemap_in_channels, out_channels=edge_ch)
        self.geometric_encoder = GeometricEncoder(in_channels=geometric_in_channels, out_channels=geom_ch)

        rev_edge = tuple(reversed(edge_ch))
        rev_geom = tuple(reversed(geom_ch))

        g_cfg = dict(
            num_heads=num_heads, channels=decoder_channels, skip_channels=skip_channels,
            embed_dim=embed_dim, sde_block=sde_block, r=r, pooled_sizes=gland_pooled_sizes, dropout=dropout,
        )
        if gland_decoder_cfg:
            g_cfg.update(gland_decoder_cfg)

        c_cfg = dict(
            num_heads=num_heads, channels=decoder_channels, skip_channels=skip_channels,
            embed_dim=embed_dim, sde_block=sde_block, r=r, pooled_sizes=cell_pooled_sizes, dropout=dropout,
        )
        if cell_decoder_cfg:
            c_cfg.update(cell_decoder_cfg)

        self.gland_decoder = TriModalDecoder(
            edge_channels=rev_edge, geometry_channels=rev_geom, **g_cfg,
        )
        self.cell_decoder = TriModalDecoder(
            edge_channels=rev_edge, geometry_channels=rev_geom, **c_cfg,
        )

        self._init_heads(
            gland_in_channels=g_cfg["channels"][-1],
            cell_in_channels=c_cfg["channels"][-1],
            num_gland_classes=num_gland_classes,
            num_cell_classes=num_cell_classes,
            num_classification_classes=num_classification_classes,
            gland_head_layers=gland_head_layers,
            cell_seg_head_layers=cell_seg_head_layers,
            cell_flow_head_layers=cell_flow_head_layers,
            cell_class_head_layers=cell_class_head_layers,
        )

    def _encode(self, x: torch.Tensor):
        return self.image_encoder(x), self.edgemap_encoder(x), self.geometric_encoder(x)


class TwoEncoderTwoDecoderModel(_TwoDecoderBase):
    """
    2-Encoder (Image + 1 Auxiliary Encoder) + 2-Decoder (Decoder) Multi-Task Model.
    Discrete, clash-free encoder attributes: image_encoder, aux_encoder (GeometricEncoder or EdgeMapEncoder).
    """
    def __init__(
        self,
        aux_encoder_type: str = "geometric",
        in_channels: int = 3,
        encoder_channels=(64, 128, 128, 256),
        aux_in_channels: int = 3,
        aux_encoder_channels=None,
        decoder_channels=(256, 128, 128, 64),
        skip_channels=(128, 128, 64),
        embed_dim: int = 128,
        num_heads: int = 4,
        sde_block=("SE_only", "Full", "Full"),
        r=(16, 16, 8),
        gland_pooled_sizes=((16, 16), (16, 16), (32, 32), (32, 32)),
        cell_pooled_sizes=((16, 16), (16, 16), (32, 32), (32, 32)),
        dropout: float = 0.1,
        image_sde_r: int = 3,
        image_sde_block: str = "Full",
        image_sd_conv_type: str = "learned",
        bottleneck_kernel: int = 3,
        num_gland_classes: int = 1,
        num_cell_classes: int = 1,
        num_classification_classes: int = 5,
        gland_decoder_cfg: Optional[Dict[str, Any]] = None,
        cell_decoder_cfg: Optional[Dict[str, Any]] = None,
        gland_head_layers: int = 1,
        cell_seg_head_layers: int = 1,
        cell_flow_head_layers: int = 1,
        cell_class_head_layers: int = 2,
    ):
        super().__init__()
        aux_type = str(aux_encoder_type).lower().strip()
        if aux_type not in ("geometric", "edgemap"):
            raise ValueError(f"aux_encoder_type must be 'geometric' or 'edgemap', got '{aux_encoder_type}'.")

        aux_ch = tuple(aux_encoder_channels or encoder_channels)
        self.num_encoders = 2
        self.aux_encoder_type = aux_type

        self.image_encoder = ImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=image_sde_r,
            bottleneck_kernel=bottleneck_kernel,
            sde_block=image_sde_block,
            sd_conv_type=image_sd_conv_type,
        )
        if aux_type == "geometric":
            self.aux_encoder = GeometricEncoder(in_channels=aux_in_channels, out_channels=aux_ch)
        else:
            self.aux_encoder = EdgeMapEncoder(in_channels=aux_in_channels, out_channels=aux_ch)

        rev_aux = tuple(reversed(aux_ch))
        g_cfg = dict(
            num_heads=num_heads, channels=decoder_channels, skip_channels=skip_channels,
            embed_dim=embed_dim, sde_block=sde_block, r=r, pooled_sizes=gland_pooled_sizes, dropout=dropout,
        )
        if gland_decoder_cfg:
            g_cfg.update(gland_decoder_cfg)

        c_cfg = dict(
            num_heads=num_heads, channels=decoder_channels, skip_channels=skip_channels,
            embed_dim=embed_dim, sde_block=sde_block, r=r, pooled_sizes=cell_pooled_sizes, dropout=dropout,
        )
        if cell_decoder_cfg:
            c_cfg.update(cell_decoder_cfg)

        self.gland_decoder = Decoder(geometry_channels=rev_aux, **g_cfg)
        self.cell_decoder = Decoder(geometry_channels=rev_aux, **c_cfg)

        self._init_heads(
            gland_in_channels=g_cfg["channels"][-1],
            cell_in_channels=c_cfg["channels"][-1],
            num_gland_classes=num_gland_classes,
            num_cell_classes=num_cell_classes,
            num_classification_classes=num_classification_classes,
            gland_head_layers=gland_head_layers,
            cell_seg_head_layers=cell_seg_head_layers,
            cell_flow_head_layers=cell_flow_head_layers,
            cell_class_head_layers=cell_class_head_layers,
        )

    def _encode(self, x: torch.Tensor):
        return self.image_encoder(x), self.aux_encoder(x)
