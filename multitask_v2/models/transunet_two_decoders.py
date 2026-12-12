# models/transunet_two_decoders.py
"""
Independent TransUNet + ResSDENet Multi-Task Two-Decoder Models for `multitask_v2`.

Two architectures (both using 2 decoupled decoders for 3 tasks: GLaS, MoNuSeg, MoNuSAC):
  1. TransUNetSDENetTwoDecoderModel (`transunet_sdenet_two_decoders`):
       - Encoder: ResSDENetImageEncoder (1/16 bottleneck, 16x16 for 256x256 input)
       - Bottleneck: No-pooling TransUNetBottleneck (configurable `num_layers`)
       - Decoders: 2 decoupled SDENetImageDecoders (Full SDE blocks + 2x final upsample)
  2. TransUNetTriModalTwoDecoderModel (`transunet_trimodal_two_decoders`):
       - Encoders: ResSDENetImageEncoder + EdgeMapEncoder + GeometricEncoder
       - Bottleneck: No-pooling TransUNetBottleneck on ImageEncoder bottleneck (configurable `num_layers`)
       - Decoders: 2 decoupled TriModalDecoders (Full SDE blocks + TriModalFusion + 2x final upsample)
"""

from typing import Dict, Any, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.encoders.resnet_sde_image_encoder import ResSDENetImageEncoder
from models.encoders.edgemap_encoder import EdgeMapEncoder
from models.encoders.geometric_encoder import GeometricEncoder
from models.encoders.image_encoder import ConvBlock
from models.encoders.sde_block.SDEBlock import SDEBlock
from models.concat_downsample_attention.decoder.trimodal_decoder import TriModalDecoder
from models.concat_downsample_attention.model_two_decoders import _TwoDecoderBase


class TransUNetBottleneck(nn.Module):
    """
    No-pooling TransUNet Transformer bottleneck operating directly on [B, C, H, W]
    (e.g. [B, 256, 16, 16] = 256 tokens from ResSDENetImageEncoder on 256x256 input).
    """

    def __init__(
        self,
        in_channels: int = 256,
        embed_dim: int = 256,
        num_layers: int = 4,
        num_heads: int = 4,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
        base_grid_size: Tuple[int, int] = (16, 16),
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.embed_dim = int(embed_dim)
        self.num_layers = int(num_layers)
        self.base_grid_size = (int(base_grid_size[0]), int(base_grid_size[1]))

        self.in_proj = (
            nn.Identity()
            if self.in_channels == self.embed_dim
            else nn.Conv2d(self.in_channels, self.embed_dim, kernel_size=1, bias=False)
        )
        self.out_proj = (
            nn.Identity()
            if self.embed_dim == self.in_channels
            else nn.Conv2d(self.embed_dim, self.in_channels, kernel_size=1, bias=False)
        )

        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.embed_dim, self.base_grid_size[0], self.base_grid_size[1])
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim,
            nhead=int(num_heads),
            dim_feedforward=int(round(self.embed_dim * float(mlp_ratio))),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers,
            norm=nn.LayerNorm(self.embed_dim),
        )
        self.residual_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, h, w = x.shape
        feat = self.in_proj(x)
        pos = self.pos_embed
        if (h, w) != self.base_grid_size:
            pos = F.interpolate(pos, size=(h, w), mode="bilinear", align_corners=False)
        tokens = (feat + pos).flatten(2).transpose(1, 2)  # [B, H*W, embed_dim]
        tokens = self.transformer(tokens)
        out = tokens.transpose(1, 2).reshape(-1, self.embed_dim, h, w)
        out = self.out_proj(out)
        return x + self.residual_scale * out


class _SDEDecoderBlock(nn.Module):
    """Single image-only SDE decoder stage: SDEBlock -> ConvBlock."""

    def __init__(
        self,
        skip_channels: int,
        decoder_channels: int,
        out_channels: int,
        r: int,
        sde_block: str = "Full",
    ):
        super().__init__()
        self.sde_block = SDEBlock(
            in_channels=skip_channels,
            dec_in_channels=decoder_channels,
            sde_block=sde_block,
            r=r,
            k_size=3,
            padding=1,
            stride=1,
            input=False,
        )
        c_sd = self.sde_block.calculate_C_sd()
        self.conv_block = ConvBlock(in_channels=c_sd, out_channels=out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.sde_block(skip, x)
        return self.conv_block(x)


class SDENetImageDecoder(nn.Module):
    """
    Image-only SDENet decoder (skip_l1 -> skip_l2 -> skip_l3) using Full SDE blocks,
    paired with a final 2x upsample stem to restore full input resolution from 1/2.
    """

    FEATURE_NAMES = ("skip_l1", "skip_l2", "skip_l3")

    def __init__(
        self,
        channels: Tuple[int, ...] = (256, 128, 128, 64),
        skip_channels: Tuple[int, ...] = (128, 128, 64),
        sde_block: Tuple[str, ...] = ("Full", "Full", "Full"),
        r: Tuple[int, ...] = (16, 16, 8),
    ):
        super().__init__()
        blocks = {}
        for idx, name in enumerate(self.FEATURE_NAMES):
            blocks[name] = _SDEDecoderBlock(
                skip_channels=skip_channels[idx],
                decoder_channels=channels[idx],
                out_channels=channels[idx + 1],
                r=r[idx],
                sde_block=sde_block[idx],
            )
        self.decoder_blocks = nn.ModuleDict(blocks)
        self.final_upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            ConvBlock(channels[-1], channels[-1], kernel_size=3, stride=1, padding=1),
        )

    def forward(self, image_features: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = image_features["bottleneck"]
        for name in self.FEATURE_NAMES:
            x = self.decoder_blocks[name](x=x, skip=image_features[name])
        return self.final_upsample(x)


class TransUNetSDENetTwoDecoderModel(_TwoDecoderBase):
    """
    Model 1: ResSDENetImageEncoder + TransUNetBottleneck + 2 SDENetImageDecoders.
    """

    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels: Tuple[int, ...] = (64, 128, 128, 256),
        decoder_channels: Tuple[int, ...] = (256, 128, 128, 64),
        skip_channels: Tuple[int, ...] = (128, 128, 64),
        sde_block: Tuple[str, ...] = ("Full", "Full", "Full"),
        r: Tuple[int, ...] = (16, 16, 8),
        image_sde_r: int = 3,
        image_sde_block: str = "Full",
        image_sd_conv_type: str = "gray",
        bottleneck_kernel: int = 3,
        transunet_num_layers: int = 4,
        transunet_embed_dim: int = 256,
        transunet_num_heads: int = 4,
        transunet_mlp_ratio: float = 4.0,
        transunet_dropout: float = 0.1,
        transunet_grid_size: Tuple[int, int] = (16, 16),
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
        self.num_encoders = 1
        self.image_encoder = ResSDENetImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=image_sde_r,
            bottleneck_kernel=bottleneck_kernel,
            sde_block=image_sde_block,
            sd_conv_type=image_sd_conv_type,
        )
        self.transunet_bottleneck = TransUNetBottleneck(
            in_channels=encoder_channels[-1],
            embed_dim=transunet_embed_dim,
            num_layers=transunet_num_layers,
            num_heads=transunet_num_heads,
            mlp_ratio=transunet_mlp_ratio,
            dropout=transunet_dropout,
            base_grid_size=transunet_grid_size,
        )

        g_cfg = dict(channels=decoder_channels, skip_channels=skip_channels, sde_block=sde_block, r=r)
        if gland_decoder_cfg:
            for k in ("channels", "skip_channels", "sde_block", "r"):
                if k in gland_decoder_cfg:
                    g_cfg[k] = gland_decoder_cfg[k]

        c_cfg = dict(channels=decoder_channels, skip_channels=skip_channels, sde_block=sde_block, r=r)
        if cell_decoder_cfg:
            for k in ("channels", "skip_channels", "sde_block", "r"):
                if k in cell_decoder_cfg:
                    c_cfg[k] = cell_decoder_cfg[k]

        self.gland_decoder = SDENetImageDecoder(**g_cfg)
        self.cell_decoder = SDENetImageDecoder(**c_cfg)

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

    def _encode(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor]]:
        img_feats = self.image_encoder(x)
        img_feats["bottleneck"] = self.transunet_bottleneck(img_feats["bottleneck"])
        return (img_feats,)


class TransUNetTriModalTwoDecoderModel(_TwoDecoderBase):
    """
    Model 2: ResSDENetImageEncoder (+ TransUNetBottleneck) + EdgeMapEncoder + GeometricEncoder
             -> 2 TriModalDecoders + 2x final upsample to full input resolution.
    """

    def __init__(
        self,
        in_channels: int = 3,
        encoder_channels: Tuple[int, ...] = (64, 128, 128, 256),
        edgemap_in_channels: int = 3,
        edgemap_encoder_channels: Optional[Tuple[int, ...]] = None,
        geometric_in_channels: int = 3,
        geometric_encoder_channels: Optional[Tuple[int, ...]] = None,
        decoder_channels: Tuple[int, ...] = (256, 128, 128, 64),
        skip_channels: Tuple[int, ...] = (128, 128, 64),
        embed_dim: int = 128,
        num_heads: int = 4,
        sde_block: Tuple[str, ...] = ("Full", "Full", "Full"),
        r: Tuple[int, ...] = (16, 16, 8),
        gland_pooled_sizes: Tuple[Tuple[int, int], ...] = ((16, 16), (16, 16), (32, 32), (32, 32)),
        cell_pooled_sizes: Tuple[Tuple[int, int], ...] = ((16, 16), (16, 16), (32, 32), (32, 32)),
        dropout: float = 0.1,
        image_sde_r: int = 3,
        image_sde_block: str = "Full",
        image_sd_conv_type: str = "gray",
        bottleneck_kernel: int = 3,
        transunet_num_layers: int = 4,
        transunet_embed_dim: int = 256,
        transunet_num_heads: int = 4,
        transunet_mlp_ratio: float = 4.0,
        transunet_dropout: float = 0.1,
        transunet_grid_size: Tuple[int, int] = (16, 16),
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

        self.image_encoder = ResSDENetImageEncoder(
            in_channels=in_channels,
            out_channels=encoder_channels,
            r=image_sde_r,
            bottleneck_kernel=bottleneck_kernel,
            sde_block=image_sde_block,
            sd_conv_type=image_sd_conv_type,
        )
        self.transunet_bottleneck = TransUNetBottleneck(
            in_channels=encoder_channels[-1],
            embed_dim=transunet_embed_dim,
            num_layers=transunet_num_layers,
            num_heads=transunet_num_heads,
            mlp_ratio=transunet_mlp_ratio,
            dropout=transunet_dropout,
            base_grid_size=transunet_grid_size,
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

        class _UpsampledTriModalDecoder(nn.Module):
            def __init__(self, trimodal_dec: TriModalDecoder, out_ch: int):
                super().__init__()
                self.trimodal = trimodal_dec
                self.final_upsample = nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    ConvBlock(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
                )

            def forward(self, img_f, edge_f, geom_f):
                return self.final_upsample(self.trimodal(img_f, edge_f, geom_f))

        self.gland_decoder = _UpsampledTriModalDecoder(
            TriModalDecoder(edge_channels=rev_edge, geometry_channels=rev_geom, **g_cfg),
            out_ch=g_cfg["channels"][-1],
        )
        self.cell_decoder = _UpsampledTriModalDecoder(
            TriModalDecoder(edge_channels=rev_edge, geometry_channels=rev_geom, **c_cfg),
            out_ch=c_cfg["channels"][-1],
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
        img_feats = self.image_encoder(x)
        img_feats["bottleneck"] = self.transunet_bottleneck(img_feats["bottleneck"])
        return img_feats, self.edgemap_encoder(x), self.geometric_encoder(x)


def _parse_pooled_sizes(val, default=((16, 16), (16, 16), (32, 32), (32, 32))):
    if val is None:
        return default
    return tuple(tuple(size) for size in val)


def _parse_decoder_block(specific_cfg: Dict[str, Any], fallback_cfg: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(fallback_cfg or {})
    if isinstance(specific_cfg, dict):
        merged.update(specific_cfg)
    return dict(
        channels=tuple(merged.get("decoder_channels", merged.get("channels", (256, 128, 128, 64)))),
        skip_channels=tuple(merged.get("skip_channels", (128, 128, 64))),
        embed_dim=int(merged.get("embed_dim", 128)),
        num_heads=int(merged.get("num_heads", 4)),
        sde_block=tuple(merged.get("sde_block", ("Full", "Full", "Full"))),
        r=tuple(merged.get("r", (16, 16, 8))),
        pooled_sizes=_parse_pooled_sizes(merged.get("pooled_sizes", None)),
        dropout=float(merged.get("dropout", 0.1)),
    )


def build_transunet_model(config: Dict[str, Any]) -> nn.Module:
    model_cfg = config.get("model", {})
    model_name = str(model_cfg.get("name", "transunet_sdenet_two_decoders")).lower().strip()
    enc_cfg = model_cfg.get("image_encoder", model_cfg.get("encoder", {}))
    trans_cfg = model_cfg.get("transunet", {})
    edge_cfg = model_cfg.get("edgemap_encoder", {})
    geom_cfg = model_cfg.get("geometric_encoder", {})
    dec_cfg = model_cfg.get("decoder", {})
    gland_dec_cfg = _parse_decoder_block(model_cfg.get("gland_decoder", {}), dec_cfg)
    cell_dec_cfg = _parse_decoder_block(model_cfg.get("cell_decoder", {}), dec_cfg)
    heads_cfg = model_cfg.get("heads", {})

    in_channels = int(enc_cfg.get("in_channels", 3))
    encoder_channels = tuple(enc_cfg.get("encoder_channels", (64, 128, 128, 256)))

    seg_heads_cfg = heads_cfg.get("segmentation", {})
    cls_heads_cfg = heads_cfg.get("classification", {})
    flow_heads_cfg = heads_cfg.get("flow", {})

    trans_grid = tuple(int(v) for v in trans_cfg.get("grid_size", (16, 16)))

    shared_kwargs = dict(
        in_channels=in_channels,
        encoder_channels=encoder_channels,
        decoder_channels=gland_dec_cfg["channels"],
        skip_channels=gland_dec_cfg["skip_channels"],
        sde_block=gland_dec_cfg["sde_block"],
        r=gland_dec_cfg["r"],
        image_sde_r=int(enc_cfg.get("sde_r", 3)),
        image_sde_block=str(enc_cfg.get("sde_block", "Full")),
        image_sd_conv_type=str(enc_cfg.get("sd_conv_type", "gray")),
        bottleneck_kernel=int(enc_cfg.get("bottleneck_kernel", 3)),
        transunet_num_layers=int(trans_cfg.get("num_layers", 4)),
        transunet_embed_dim=int(trans_cfg.get("embed_dim", encoder_channels[-1])),
        transunet_num_heads=int(trans_cfg.get("num_heads", 4)),
        transunet_mlp_ratio=float(trans_cfg.get("mlp_ratio", 4.0)),
        transunet_dropout=float(trans_cfg.get("dropout", 0.1)),
        transunet_grid_size=trans_grid,
        num_gland_classes=int(seg_heads_cfg.get("num_gland_classes", 1)),
        num_cell_classes=int(seg_heads_cfg.get("num_cell_classes", 1)),
        num_classification_classes=int(cls_heads_cfg.get("num_classes", 5)),
        gland_decoder_cfg=gland_dec_cfg,
        cell_decoder_cfg=cell_dec_cfg,
        gland_head_layers=int(seg_heads_cfg.get("gland_num_layers", 1)),
        cell_seg_head_layers=int(seg_heads_cfg.get("cell_num_layers", 1)),
        cell_flow_head_layers=int(flow_heads_cfg.get("num_layers", 1)),
        cell_class_head_layers=int(cls_heads_cfg.get("num_layers", 2)),
    )

    if model_name == "transunet_trimodal_two_decoders":
        return TransUNetTriModalTwoDecoderModel(
            edgemap_in_channels=int(edge_cfg.get("in_channels", in_channels)),
            edgemap_encoder_channels=tuple(edge_cfg.get("encoder_channels", encoder_channels)),
            geometric_in_channels=int(geom_cfg.get("in_channels", in_channels)),
            geometric_encoder_channels=tuple(geom_cfg.get("encoder_channels", encoder_channels)),
            embed_dim=gland_dec_cfg["embed_dim"],
            num_heads=gland_dec_cfg["num_heads"],
            gland_pooled_sizes=gland_dec_cfg["pooled_sizes"],
            cell_pooled_sizes=cell_dec_cfg["pooled_sizes"],
            dropout=gland_dec_cfg["dropout"],
            **shared_kwargs,
        )

    if model_name == "transunet_sdenet_two_decoders":
        return TransUNetSDENetTwoDecoderModel(**shared_kwargs)

    raise ValueError(
        f"Unsupported TransUNet model.name='{model_name}'. "
        "Choose 'transunet_sdenet_two_decoders' or 'transunet_trimodal_two_decoders'."
    )


__all__ = [
    "TransUNetBottleneck",
    "SDENetImageDecoder",
    "TransUNetSDENetTwoDecoderModel",
    "TransUNetTriModalTwoDecoderModel",
    "build_transunet_model",
]
