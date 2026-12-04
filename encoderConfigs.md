Analyzed image_encoder.py:L1-102
Analyzed SDEBlock.py:L1-100
Analyzed SDOperator.py:L1-65
Analyzed decoder.py:L1-100
Ran list all model source files
Analyzed build_models.py:L1-100
Analyzed build_models.py:L740-816
Analyzed build_models.py:L100-220
Analyzed build_models.py:L280-450
Analyzed build_models.py:L451-550
Analyzed build_models.py:L630-740
Analyzed geometric_encoder.py:L1-50
Analyzed edgemap_encoder.py:L1-50
Analyzed edgemap_encoder.py:L51-100

Here is a comprehensive configuration guide covering all available parameter options for each encoder, decoder, and prediction head when writing YAML configuration files in this repository.

---

# Config File Guide: Encoders, Decoders & Model Parameters

```mermaid
graph TD
    Input["Input Image [B, 3, H, W]"] --> ImgEnc["Image Encoder (Depthwise SDE Block + Res Conv Pyramid)"]
    Input --> AuxEnc["Auxiliary Encoder (Geometric PointGrad OR EdgeMap CST)"]
    
    ImgEnc -->|"skip_l3, skip_l2, skip_l1, bottleneck"| Dec["Decoder (ConcatDownsample / Swin / MSDA / SDEConv)"]
    AuxEnc -->|"Multi-scale auxiliary features"| Dec
    
    Dec --> Heads["Prediction Heads (Binary / 4-Class J / Flow / Phenotype)"]
```

---

## 1. Top-Level Model Block (`model`)

At the root of the `model` block, you select the primary architecture and task settings:

| Parameter | Type | Default | Options / Valid Values | Description |
| :--- | :--- | :--- | :--- | :--- |
| `name` | string | `concat_downsample_attention` | `concat_downsample_attention`<br>`concat_downsample_edgemap`<br>`swin_cross_attention`<br>`concat_downsample_masked_decoders`<br>`msda` / `msda_edgemap`<br>`sde_conv_decoder` / `image_only_sde` | Model architecture family to build. |
| `task` | string | `glas` | `glas`, `monuseg`, `monusac`, `multitask` | Target dataset / task identifier. |
| `approach` | string | `4class_j` | `binary`<br>`4class_j`<br>`3class_j`<br>`flow`<br>`hovernet` | Output representation and loss formulation. |
| `multitask` | bool | `true` | `true`, `false` | Set to `false` for single-task models (e.g. GLaS or MoNuSeg binary) to disable cross-task heads and routing. |
| `bottleneck_kernel` | int | `1` | `1`, `3` | Kernel size of the bottleneck convolution at $1/8$ input resolution. |

---

## 2. Encoder Configurations

The codebase supports an **Image Encoder** paired with an auxiliary encoder (**Geometric Encoder** or **EdgeMap Encoder**), or used standalone (**Image-Only SDE**).

### A. Image Encoder (`model.encoder`)
Extracts deep visual features coupled with Structural Differential Evolution (SDE) texture filtering:

```yaml
model:
  encoder:
    in_channels: 3
    encoder_channels: [64, 128, 128, 256]
    sde_r: 3
    bottleneck_kernel: 3
    sde_block: "Full"
    sd_conv_type: "learned"
```

| Parameter | Type | Default | Options | Description |
| :--- | :--- | :--- | :--- | :--- |
| `in_channels` | int | `3` | `3` (RGB), `1` (Grayscale) | Number of channels in the input image. |
| `encoder_channels` | list[int] | `[64, 128, 128, 256]` | e.g. `[64, 128, 128, 256]` or `[32, 64, 64, 128]` | Channel dimensions for `[skip_l3, skip_l2, skip_l1, bottleneck]`. |
| `sde_r` | int | `3` | `2`, `3`, `4`, `8` | Reduction ratio for channel squashing prior to LBP and Motif operators: $C_{sq} = \max(1, C_{enc} // r)$. |
| `bottleneck_kernel` | int | `1` | `1`, `3` | Kernel size for the deepest bottleneck conv block. |
| `sde_block` | string | `"Full"` | `"Full"`, `"SE_only"`, `"no_sdeblock"` / `"none"` | SDE structural fusion mode (see Section 4 for detailed behaviors). |
| `sd_conv_type` | string | `"learned"` | `"learned"`, `"grayscale"` / `"gray"` | How input channels are projected before LBP/Motif: `"learned"` uses a $3 \times 3$ `Conv2d`, `"grayscale"` uses fixed luminance weighting ($0.299R + 0.587G + 0.114B$). |

---

### B. Auxiliary Encoders

#### Option 1: EdgeMap Encoder (`model.edgemap_encoder`)
Extracts multi-scale edge features via **Color Structure Tensors (CST)** (eigenvalue trace and components $J_{xx}, J_{yy}, J_{xy}$):
```yaml
model:
  edgemap_encoder:
    in_channels: 3
    encoder_channels: [64, 128, 128, 256]
```
- Used when `model.name` is `concat_downsample_edgemap` or `msda_edgemap`.
- `in_channels`: Number of RGB image channels (`3`).
- `encoder_channels`: Pyramid output channels matching the decoder's expected skip stages (`[64, 128, 128, 256]`).

#### Option 2: Geometric Encoder (`model.geometric_encoder`)
Extracts directional spatial derivative features via **PointGrad** (8 directional kernel convolutions):
```yaml
model:
  geometric_encoder:
    in_channels: 3
    encoder_channels: [64, 128, 128, 256]
```
- Used when `model.name` is `concat_downsample_attention`, `swin_cross_attention`, or `concat_downsample_masked_decoders`.
- `in_channels`: `3`.
- `encoder_channels`: `[64, 128, 128, 256]`.

---

## 3. Decoder Configurations (`model.decoder`)

### Decoder Type 1: Concat Downsample Attention (`concat_downsample_attention` / `concat_downsample_edgemap`)
Uses spatial downsample pooling and Multi-Head Self-Attention to fuse appearance and geometric/edge representations at each pyramid level:

```yaml
model:
  decoder:
    decoder_channels: [256, 128, 128, 64]
    skip_channels: [128, 128, 64]
    embed_dim: 128
    num_heads: 4
    dropout: 0.0
    sde_block: ["SE_only", "Full", "Full"]
    r: [16, 16, 8]
    pooled_sizes: [[32, 32], [32, 32], [64, 64], [64, 64]]
```

| Parameter | Type | Default | Options | Description |
| :--- | :--- | :--- | :--- | :--- |
| `decoder_channels` | list[int] | `[256, 128, 128, 64]` | 4-element integer list | Output channels from `[bottleneck, skip_l1, skip_l2, skip_l3]`. |
| `skip_channels` | list[int] | `[128, 128, 64]` | 3-element integer list | Channels incoming from encoder skips `[skip_l1, skip_l2, skip_l3]`. |
| `embed_dim` | int | `128` | `64`, `128`, `256` | Latent embedding dimension for multi-head self-attention fusion. |
| `num_heads` | int | `4` | `2`, `4`, `8` | Number of attention heads (must divide `embed_dim`). |
| `dropout` | float | `0.0` | `0.0` to `0.5` | Dropout probability within attention projection layers. |
| `sde_block` | list[str] | `["SE_only", "Full", "Full"]` | List of 3 strings | SDE mode applied at each upsampling stage (`skip_l1`, `skip_l2`, `skip_l3`). |
| `r` | list[int] | `[16, 16, 8]` | List of 3 ints | SDE reduction ratios per stage (`[skip_l1, skip_l2, skip_l3]`). |
| `pooled_sizes` | list[list[int]] | `[[32, 32], [32, 32], [64, 64], [64, 64]]` | 4 pairs of `[H, W]` | Spatial pooling resolutions for attention computation at `[bottleneck, skip_l1, skip_l2, skip_l3]`. Keeps attention memory bounded. |

---

### Decoder Type 2: Swin Cross-Attention (`swin_cross_attention`)
Replaces global downsampled self-attention with shifted-window cross-attention blocks:

```yaml
model:
  name: swin_cross_attention
  decoder:
    decoder_channels: [256, 128, 128, 64]
    skip_channels: [128, 128, 64]
    dim: 128
    depth: 2
    num_heads: 4
    window_size: 8
    mlp_ratio: 4.0
    qkv_bias: true
    drop: 0.0
    attn_drop: 0.0
    drop_path: 0.1
    sde_block: ["Full", "Full", "Full"]
    r: [16, 16, 8]
```

| Parameter | Type | Default | Options | Description |
| :--- | :--- | :--- | :--- | :--- |
| `dim` | int | `128` | `64`, `128`, `256` | Embedding dimension of the Swin blocks. |
| `depth` | int | `2` | `1`, `2`, `4` | Number of transformer layers per decoder stage. |
| `num_heads` | int | `4` | `2`, `4`, `8` | Number of attention heads. |
| `window_size` | int | `8` | `4`, `7`, `8`, `16` | Size of the local attention window. |
| `mlp_ratio` | float | `4.0` | `2.0`, `4.0` | Expansion ratio of the feed-forward network (FFN). |
| `drop_path` | float | `0.0` | `0.0` to `0.2` | Stochastic depth rate. |

---

### Decoder Type 3: Multi-Scale Deformable Attention (`msda` / `msda_edgemap`)
Uses sparse deformable sampling points across pyramid levels:

```yaml
model:
  name: msda
  decoder:
    decoder_channels: [256, 128, 128, 64]
    skip_channels: [128, 128, 64]
    embed_dim: 128
    num_heads: 4
    num_points: 4
    dropout: 0.0
    r: [16, 16, 16]
```

| Parameter | Type | Default | Options | Description |
| :--- | :--- | :--- | :--- | :--- |
| `num_points` | int | `4` | `2`, `4`, `8` | Number of deformable sampling points per head per level. |
| `num_heads` | int | `4` | `2`, `4`, `8` | Number of multi-scale deformable attention heads. |
| `r` | list[int] | `[16, 16, 16]` | 3-element int list | SDE channel reduction ratios across upsampling stages. |

---

### Decoder Type 4: Image-Only SDE Convolutional Decoder (`sde_conv_decoder` / `image_only_sde`)
A lean baseline with no multimodal fusion; features are upsampled via SDE and refined through dual convolutions:

```yaml
model:
  name: sde_conv_decoder
  decoder:
    decoder_channels: [256, 128, 128, 64]
    skip_channels: [128, 128, 64]
    sde_block: ["SE_only", "Full", "Full"]
    r: [16, 16, 8]
```

---

## 4. Understanding SDE Block Options (`sde_block`)

Across encoders and decoders, the `sde_block` setting controls the mathematical operator used for structural feature interaction:

| `sde_block` Mode | Operators Applied | Output Channels ($C_{sd}$) | Best Used For |
| :--- | :--- | :--- | :--- |
| `"Full"` | **SDOperator** (LBP + Motif feature difference + Decoder upsample) followed by **SEOperator** (Squeeze-and-Excitation gating). | $C_{LBP} + C_{Motif} + C_{dec}$ ($23 \cdot C_{sq} + C_{dec}$) | Early input stages and high-resolution skip layers where fine boundary texture is critical. |
| `"SE_only"` | Bypasses LBP/Motif; upsamples decoder features, concatenates skip and decoder features, and applies channel Squeeze-and-Excitation gating. | $C_{enc} + C_{dec}$ | Intermediate or bottleneck levels where deep semantic channel reweighting is desired without edge calculation overhead. |
| `"no_sdeblock"` / `"none"` | Bypasses both SDOperator and SEOperator; performs direct transposed conv upsampling followed by concatenation. | $C_{enc} + C_{dec}$ | Lean ablation experiments or fast baseline training. |

---

## 5. Prediction Heads Configuration (`model.heads`)

Controls the active task output heads:

```yaml
model:
  heads:
    approach: binary                 # 'binary', '4class_j', '3class_j', 'flow'
    segmentation:
      enabled: true
      num_classes: 1                 # 1 for binary, 4 for 4class_j, 3 for 3class_j
      num_gland_classes: 4           # (multitask only) GLaS specific classes
      num_cell_classes: 4            # (multitask only) MoNuSeg/MoNuSAC specific classes
    classification:
      enabled: false                # true for MoNuSAC phenotype classification
      num_classes: 5                 # 5: bg, epithelial, lymphocyte, neutrophil, macrophage
    flow:
      enabled: false                # true for 2D HoVer-Net style gradient flow regression
      num_classes: 2                 # [dx, dy]
```

---

## 6. Complete Ready-to-Use YAML Examples

### Example A: Single-Task GLaS Binary Segmentation with EdgeMap
```yaml
model:
  name: concat_downsample_edgemap
  task: glas
  approach: binary
  multitask: false
  bottleneck_kernel: 3
  encoder:
    sde_block: Full
    sd_conv_type: learned
    bottleneck_kernel: 3
    in_channels: 3
    encoder_channels: [64, 128, 128, 256]
    sde_r: 3
  edgemap_encoder:
    in_channels: 3
    encoder_channels: [64, 128, 128, 256]
  decoder:
    decoder_channels: [256, 128, 128, 64]
    skip_channels: [128, 128, 64]
    embed_dim: 128
    num_heads: 4
    sde_block: ["Full", "Full", "Full"]
    r: [16, 16, 8]
    pooled_sizes: [[32, 32], [32, 32], [64, 64], [64, 64]]
    dropout: 0.0
  heads:
    approach: binary
    segmentation:
      enabled: true
      num_classes: 1
    classification:
      enabled: false
    flow:
      enabled: false
```

### Example B: Multi-Task Architecture with Swin Cross-Attention
```yaml
model:
  name: swin_cross_attention
  task: multitask
  approach: 4class_j
  multitask: true
  bottleneck_kernel: 1
  encoder:
    sde_block: Full
    sd_conv_type: learned
    in_channels: 3
    encoder_channels: [64, 128, 128, 256]
    sde_r: 3
  geometric_encoder:
    in_channels: 3
    encoder_channels: [64, 128, 128, 256]
  decoder:
    decoder_channels: [256, 128, 128, 64]
    skip_channels: [128, 128, 64]
    dim: 128
    depth: 2
    num_heads: 4
    window_size: 8
    mlp_ratio: 4.0
    sde_block: ["Full", "Full", "Full"]
    r: [16, 16, 8]
  heads:
    approach: 4class_j
    segmentation:
      enabled: true
      num_gland_classes: 4
      num_cell_classes: 4
    classification:
      enabled: true
      num_classes: 5
    flow:
      enabled: false
```