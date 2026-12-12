#set page(
  paper: "us-letter",
  margin: (x: 0.65in, y: 0.7in),
  numbering: "1 / 1",
  footer: context [
    #set text(size: 8pt, fill: luma(110))
    #h(1fr) multitask_v2 Technical Presentation #h(1fr) Page #counter(page).display("1 / 1", both: true)
  ],
)
#set text(size: 9.5pt, fill: rgb("#0f172a"))
#set par(leading: 0.6em, justify: false)
#set heading(numbering: none)

#show heading.where(level: 1): it => block(below: 0.8em)[
  #set text(size: 18pt, weight: "bold", fill: rgb("#0f172a"))
  #it.body
]
#show heading.where(level: 2): it => block(above: 1.4em, below: 0.6em)[
  #set text(size: 13pt, weight: "bold", fill: rgb("#1e3a8a"))
  #it.body
  #v(-0.4em)
  #line(length: 100%, stroke: 0.8pt + rgb("#cbd5e1"))
]
#show heading.where(level: 3): it => block(above: 1.0em, below: 0.45em)[
  #set text(size: 10.5pt, weight: "bold", fill: rgb("#1e293b"))
  #it.body
]
#show heading.where(level: 4): it => block(above: 0.8em, below: 0.35em)[
  #set text(size: 9.5pt, weight: "bold", fill: rgb("#334155"))
  #it.body
]

#show table: set text(size: 8pt)
#set table(
  stroke: 0.5pt + rgb("#cbd5e1"),
  inset: 5pt,
  fill: (_, y) => if y == 0 { rgb("#f1f5f9") } else if calc.odd(y) { white } else { rgb("#f8fafc") },
)
#show table.cell.where(y: 0): set text(weight: "bold", fill: rgb("#0f172a"))

#let callout(body) = block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: (left: 3pt + rgb("#2563eb")),
  inset: (x: 10pt, y: 8pt),
  radius: 2pt,
  body,
)

#let panel_card(title, metrics, path) = block(
  breakable: false,
  stroke: 0.5pt + rgb("#e2e8f0"),
  radius: 3pt,
  inset: 4pt,
  width: 100%,
)[
  #set text(size: 7.5pt)
  *#title* \
  #text(fill: rgb("#475569"))[#metrics]
  #v(2pt)
  #image(path, width: 100%)
]

= `multitask_v2`: Technical Architecture, Training Pipeline & Evaluation Review

#callout[
  *Scope:* Technical overview of `multitask_v2`: ground-truth generation, adaptive patching, balanced sampling, augmentations, decoupled decoders, losses, metrics, *12* static-LR 3-dataset models in the summary benchmark, and per-dataset Best/Worst panels across *19* evaluated static-LR models.
]

== Problem Formulation & Dataset Overview

One shared backbone with decoupled decoders and heads trains jointly across *three tasks* plus *zero-shot TNBC testing*:

#table(
  columns: (auto, auto, auto, auto, auto, auto),
  align: (left, left, center, center, center, left),
  [Dataset], [Task], [Train Split], [Val Split], [Test Split], [Native Resolution],
  [*GLaS* (`task_id = 0`)], [Gland Segmentation (Binary or 4-Class J-Reg)], [69 imgs (`264` \@ 512px / `792` \@ 256px)], [16 imgs (`64` \@ 512px / `192` \@ 256px)], [*80* imgs], [`522×775` _(6 imgs `430–453×567–589`)_],
  [*MoNuSeg* (`task_id = 1`)], [Nuclear Instance Segmentation + Flow], [30 imgs (`480` \@ 256px)], [7 imgs (`112` \@ 256px)], [*14* imgs], [`1000×1000`],
  [*MoNuSAC* (`task_id = 2`)], [Nuclear Seg + Flow + 4-Class Phenotype], [170 sub-imgs (`1,746` \@ 256px; `480`/epoch)], [39 sub-imgs (`285` \@ 256px)], [*101* `.svs` imgs (25 patients)], [Variable (`<256px` to `>1000px`)],
  [*TNBC* _(Test-Only)_], [Cross-Dataset Nuclear Instance Generalization], [—], [—], [*50* imgs], [`512×512`],
)

#figure(
  image("presentation_assets/diagram_pipeline.png", width: 100%),
  caption: [End-to-end `multitask_v2` pipeline from raw images to sliding-window evaluation.],
)

== Ground-Truth Generation

Full-size images are precomputed into *8 synchronized arrays* before patchification:

+ *RGB Image (`[H, W, 3]`):* Tissue image scaled to `[0, 1]` floating point.
+ *Instance Mask (`[H, W]` or `[4, H, W]`):* Positive integer instance IDs (`1..N`). MoNuSAC stores 4 phenotype channels (`Epithelial`, `Lymphocyte`, `Neutrophil`, `Macrophage`) merged into unified instances plus a 5-class semantic map (`0=background, 1..4=phenotypes`).
+ *Binary Foreground Mask (`[1, H, W]`):* Foreground indicator (`1` inside any object, `0` outside) used for binary segmentation and foreground flow masking.
+ *Per-Instance Boundary Mask (`[1, H, W]`):* 1-pixel object perimeters (any foreground pixel with at least one 4-neighbor having a different instance ID) used when full gland boundaries are enabled.
+ *Cleaved Signed Distance Function (`[1, H, W]`):* Distance to nearest object edge for topology weighting.
  - Cuts a 1-px gap between touching objects so every instance edge sits at `0.0`.
  - *Positive (`> 0`):* distance outside objects into background; *Negative (`< 0`):* distance inside objects toward their centers; *Zero (`0.0`):* on boundaries.
+ *Omnipose Medial-Axis Flow (`[2, H, W]`):* 2D unit-bounded vector field (`Fy`, `Fx` in $[-1, 1]$) pointing inward from boundaries toward each nucleus's medial skeleton, used for flow supervision and instance separation.
+ *3-Class & 4-Class Structural Targets (`[H, W]`):*
  - *3-Class:* `0` = Background, `1` = Interior, `2` = Boundary.
  - *4-Class (J-Reg):* Adds Class `3` = inter-instance gap in narrow crevices via Morphological Bottom-Hat:
    $ "BTH"(M) = "Closing"_k (M) - M, quad "Gap" = ("BTH"(M) > 0) and ("inst" = 0) $
+ *Loss Validity Mask (`[1, H, W]`):* `1.0` on real tissue, `0.0` on reflect-padded borders. All losses normalize over valid pixels only.

=== JCell Target Pixel Distribution (Training Splits)

#table(
  columns: (auto, center, center, center, center, center),
  align: (left, center, center, center, center, center),
  [Dataset (Total Pixels)], [Target Type], [Class 0 (Background)], [Class 1 (Interior)], [Class 2 (Touching)], [Class 3 (Gap)],
  [*GLaS* (`33,519,070`)], [*3-Class*], [`16,742,579` (`49.95%`)], [`16,776,491` (`50.05%`)], [`0` (`0.00%`)], [—],
  [*GLaS* (`33,519,070`)], [*4-Class*], [`16,378,883` (`48.86%`)], [`16,776,491` (`50.05%`)], [`0` (`0.00%`)], [`363,696` (`1.09%`)],
  [*MoNuSeg* (`30,000,000`)], [*3-Class*], [`22,620,496` (`75.40%`)], [`7,247,841` (`24.16%`)], [`131,663` (`0.44%`)], [—],
  [*MoNuSeg* (`30,000,000`)], [*4-Class*], [`21,680,678` (`72.27%`)], [`7,247,841` (`24.16%`)], [`131,663` (`0.44%`)], [`939,818` (`3.13%`)],
  [*MoNuSAC* (`101,142,835`)], [*3-Class*], [`83,442,673` (`82.50%`)], [`17,584,985` (`17.39%`)], [`115,177` (`0.11%`)], [—],
  [*MoNuSAC* (`101,142,835`)], [*4-Class*], [`81,711,991` (`80.79%`)], [`17,584,985` (`17.39%`)], [`115,177` (`0.11%`)], [`1,730,682` (`1.71%`)],
)

_Note: Touching (`0.00–0.44%`) and Gap (`1.09–3.13%`) pixels are rare, which motivates pure FP32 training (no AMP)._

=== Step-by-Step Ground-Truth Pipelines

#figure(image("presentation_assets/gt_pipeline_binary_boundary.png", width: 100%), caption: [GT Pipeline 1: Binary and Per-Instance Boundary Extraction.])
#figure(image("presentation_assets/gt_pipeline_sdf_topology.png", width: 100%), caption: [GT Pipeline 2: Cleaved Signed Distance Function and Topology Weight.])
#figure(image("presentation_assets/gt_pipeline_omnipose_flow.png", width: 100%), caption: [GT Pipeline 3: Omnipose Medial-Axis Eikonal Flow (`[Fy, Fx]`).])
#figure(image("presentation_assets/gt_pipeline_jreg_padding.png", width: 100%), caption: [GT Pipeline 4: 3-Class / 4-Class J-Reg (Bottom-Hat Gap) and Reflect-Padding `loss_mask`.])

== Patchification & Adaptive-Stride Extraction

Full-size precomputed arrays are tiled into `256×256` or `512×512` training/validation patches.

=== Adaptive-Stride Formulation
When no fixed stride is specified, adaptive tiling computes the minimum patch count $N$ needed to cover dimension $L$ with patch size $P$ and spaces start coordinates uniformly across $[0, L - P]$:

$ N = ceil(L / P), quad s_i = "round"((i dot (L - P)) / (N - 1)) quad "for" i in {0, dots, N - 1} $

- *Uniform Overlap:* Places patch starts evenly across the image (e.g., on `522×775` GLaS \@ 256px: `y=[0, 133, 266]`, `x=[0, 173, 346, 519]`).
- *Zero Padding on GLaS 256px:* Minimum GLaS image size is `430×567`, so *100%* of `256×256` GLaS patches (`792` train, `192` val) consist entirely of real tissue.
- *Small MoNuSAC Images (`< 256px`):* Reflect-pads the image and instance mask to $>= 256$, recomputes all ground-truth targets on the padded canvas, and masks out padded border pixels from the loss.

== Dataset Creation, Circular Queues & Augmentations

=== 1. Class-Balanced MoNuSAC Resampling via Circular Queues
MoNuSAC contains 4 nuclear phenotypes (Epithelial, Lymphocyte, Neutrophil, Macrophage) with unequal patch counts. Sampling proceeds as follows:
- *4 Per-Class Pools:* Training patches are indexed into 4 pools (one per phenotype) based on which classes appear in each patch.
- *Circular Shuffle Queues:* Each class maintains a shuffled index queue and a read pointer. At the start of every epoch, `120` patches are drawn sequentially from each class queue (`4 × 120 = 480` patches, `1:1:1:1` class balance), and the 480 indices are randomly interleaved.
- *Queue Wrap-Around:* When a class queue is exhausted, its full pool is reshuffled and its pointer resets to `0`.

=== 2. Spatial + Vector-Preserving Augmentations
Every training sample undergoes spatial and appearance augmentation, transforming images, masks, and 2D flow vectors $(F_y, F_x)$ synchronously:

#table(
  columns: (auto, auto, auto, auto),
  align: (left, left, left, left),
  [Augmentation], [Probability / Parameters], [Applied Targets], [Flow Vector Transform $(F_y, F_x)$],
  [*Horizontal Flip*], [`p=0.5`], [Image, Masks, Flow], [$(F_y, F_x) |-> (F_y, -F_x)$],
  [*Vertical Flip*], [`p=0.5`], [Image, Masks, Flow], [$(F_y, F_x) |-> (-F_y, F_x)$],
  [*Discrete $90 degree$ Rotation*], [`p=0.5` ($90 degree, 180 degree, 270 degree$ CCW)], [Image, Masks, Flow], [$(F_y, F_x) |-> (-F_x, F_y)$ for $90 degree$ CCW (plus $180 degree, 270 degree$)],
  [*Continuous Affine*], [`p=0.45`, $theta in [-15 degree, 15 degree]$, translate `0.08`, scale `[0.85, 1.15]`, shear `±5°` _(falls back if valid pixels `< 64`)_], [Image, Masks, Flow], [$mat(F'_y; F'_x) = mat(cos theta, sin theta; -sin theta, cos theta) mat(F_y; F_x)$],
  [*Elastic Deformation*], [`p=0.25`, $alpha = 20, sigma = 5$], [Image, Masks _(flow-free GLaS only)_], [Skipped when flow vectors are present],
  [*Image-Only Appearance*], [`p=0.80` jitter (`B=0.35, C=0.35, S=0.35, H=0.08`), sharpness (`p=0.25`), autocontrast (`p=0.15`), Gaussian blur (`k=3, p=0.15`), Gaussian noise (`p=0.25, σ ∈ [0.01, 0.03]`)], [Image only], [Unchanged],
)

#figure(image("presentation_assets/augmentation_panel.png", width: 92%), caption: [Individual and combined spatial + vector-preserving training augmentations.])

== Multi-Dataset Batch Sampling & Collation

=== How Images Are Sampled from All Three Datasets per Batch

#figure(image("presentation_assets/diagram_batch_sampling.png", width: 100%), caption: [Independent cyclic dataset pools, wrap-around reshuffling, and boolean task-mask routing.])

#table(
  columns: (auto, center, center, center, center, left, center, left),
  align: (left, center, center, center, center, left, center, left),
  [Pipeline], [GLaS Size], [Cell Size], [Task Ratio], [Batch Size], [Batch Composition], [Forward Passes / Step], [Collation Behavior],
  [*Mixed-Resolution*], [`512×512`], [`256×256`], [`1 : 2 : 2`], [`10`], [`2` GLaS + `4` MoNuSeg + `4` MoNuSAC], [*2* (`gland`, `cell` sub-batches)], [Splits batch by resolution into separate gland and cell tensors],
  [*Uniform `256×256`*], [`256×256`], [`256×256`], [`2 : 1 : 1`], [`16`], [`8` GLaS + `4` MoNuSeg + `4` MoNuSAC], [*1* unified `[16, 3, 256, 256]` pass], [Stacks all 16 patches; fills per-sample flow (`0` for GLaS, `[Fy, Fx]` for cells)],
)

#callout[
  *Shared Normalization Safety:* All encoders use *Group Normalization* (zero BatchNorm layers), so mixing GLaS and nuclear patches in a single unified batch causes no cross-task feature statistics drift.
]

== Model Architectures & Decoupled Heads

All models use *two decoupled decoders and four isolated heads* (`Gland Seg`, `Cell Seg`, `Cell Flow`, `Cell Class`): GLaS samples drive only the gland decoder and gland head; cell samples drive only the cell decoder and cell seg/flow heads; MoNuSAC samples additionally drive the 5-class phenotype head.

#figure(image("presentation_assets/diagram_architecture.png", width: 100%), caption: [Shared encoder(s), decoupled gland/cell decoders, and four task-isolated heads.])

=== Core Building Blocks
+ *Structural Difference & Squeeze-Excitation Block:* Extracts multi-scale LBP + Motif structural difference features (compression ratio $r$) fused with upsampled decoder features and channel-wise Squeeze-and-Excitation gating.
+ *Tri-Modal Attention Fusion Block:* Pools `(image, edge, geometry)` features to target grid sizes, adds positional + modality embeddings, runs joint self-attention on $[T_"img" | T_"edge" | T_"geom"]$, and applies a scaled residual update:
  $ F_"out" = F_"img" + gamma dot "Upsample"("Proj"("MSA"([T_"img" | T_"edge" | T_"geom"])_([:N_"img"]))) $
+ *Architecture Variants, Config Settings & Parameter Counts:*

#table(
  columns: (auto, center, left, left),
  align: (left, center, left, left),
  [Architecture], [Total Params], [Module Breakdown (Params)], [Key Architecture Settings],
  [*`3enc` (`256×256` GLaS)*], [*`13.16M`* (`13,155,268` bin / `13,155,463` j4)], [Image Enc: `865,355` · Edge Enc: `3,345,920` · Geom Enc: `519,552` · Gland Dec: `4,119,448` · Cell Dec: `4,119,448` · 4 Heads: `185,545`], [Channels `[64,128,128,256]`, `gray` SDE, `3×3` bottleneck; Decoders `[256,128,128,64]`, `Full` SDE `r=[16,16,8]`, pooled grid `[[16,16],[16,16],[32,32],[32,32]]`],
  [*`3enc` (`512×512` GLaS)*], [*`16.10M`* (`16,104,583` flow / `16,104,778` j4)], [Same encoders/heads; Gland Dec pos-embeds at `32,32,64,64` add `+2.95M`], [Same as above, with Gland Decoder pooled grid `[[32,32],[32,32],[64,64],[64,64]]`],
  [*`2enc_geom` (`512×512` GLaS)*], [*`10.97M`* (`10,969,735`)], [Image Enc: `865,355` · Geom Enc: `519,552` · Gland Dec: `5,682,584` · Cell Dec: `3,716,504` · 4 Heads: `185,740`], [Image + Geometric encoders only; Gland pooled `[[32,32],[32,32],[64,64],[64,64]]`, Cell pooled `[[16,16],[16,16],[32,32],[32,32]]`],
  [*`2enc_edge` (`512×512` GLaS)*], [*`13.80M`* (`13,796,103`)], [Image Enc: `865,355` · Edge Enc: `3,345,920` · Gland Dec: `5,682,584` · Cell Dec: `3,716,504` · 4 Heads: `185,740`], [Image + EdgeMap encoders only; same decoder pooled grids & SDE settings],
  [*`TransUNet-SDENet` (`L=4` / `L=12`)*], [*`8.10M`* (`L=4`) / *`14.42M`* (`L=12`)], [ResSDENet Enc: `910,539` · TransUNet: `3.23M` (`L=4`) / `9.54M` (`L=12`) · 2 Image Decs: `3.78M` · 4 Heads: `185,545`], [`1/16` bottleneck (`16×16=256` tokens, no pooling), `embed_dim=256, heads=4, mlp_ratio=4.0, dropout=0.1` + `2×` final upsample],
  [*`TransUNet-TriModal` (`L=4` / `L=12`)*], [*`16.50M`* (`L=4`) / *`22.82M`* (`L=12`)], [ResSDENet Enc: `910,539` · TransUNet: `3.23M`/`9.54M` · Edge+Geom: `3.87M` · 2 TriModal Decs: `8.31M` · 4 Heads: `185,545`], [ResSDENet + TransUNet + Edge + Geom -> 2 Tri-Modal Decoders (`pooled=[[16,16],[16,16],[32,32],[32,32]]`) + `2×` upsample],
)

=== Decoder Heads & Loss Assignment per Head

#table(
  columns: (auto, auto, left, left, left),
  align: (left, left, left, left, left),
  [Decoder], [Head], [Shape / Layers], [Supervised Task], [Loss Function Used],
  [*Gland Decoder*], [*Gland Seg Head*], [`64 → 1` ch (`1` conv, `37,057` params) or `64 → 4` ch (`37,252` params)], [GLaS], [*Binary:* `BCE + Dice (+ 0.5 Topo)` | *J4:* `CE + Dice + 0.1 JReg (+ 0.5 Topo)`],
  [*Cell Decoder*], [*Cell Seg Head*], [`64 → 1` ch (`1` conv, `37,057` params) or `64 → 4` ch (`37,252` params)], [MoNuSeg + MoNuSAC], [*Flow mode:* `BCE + Dice` | *J4 mode:* `CE + Dice + 0.1 JReg`],
  [*Cell Decoder*], [*Cell Flow Head*], [`64 → 2` ch + `Tanh` (`1` conv, `37,122` params)], [MoNuSeg + MoNuSAC], [*Flow Loss:* `1.0 L1 + 1.0 Norm + 0.5 Cosine + 0.5 BG` _(disabled in `cell_j4`)_],
  [*Cell Decoder*], [*Cell Class Head*], [`64 → 5` ch (`2` convs, `74,309` params)], [MoNuSAC only], [*`cls_ce_dice`:* Weighted CE (`[0.5,1,1,2.5,2]`, LS `0.05`) + BatchDice | *`cls_jreg`:* CE + `0.1 JReg` + BatchDice],
)

== Training Loss Functions & Combinations

Let $Omega$ denote valid pixels (`loss_mask > 0.5`) with $|Omega| = sum_p m_p$.

=== 1. Component Loss Formulations

- *Masked Binary Cross-Entropy:*
  $ cal(L)_"BCE" = -1 / (|Omega|) sum_(p in Omega) [y_p log sigma(hat(z)_p) + (1 - y_p) log(1 - sigma(hat(z)_p))] $

- *Soft Dice / Batch-Aggregated Foreground Dice:*
  Computed over active classes $c in cal(C)_"active"$ (aggregating over the full batch $(B, H, W)$ and skipping classes absent in the batch):
  $ cal(L)_"Dice" = 1 - 1 / (|cal(C)_"active"|) sum_(c in cal(C)_"active") (2 sum_(p in Omega) hat(p)_(p,c) y_(p,c) + epsilon) / (sum_(p in Omega) hat(p)_(p,c) + sum_(p in Omega) y_(p,c) + epsilon) $

- *SDF-Weighted Topology Loss:*
  Weights soft false negatives $"FN"_p = y_p (1 - hat(p)_p)$ and soft false positives $"FP"_p = hat(p)_p (1 - y_p)$ by proximity to cleaved instance boundaries $|"SDF"_p|$ ($a=3.0, k=1.0, s=2.0, alpha=beta=0.5$):
  $ w_p = 1 + a exp(-k (|"SDF"_p| / s)^2), quad cal(L)_"Topo" = 1 / (|Omega|) sum_(p in Omega) (alpha "FN"_p + beta "FP"_p) w_p $

  #figure(image("presentation_assets/sdf_weight_function.png", width: 88%), caption: [SDF-Weighted Topology Loss weight curve ($a=3.0, k=1.0, s=2.0$).])

- *Pairwise Soft Youden's J-Regularization:*
  Given softmax probabilities $hat(p)_(p,i)$ and one-hot ground truth $y_(p,j)$, let $M_(i,j) = sum_(p in Omega) hat(p)_(p,i) y_(p,j)$ and $N_i = sum_(p in Omega) y_(p,i)$. With $lambda = 0.5$:
  $ cal(L)_"JReg" = sum_(i != j : N_i N_j > 0) -lambda log "clip"(1/2 (M_(i,i) / N_i - M_(i,j) / N_j) + 1/2, epsilon, 1) $
  Combined with Cross-Entropy: $cal(L)_"CE+JReg" = w_"CE" cal(L)_"CE" + w_"J" cal(L)_"JReg"$ ($w_"J" = 0.1$).

- *Medial-Axis Flow Loss:*
  Over valid foreground $Omega_"fg"$ and valid background $Omega_"bg"$ with flow magnitude $||bold(F)_p||_2 = sqrt(F_(y,p)^2 + F_(x,p)^2 + epsilon^2)$:
  $ cal(L)_"Flow" = w_"L1" underbrace(1 / (|Omega_"fg"|) sum_(Omega_"fg") ||hat(bold(F))_p - bold(F)_p||_1, cal(L)_"L1") + w_"norm" underbrace(1 / (|Omega_"fg"|) sum_(Omega_"fg") | ||hat(bold(F))_p||_2 - ||bold(F)_p||_2 |, cal(L)_"norm") + w_"cos" underbrace((sum_(Omega_"fg") ||bold(F)_p||_2 (1 - cos(hat(bold(F))_p, bold(F)_p))) / (sum_(Omega_"fg") ||bold(F)_p||_2), cal(L)_"cos") + w_"bg" underbrace(1 / (|Omega_"bg"|) sum_(Omega_"bg") ||hat(bold(F))_p||_2, cal(L)_"bg") $
  _(Default weights: $w_"L1"=1.0, w_"norm"=1.0, w_"cos"=0.5, w_"bg"=0.5$.)_

=== 2. Multi-Task Loss Composition & Tested Combinations
$ cal(L)_"total" = 1.0 cal(L)_"GLaS" + 1.0 cal(L)_"MoNuSeg" + 1.2 cal(L)_"MoNuSAC" $

#table(
  columns: (auto, auto, left),
  align: (left, left, left),
  [Task Branch], [Tested Variants], [Exact Loss Combination],
  [*Gland Seg Head*], [`glas_bin` vs `glas_bin_topo`], [$cal(L)_"BCE" + cal(L)_"Dice" + w_"topo" cal(L)_"Topo"$ ($w_"topo" in {0.0, 0.5}$)],
  [*Gland Seg Head*], [`glas_j4` vs `glas_j4_topo`], [$cal(L)_"CE" + cal(L)_"Dice" + 0.1 cal(L)_"JReg" + w_"topo" cal(L)_"Topo"$],
  [*Cell Seg + Flow Heads*], [`cell_flow` vs `cell_j4`], [`cell_flow`: $cal(L)_"BCE" + cal(L)_"Dice" + cal(L)_"Flow"$ | `cell_j4`: $cal(L)_"CE" + cal(L)_"Dice" + 0.1 cal(L)_"JReg"$],
  [*Cell Class Head*], [`cls_ce_dice` vs `cls_jreg`], [`cls_ce_dice`: Weighted CE (`[0.5, 1.0, 1.0, 2.5, 2.0]`, $epsilon_"LS"=0.05$) + BatchDice | `cls_jreg`: CE + $0.1 cal(L)_"JReg"$ + BatchDice],
)

== Training & Inference Strategy

- *Pure FP32:* No mixed precision, preventing gradient underflow on rare Gap (Class 3) and Macrophage pixels.
- *Optimizer:* Adam, constant `lr = 1e-4`, `weight_decay = 0.0`, `300` epochs.
- *Best Checkpoint Selection:* Saved at peak validation composite score:
  $ "val_score" = 1/4 ("Dice"_"GLaS" + "Dice"_"MoNuSeg" + "Dice"_"MoNuSAC" + "mDice"_"MoNuSAC-Cls") $
- *Sliding-Window Test Stitching:* Reflect-padded sliding window with *50% overlap* (`512/256` for 512px GLaS; `256/128` for 256px GLaS & Cells), averaging overlapping predictions per pixel.

=== How `flow_cut` Separates Touching Nuclei
`flow_cut` separates touching nuclei from the predicted foreground probability map and normalized 2D flow field $(hat(F)_y, hat(F)_x)$ in five steps:
+ *Threshold & Normalize:* Binarize foreground probabilities (`> 0.5`) and normalize flow vectors to unit length $(hat(f)_y, hat(f)_x)$ wherever $||bold(F)||_2 > 0.02$.
+ *Directional Opposition Cut:* Scan all 4 neighbor pairs (horizontal, vertical, and both diagonals). Whenever two adjacent foreground pixels *point away from each other* along the axis connecting them (e.g., horizontally: $hat(f)_(x,"left") < -m_"opp"$ and $hat(f)_(x,"right") > +m_"opp"$), mark both pixels as a boundary *cut seam*.
+ *Dilate Seam & Extract Cores:* Dilate the cut seam with a $3 times 3$ cross kernel (preventing 8-connected diagonal leakage across cuts), subtract it from the foreground mask, and run 8-connected components to isolate distinct *instance cores*.
+ *Flow-Directed Boundary Reclamation:* Project every unassigned seam/boundary pixel inward along its normalized flow vector for $s in {1, 2, 3}$ steps ($bold(p) + s dot "step" dot hat(bold(f))$) to inherit the target core's ID; assign any remaining foreground seam pixels to the nearest core via Euclidean distance.
+ *Size Filtering:* Discard fragments below the minimum nuclear area threshold and renumber valid instances `1..K`.

== Evaluation Metrics & Exact Formulas

All datasets use the same 5-metric suite:

+ *Dice (F1):*
  $ "Dice"(P, G) = (2 |P sect G|) / (|P| + |G|) $
+ *IoU (Jaccard):*
  $ "IoU"(P, G) = (|P sect G|) / (|P union G|) $
+ *Aggregated Jaccard Index (`AJI`):*
  Matches each GT instance $G_i$ to its highest-IoU prediction $P_(j^*(i))$, with $U$ as unmatched predictions:
  $ "AJI" = (sum_(i=1)^N |G_i sect P_(j^*(i))|) / (sum_(i=1)^N |G_i union P_(j^*(i))| + sum_(k in U) |P_k|) $
+ *Panoptic Quality (`Binary_PQ` at $"IoU" > 0.5$):*
  $ "PQ" = underbrace((|"TP"|) / (|"TP"| + 1/2 |"FP"| + 1/2 |"FN"|), "DQ") times underbrace(1 / (|"TP"|) sum_((g,p) in "TP") "IoU"(g, p), "SQ") = (sum_((g,p) in "TP") "IoU"(g, p)) / (|"TP"| + 1/2 |"FP"| + 1/2 |"FN"|) $
+ *Multi-Class PQ (`Class_PQ` & `Challenge_Class_PQ`):*
  - *`Class_PQ`:* Sums $("TP"_c, "FP"_c, "FN"_c, sum "IoU"_c)$ over all 101 images per class, then averages across the 4 classes.
  - *`Challenge_Class_PQ`:* Computes per-patient $"PQ"_(p,c)$ (ignoring absent pairs, `0` for FP-only), then averages across patients and classes.
  - Reported in *`OFFICIAL` (Ambiguous-Excluded)* and *`RAW` (With Ambiguous)* modes.

== Benchmark Results Across Static-LR 3-Dataset Models

Ranked by *Mean PQ* across the 5 PQ metrics (`GLaS Binary_PQ`, `MoNuSeg Binary_PQ`, `TNBC Binary_PQ`, `MoNuSAC Official Binary_PQ`, `MoNuSAC Official Class_PQ`):

#table(
  columns: (auto, left, center, center, left, left, center, center, center, center, center, center, center, center),
  align: (center, left, center, center, left, left, center, center, center, center, center, center, center, center),
  [Rank], [Model], [Params], [Time], [Setup (GLaS / BS / Ratio / LR)], [Losses (Gland | Cell | Cls)], [ep\*], [Val], [GLaS D / PQ], [MoNuSeg D / PQ], [TNBC D / PQ], [MoNuSAC D / BPQ / CPQ / ChPQ], [Mac / Neu], [MeanPQ],
  [*1*], [`mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive`], [`13.16M`], [`16h 54m`], [`256ad / 16 / 2:1:1 / Static 1e-4`], [`BCE+Dice` | `BCE+Dice+Flow` | `CE+JReg+BDice`], [287], [.737], [*.911 / .626*], [.826 / .628], [*.789 / .601*], [.852 / .701 / .619 / .572], [.433 / .671], [*.6349*],
  [*2*], [`mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr`], [`10.97M`], [`15h 53m`], [`512 / 10 / 1:2:2 / Static 1e-4`], [`CE+Dice+JReg+Topo` | `BCE+Dice+Flow` | `WCE+BDice`], [263], [.761], [.907 / .606], [*.833 / .641*], [.712 / .537], [.855 / *.707* / .623 / .591], [.424 / .666], [*.6230*],
  [*3*], [`mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive`], [`13.16M`], [`16h 44m`], [`256ad / 16 / 2:1:1 / Static 1e-4`], [`BCE+Dice` | `BCE+Dice+Flow` | `WCE+BDice`], [257], [.743], [.910 / .603], [.828 / .628], [.731 / .549], [.848 / .699 / .627 / .589], [.457 / .669], [*.6212*],
  [*4*], [`mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr`], [`16.10M`], [`21h 50m`], [`512 / 10 / 1:2:2 / Static 1e-4`], [`CE+Dice+JReg` | `BCE+Dice+Flow` | `WCE+BDice`], [245], [.762], [.903 / .596], [.833 / .638], [.711 / .525], [.845 / .705 / *.637 / .604*], [*.510* / .644], [*.6200*],
  [*5*], [`mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr`], [`16.10M`], [`21h 59m`], [`512 / 10 / 1:2:2 / Static 1e-4`], [`CE+Dice+JReg+Topo` | `BCE+Dice+Flow` | `CE+JReg+BDice`], [268], [.766], [.909 / .621], [.823 / .619], [.698 / .522], [.850 / .697 / .633 / .597], [.494 / .658], [*.6182*],
  [*6*], [`mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive`], [`8.10M`], [*`5h 19m`*], [`256ad / 16 / 2:1:1 / Static 1e-4`], [`BCE+Dice` | `BCE+Dice+Flow` | `CE+JReg+BDice`], [260], [.734], [.909 / .584], [.829 / .624], [.762 / .568], [.831 / .705 / .607 / .572], [—], [*.6176*],
  [*7*], [`mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr`], [`13.80M`], [`22h 17m`], [`512 / 10 / 1:2:2 / Static 1e-4`], [`CE+Dice+JReg+Topo` | `BCE+Dice+Flow` | `CE+JReg+BDice`], [278], [.781], [.904 / .594], [.831 / .626], [.725 / .527], [.843 / .692 / .617 / .588], [.442 / .656], [*.6113*],
  [*8*], [`mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive`], [`10.97M`], [`15h 58m`], [`512ad / 10 / 1:2:2 / Static 1e-4`], [`CE+Dice+JReg+Topo` | `BCE+Dice+Flow` | `WCE+BDice`], [169], [.764], [.896 / .552], [.833 / .636], [.753 / .549], [.860 / .705 / .614 / .574], [.439 / .618], [*.6113*],
  [*9*], [`mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr`], [`16.10M`], [`21h 58m`], [`512 / 10 / 1:2:2 / Static 1e-4`], [`CE+Dice+JReg` | `BCE+Dice+Flow` | `CE+JReg+BDice`], [162], [.763], [.900 / .573], [.826 / .621], [.726 / .549], [*.861* / .692 / .608 / .584], [.381 / .676], [*.6087*],
  [*10*], [`mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr`], [`10.97M`], [`16h 01m`], [`512 / 10 / 1:2:2 / Static 1e-4`], [`CE+Dice+JReg+Topo` | `BCE+Dice+Flow` | `CE+JReg+BDice`], [162], [.772], [.904 / .585], [.829 / .627], [.678 / .491], [.856 / .701 / .603 / .583], [.412 / .615], [*.6016*],
  [*11*], [`mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive`], [`13.16M`], [`16h 47m`], [`256ad / 16 / 2:1:1 / Static 1e-4`], [`BCE+Dice+Topo` | `BCE+Dice+Flow` | `WCE+BDice`], [145], [.744], [*.912* / .555], [.829 / .625], [.704 / .515], [.853 / .693 / .617 / .595], [.425 / .667], [*.6011*],
  [*12*], [`mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr`], [`16.10M`], [`21h 59m`], [`512 / 10 / 1:2:2 / Static 1e-4`], [`CE+Dice+JReg+Topo` | `CE+Dice+JReg` | `WCE+BDice`], [81], [.755], [.899 / .511], [.818 / .607], [.721 / .524], [.842 / .679 / .540 / .520], [.302 / .507], [*.5722*],
)

=== Key Takeaways
- *Speed:* `3enc 256px` (`~16h 47m`) trains *`~5h` faster* than `3enc 512px` (`~21h 55m`) with higher accuracy (`0.6349` vs `0.6200`); `2enc_geom` saves `~6h`; `TransUNet-SDENet L4` (`8.10M`) finishes in *`5h 19m`*.
- *What Works:* Uniform `256×256` adaptive GLaS (`2:1:1`, `bs=16`, no-topo) ranks *\#1 & \#3* (TNBC `0.789 Dice / 0.601 PQ`, GLaS `0.626 PQ`); *`cell_flow`* drives strong nuclear PQ (`0.619–0.641` MoNuSeg, `0.603–0.637` MoNuSAC Class_PQ); *`2enc_geom`* matches `3enc` at 512px (`0.6230`).
- *What Doesn't:* *`cell_j4`* drops `Class_PQ` to `0.540` (`Macrophage 0.302`); *SDF Topology Loss on `256×256` GLaS* hurts cropped glands (`0.603 → 0.555` PQ); *Macrophage* (`0.38–0.51`) remains the main classification bottleneck.

== Per-Model, Per-Dataset Best & Worst Prediction Panels (19 Evaluated Models)

#callout[Every panel is embedded directly below per model and per dataset (10 Best & 10 Worst for GLaS, TNBC, and MoNuSAC; Top 7 Best & Bottom 7 Worst covering all 14 images for MoNuSeg).]

=== 1. `mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive` (Mean PQ: `0.6349`)

_Summary PQ_ — GLaS: `0.6258` · MoNuSeg: `0.6280` · TNBC: `0.6011` · MoNuSAC Official Binary_PQ: `0.7005` · MoNuSAC Official Class_PQ: `0.6192`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_35", "Dice: 0.9784 | IoU: 0.9576 | AJI: 0.9576 | PQ: 0.9535", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_35_panel.png"),
  panel_card("#2 testA_53", "Dice: 0.9648 | IoU: 0.9320 | AJI: 0.9320 | PQ: 0.9256", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_53_panel.png"),
  panel_card("#3 testA_50", "Dice: 0.9565 | IoU: 0.9166 | AJI: 0.9166 | PQ: 0.9095", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_50_panel.png"),
  panel_card("#4 testB_5", "Dice: 0.9661 | IoU: 0.9345 | AJI: 0.9345 | PQ: 0.9061", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_5_panel.png"),
  panel_card("#5 testA_4", "Dice: 0.9662 | IoU: 0.9346 | AJI: 0.9346 | PQ: 0.8985", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_4_panel.png"),
  panel_card("#6 testA_52", "Dice: 0.9688 | IoU: 0.9395 | AJI: 0.9395 | PQ: 0.8780", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_52_panel.png"),
  panel_card("#7 testA_56", "Dice: 0.9562 | IoU: 0.9160 | AJI: 0.9160 | PQ: 0.8767", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_56_panel.png"),
  panel_card("#8 testA_47", "Dice: 0.9655 | IoU: 0.9334 | AJI: 0.9334 | PQ: 0.8683", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_47_panel.png"),
  panel_card("#9 testA_46", "Dice: 0.9648 | IoU: 0.9319 | AJI: 0.7996 | PQ: 0.8654", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_46_panel.png"),
  panel_card("#10 testA_8", "Dice: 0.9650 | IoU: 0.9323 | AJI: 0.9323 | PQ: 0.8652", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_8_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7796 | IoU: 0.6388 | AJI: 0.0834 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7501 | IoU: 0.6001 | AJI: 0.0982 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.4860 | IoU: 0.3210 | AJI: 0.1972 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testA_1", "Dice: 0.9010 | IoU: 0.8199 | AJI: 0.1047 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_1_panel.png"),
  panel_card("#5 testA_14", "Dice: 0.8753 | IoU: 0.7783 | AJI: 0.3540 | PQ: 0.1141", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_14_panel.png"),
  panel_card("#6 testA_38", "Dice: 0.8376 | IoU: 0.7206 | AJI: 0.7206 | PQ: 0.2413", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_38_panel.png"),
  panel_card("#7 testA_13", "Dice: 0.8873 | IoU: 0.7975 | AJI: 0.2658 | PQ: 0.3323", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_13_panel.png"),
  panel_card("#8 testB_15", "Dice: 0.8204 | IoU: 0.6955 | AJI: 0.2716 | PQ: 0.3345", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_15_panel.png"),
  panel_card("#9 testA_15", "Dice: 0.5416 | IoU: 0.3714 | AJI: 0.3008 | PQ: 0.3355", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_15_panel.png"),
  panel_card("#10 testA_22", "Dice: 0.9146 | IoU: 0.8427 | AJI: 0.3215 | PQ: 0.3563", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_22_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8675 | IoU: 0.7661 | AJI: 0.7039 | PQ: 0.6828", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8456 | IoU: 0.7325 | AJI: 0.6992 | PQ: 0.6783", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-44-2665-01B-06-BS6", "Dice: 0.8313 | IoU: 0.7113 | AJI: 0.6472 | PQ: 0.6752", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#4 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8396 | IoU: 0.7236 | AJI: 0.6881 | PQ: 0.6707", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8383 | IoU: 0.7217 | AJI: 0.6767 | PQ: 0.6557", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8254 | IoU: 0.7027 | AJI: 0.6930 | PQ: 0.6519", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8485 | IoU: 0.7368 | AJI: 0.6859 | PQ: 0.6506", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7699 | IoU: 0.6259 | AJI: 0.5681 | PQ: 0.5335", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.7959 | IoU: 0.6610 | AJI: 0.5706 | PQ: 0.5336", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8046 | IoU: 0.6731 | AJI: 0.5869 | PQ: 0.5739", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-69-7764-01A-01-TS1", "Dice: 0.8065 | IoU: 0.6758 | AJI: 0.6356 | PQ: 0.6046", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8142 | IoU: 0.6867 | AJI: 0.6354 | PQ: 0.6109", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8578 | IoU: 0.7509 | AJI: 0.6685 | PQ: 0.6279", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8247 | IoU: 0.7017 | AJI: 0.6458 | PQ: 0.6428", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_03_03_1", "Dice: 0.8657 | IoU: 0.7632 | AJI: 0.7488 | PQ: 0.7516", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#2 Slide_09_09_1", "Dice: 0.8695 | IoU: 0.7691 | AJI: 0.7381 | PQ: 0.7347", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#3 Slide_01_01_6", "Dice: 0.8494 | IoU: 0.7383 | AJI: 0.7383 | PQ: 0.7302", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_6_panel.png"),
  panel_card("#4 Slide_11_11_1", "Dice: 0.8697 | IoU: 0.7695 | AJI: 0.7303 | PQ: 0.7211", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#5 Slide_04_04_1", "Dice: 0.8817 | IoU: 0.7884 | AJI: 0.7274 | PQ: 0.7123", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#6 Slide_01_01_4", "Dice: 0.8706 | IoU: 0.7708 | AJI: 0.7345 | PQ: 0.7059", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#7 Slide_01_01_2", "Dice: 0.8753 | IoU: 0.7782 | AJI: 0.6649 | PQ: 0.6932", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#8 Slide_11_11_2", "Dice: 0.8178 | IoU: 0.6918 | AJI: 0.6677 | PQ: 0.6819", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_2_panel.png"),
  panel_card("#9 Slide_05_05_3", "Dice: 0.8630 | IoU: 0.7590 | AJI: 0.7282 | PQ: 0.6808", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_05_05_3_panel.png"),
  panel_card("#10 Slide_06_06_1", "Dice: 0.8457 | IoU: 0.7326 | AJI: 0.6450 | PQ: 0.6781", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_1_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.1831 | IoU: 0.1008 | AJI: 0.1008 | PQ: 0.1852", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_06_06_3", "Dice: 0.7497 | IoU: 0.5996 | AJI: 0.4831 | PQ: 0.4151", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#3 Slide_04_04_3", "Dice: 0.7142 | IoU: 0.5554 | AJI: 0.5459 | PQ: 0.4226", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#4 Slide_01_01_5", "Dice: 0.5975 | IoU: 0.4260 | AJI: 0.4260 | PQ: 0.4283", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#5 Slide_04_04_5", "Dice: 0.7584 | IoU: 0.6108 | AJI: 0.6108 | PQ: 0.4434", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#6 Slide_04_04_2", "Dice: 0.7736 | IoU: 0.6308 | AJI: 0.6021 | PQ: 0.4663", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#7 Slide_10_10_4", "Dice: 0.6486 | IoU: 0.4799 | AJI: 0.4799 | PQ: 0.5144", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#8 Slide_06_06_2", "Dice: 0.7459 | IoU: 0.5948 | AJI: 0.4954 | PQ: 0.5146", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_2_panel.png"),
  panel_card("#9 Slide_10_10_2", "Dice: 0.8018 | IoU: 0.6692 | AJI: 0.5654 | PQ: 0.5300", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_2_panel.png"),
  panel_card("#10 Slide_04_04_7", "Dice: 0.7679 | IoU: 0.6232 | AJI: 0.5741 | PQ: 0.5331", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.9271 | IoU: 0.8642 | AJI: 0.8642 | BPQ: 0.8654 | CPQ: 0.8654", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9237 | IoU: 0.8582 | AJI: 0.8582 | BPQ: 0.8551 | CPQ: 0.8551", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9117 | IoU: 0.8378 | AJI: 0.8373 | BPQ: 0.8335 | CPQ: 0.8335", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#4 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9059 | IoU: 0.8280 | AJI: 0.8223 | BPQ: 0.8197 | CPQ: 0.8197", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#5 TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002", "Off Dice: 0.9038 | IoU: 0.8244 | AJI: 0.8167 | BPQ: 0.8119 | CPQ: 0.8189", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#6 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_6", "Off Dice: 0.9344 | IoU: 0.8769 | AJI: 0.8769 | BPQ: 0.8660 | CPQ: 0.8169", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_6_monusac_panel.png"),
  panel_card("#7 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9051 | IoU: 0.8267 | AJI: 0.8230 | BPQ: 0.8142 | CPQ: 0.8142", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#8 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.8901 | IoU: 0.8019 | AJI: 0.8019 | BPQ: 0.8109 | CPQ: 0.8109", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#9 TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_002", "Off Dice: 0.8890 | IoU: 0.8001 | AJI: 0.7937 | BPQ: 0.7924 | CPQ: 0.8089", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_002_monusac_panel.png"),
  panel_card("#10 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.8900 | IoU: 0.8018 | AJI: 0.8018 | BPQ: 0.8028 | CPQ: 0.8028", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8662 | IoU: 0.7640 | AJI: 0.7379 | BPQ: 0.6810 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.5966 | IoU: 0.4251 | AJI: 0.3127 | BPQ: 0.1035 | CPQ: 0.0406", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#3 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5", "Off Dice: 0.9145 | IoU: 0.8425 | AJI: 0.8367 | BPQ: 0.6453 | CPQ: 0.1153", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#4 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.7359 | IoU: 0.5821 | AJI: 0.5431 | BPQ: 0.6360 | CPQ: 0.1361", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#5 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.8552 | IoU: 0.7470 | AJI: 0.4702 | BPQ: 0.4051 | CPQ: 0.1573", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#6 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3", "Off Dice: 0.9040 | IoU: 0.8248 | AJI: 0.6987 | BPQ: 0.4628 | CPQ: 0.1886", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#7 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.4991 | IoU: 0.3325 | AJI: 0.2968 | BPQ: 0.3036 | CPQ: 0.2010", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#8 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6", "Off Dice: 0.8995 | IoU: 0.8173 | AJI: 0.7135 | BPQ: 0.6935 | CPQ: 0.2034", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png"),
  panel_card("#9 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_2", "Off Dice: 0.7932 | IoU: 0.6572 | AJI: 0.6338 | BPQ: 0.5345 | CPQ: 0.2078", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#10 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1", "Off Dice: 0.8688 | IoU: 0.7680 | AJI: 0.6817 | BPQ: 0.6738 | CPQ: 0.2230", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png")
)

=== 2. `mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive` (Mean PQ: `0.6280`)

_Summary PQ_ — GLaS: `0.6230` · MoNuSeg: `0.6356` · TNBC: `0.5430` · MoNuSAC Official Binary_PQ: `0.7033` · MoNuSAC Official Class_PQ: `0.6353`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_51", "Dice: 0.9767 | IoU: 0.9546 | AJI: 0.9546 | PQ: 0.9545", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_51_panel.png"),
  panel_card("#2 testA_16", "Dice: 0.9698 | IoU: 0.9414 | AJI: 0.9414 | PQ: 0.9191", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_16_panel.png"),
  panel_card("#3 testA_52", "Dice: 0.9664 | IoU: 0.9349 | AJI: 0.9349 | PQ: 0.9184", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_52_panel.png"),
  panel_card("#4 testA_35", "Dice: 0.9721 | IoU: 0.9456 | AJI: 0.9456 | PQ: 0.9170", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_35_panel.png"),
  panel_card("#5 testA_30", "Dice: 0.9560 | IoU: 0.9157 | AJI: 0.9157 | PQ: 0.9013", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_30_panel.png"),
  panel_card("#6 testA_39", "Dice: 0.9404 | IoU: 0.8874 | AJI: 0.8874 | PQ: 0.8959", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_39_panel.png"),
  panel_card("#7 testA_4", "Dice: 0.9642 | IoU: 0.9310 | AJI: 0.9310 | PQ: 0.8944", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_4_panel.png"),
  panel_card("#8 testB_5", "Dice: 0.9603 | IoU: 0.9236 | AJI: 0.9236 | PQ: 0.8905", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_5_panel.png"),
  panel_card("#9 testA_58", "Dice: 0.9674 | IoU: 0.9369 | AJI: 0.9044 | PQ: 0.8679", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_58_panel.png"),
  panel_card("#10 testA_31", "Dice: 0.9720 | IoU: 0.9455 | AJI: 0.9455 | PQ: 0.8586", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_31_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7547 | IoU: 0.6060 | AJI: 0.0813 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7625 | IoU: 0.6161 | AJI: 0.1010 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testA_1", "Dice: 0.9215 | IoU: 0.8544 | AJI: 0.1185 | PQ: 0.0575", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_1_panel.png"),
  panel_card("#4 testB_14", "Dice: 0.5838 | IoU: 0.4123 | AJI: 0.3576 | PQ: 0.0994", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_14_panel.png"),
  panel_card("#5 testA_17", "Dice: 0.6943 | IoU: 0.5318 | AJI: 0.3506 | PQ: 0.1687", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_17_panel.png"),
  panel_card("#6 testA_38", "Dice: 0.9066 | IoU: 0.8291 | AJI: 0.8291 | PQ: 0.1872", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_38_panel.png"),
  panel_card("#7 testB_6", "Dice: 0.7717 | IoU: 0.6283 | AJI: 0.3730 | PQ: 0.2140", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_6_panel.png"),
  panel_card("#8 testA_24", "Dice: 0.7604 | IoU: 0.6134 | AJI: 0.3569 | PQ: 0.2203", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_24_panel.png"),
  panel_card("#9 testB_1", "Dice: 0.6798 | IoU: 0.5149 | AJI: 0.2948 | PQ: 0.2243", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_1_panel.png"),
  panel_card("#10 testA_7", "Dice: 0.8471 | IoU: 0.7347 | AJI: 0.3826 | PQ: 0.2421", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_7_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8769 | IoU: 0.7808 | AJI: 0.7126 | PQ: 0.6939", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-44-2665-01B-06-BS6", "Dice: 0.8545 | IoU: 0.7460 | AJI: 0.6746 | PQ: 0.6846", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#3 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8499 | IoU: 0.7389 | AJI: 0.6949 | PQ: 0.6792", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8449 | IoU: 0.7315 | AJI: 0.6888 | PQ: 0.6639", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8433 | IoU: 0.7291 | AJI: 0.6887 | PQ: 0.6633", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8298 | IoU: 0.7091 | AJI: 0.6852 | PQ: 0.6596", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8472 | IoU: 0.7348 | AJI: 0.6795 | PQ: 0.6483", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8066 | IoU: 0.6759 | AJI: 0.5816 | PQ: 0.5502", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#2 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7868 | IoU: 0.6485 | AJI: 0.5758 | PQ: 0.5612", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8116 | IoU: 0.6829 | AJI: 0.5914 | PQ: 0.5817", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8185 | IoU: 0.6928 | AJI: 0.6392 | PQ: 0.6132", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-69-7764-01A-01-TS1", "Dice: 0.8189 | IoU: 0.6933 | AJI: 0.6481 | PQ: 0.6245", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8643 | IoU: 0.7611 | AJI: 0.6603 | PQ: 0.6309", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8278 | IoU: 0.7061 | AJI: 0.6578 | PQ: 0.6432", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_11_11_1", "Dice: 0.8974 | IoU: 0.8138 | AJI: 0.7590 | PQ: 0.7543", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#2 Slide_09_09_1", "Dice: 0.8722 | IoU: 0.7733 | AJI: 0.7424 | PQ: 0.7358", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#3 Slide_01_01_4", "Dice: 0.8488 | IoU: 0.7373 | AJI: 0.7005 | PQ: 0.7037", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#4 Slide_04_04_1", "Dice: 0.8830 | IoU: 0.7906 | AJI: 0.7169 | PQ: 0.7032", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#5 Slide_08_08_1", "Dice: 0.8433 | IoU: 0.7291 | AJI: 0.6587 | PQ: 0.6867", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#6 Slide_01_01_2", "Dice: 0.8904 | IoU: 0.8024 | AJI: 0.6346 | PQ: 0.6811", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#7 Slide_03_03_1", "Dice: 0.7941 | IoU: 0.6586 | AJI: 0.6586 | PQ: 0.6703", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#8 Slide_07_07_2", "Dice: 0.8293 | IoU: 0.7083 | AJI: 0.7038 | PQ: 0.6699", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_07_07_2_panel.png"),
  panel_card("#9 Slide_05_05_3", "Dice: 0.8568 | IoU: 0.7496 | AJI: 0.6993 | PQ: 0.6686", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_05_05_3_panel.png"),
  panel_card("#10 Slide_02_02_3", "Dice: 0.8477 | IoU: 0.7357 | AJI: 0.6882 | PQ: 0.6683", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_10_10_4", "Dice: 0.1065 | IoU: 0.0562 | AJI: 0.0562 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#2 Slide_09_09_6", "Dice: 0.0000 | IoU: 0.0000 | AJI: 0.0000 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#3 Slide_04_04_3", "Dice: 0.4427 | IoU: 0.2842 | AJI: 0.2704 | PQ: 0.1022", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#4 Slide_06_06_3", "Dice: 0.4484 | IoU: 0.2890 | AJI: 0.2683 | PQ: 0.2882", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#5 Slide_01_01_5", "Dice: 0.3777 | IoU: 0.2328 | AJI: 0.2328 | PQ: 0.3153", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#6 Slide_11_11_2", "Dice: 0.5888 | IoU: 0.4172 | AJI: 0.3904 | PQ: 0.3281", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_2_panel.png"),
  panel_card("#7 Slide_04_04_2", "Dice: 0.7185 | IoU: 0.5606 | AJI: 0.5606 | PQ: 0.3876", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#8 Slide_04_04_5", "Dice: 0.5590 | IoU: 0.3879 | AJI: 0.3879 | PQ: 0.3994", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#9 Slide_01_01_6", "Dice: 0.6993 | IoU: 0.5376 | AJI: 0.5376 | PQ: 0.4244", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_6_panel.png"),
  panel_card("#10 Slide_11_11_3", "Dice: 0.7249 | IoU: 0.5684 | AJI: 0.5002 | PQ: 0.4719", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_3_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5", "Off Dice: 0.9522 | IoU: 0.9088 | AJI: 0.9018 | BPQ: 0.9009 | CPQ: 0.9009", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#2 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9231 | IoU: 0.8573 | AJI: 0.8558 | BPQ: 0.8517 | CPQ: 0.8517", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#3 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.9208 | IoU: 0.8533 | AJI: 0.8533 | BPQ: 0.8503 | CPQ: 0.8503", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#4 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9189 | IoU: 0.8500 | AJI: 0.8500 | BPQ: 0.8465 | CPQ: 0.8465", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#5 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9151 | IoU: 0.8434 | AJI: 0.8434 | BPQ: 0.8408 | CPQ: 0.8408", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#6 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.9059 | IoU: 0.8280 | AJI: 0.8280 | BPQ: 0.8272 | CPQ: 0.8272", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#7 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9108 | IoU: 0.8362 | AJI: 0.8324 | BPQ: 0.8158 | CPQ: 0.8158", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#8 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.8950 | IoU: 0.8099 | AJI: 0.8099 | BPQ: 0.8117 | CPQ: 0.8117", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#9 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_1", "Off Dice: 0.8884 | IoU: 0.7992 | AJI: 0.7954 | BPQ: 0.8004 | CPQ: 0.8025", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#10 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.8991 | IoU: 0.8167 | AJI: 0.8154 | BPQ: 0.7992 | CPQ: 0.7992", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8932 | IoU: 0.8071 | AJI: 0.8065 | BPQ: 0.7137 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.3041 | IoU: 0.1793 | AJI: 0.1787 | BPQ: 0.0976 | CPQ: 0.0353", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#3 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.4304 | IoU: 0.2742 | AJI: 0.2742 | BPQ: 0.3356 | CPQ: 0.0672", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#4 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3", "Off Dice: 0.7883 | IoU: 0.6506 | AJI: 0.5425 | BPQ: 0.4097 | CPQ: 0.1313", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#5 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.8289 | IoU: 0.7078 | AJI: 0.6963 | BPQ: 0.6715 | CPQ: 0.1665", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#6 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.4218 | IoU: 0.2673 | AJI: 0.2521 | BPQ: 0.2882 | CPQ: 0.1768", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#7 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1", "Off Dice: 0.8660 | IoU: 0.7637 | AJI: 0.6652 | BPQ: 0.6461 | CPQ: 0.2130", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#8 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_004", "Off Dice: 0.8308 | IoU: 0.7105 | AJI: 0.6800 | BPQ: 0.6401 | CPQ: 0.2327", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#9 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001", "Off Dice: 0.8065 | IoU: 0.6757 | AJI: 0.6701 | BPQ: 0.6195 | CPQ: 0.2436", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001_monusac_panel.png"),
  panel_card("#10 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_1", "Off Dice: 0.8759 | IoU: 0.7791 | AJI: 0.7489 | BPQ: 0.7433 | CPQ: 0.2479", "eval_results/multitask/mt_3enc_glas256_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_1_monusac_panel.png")
)

=== 3. `mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive` (Mean PQ: `0.6231`)

_Summary PQ_ — GLaS: `0.6356` · MoNuSeg: `0.6193` · TNBC: `0.5458` · MoNuSAC Official Binary_PQ: `0.6917` · MoNuSAC Official Class_PQ: `0.6230`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_31", "Dice: 0.9723 | IoU: 0.9460 | AJI: 0.9460 | PQ: 0.9442", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_31_panel.png"),
  panel_card("#2 testA_20", "Dice: 0.9646 | IoU: 0.9317 | AJI: 0.9317 | PQ: 0.9339", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_20_panel.png"),
  panel_card("#3 testA_2", "Dice: 0.9597 | IoU: 0.9224 | AJI: 0.9224 | PQ: 0.9202", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_2_panel.png"),
  panel_card("#4 testA_52", "Dice: 0.9679 | IoU: 0.9378 | AJI: 0.9378 | PQ: 0.9199", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_52_panel.png"),
  panel_card("#5 testA_35", "Dice: 0.9730 | IoU: 0.9474 | AJI: 0.9474 | PQ: 0.9185", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_35_panel.png"),
  panel_card("#6 testB_5", "Dice: 0.9636 | IoU: 0.9298 | AJI: 0.9298 | PQ: 0.9028", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_5_panel.png"),
  panel_card("#7 testA_29", "Dice: 0.9620 | IoU: 0.9268 | AJI: 0.9268 | PQ: 0.8927", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_29_panel.png"),
  panel_card("#8 testA_58", "Dice: 0.9657 | IoU: 0.9337 | AJI: 0.9009 | PQ: 0.8879", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_58_panel.png"),
  panel_card("#9 testA_44", "Dice: 0.9722 | IoU: 0.9458 | AJI: 0.9458 | PQ: 0.8871", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_44_panel.png"),
  panel_card("#10 testA_43", "Dice: 0.9653 | IoU: 0.9329 | AJI: 0.9329 | PQ: 0.8835", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_43_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7602 | IoU: 0.6131 | AJI: 0.0800 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7907 | IoU: 0.6539 | AJI: 0.1208 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.5850 | IoU: 0.4134 | AJI: 0.3579 | PQ: 0.0839", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testA_1", "Dice: 0.9738 | IoU: 0.9489 | AJI: 0.1990 | PQ: 0.1245", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_1_panel.png"),
  panel_card("#5 testA_15", "Dice: 0.5689 | IoU: 0.3976 | AJI: 0.2830 | PQ: 0.1956", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_15_panel.png"),
  panel_card("#6 testA_38", "Dice: 0.7453 | IoU: 0.5940 | AJI: 0.5940 | PQ: 0.2103", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_38_panel.png"),
  panel_card("#7 testB_15", "Dice: 0.8669 | IoU: 0.7650 | AJI: 0.2989 | PQ: 0.2330", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_15_panel.png"),
  panel_card("#8 testB_1", "Dice: 0.6925 | IoU: 0.5296 | AJI: 0.5296 | PQ: 0.2570", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_1_panel.png"),
  panel_card("#9 testA_14", "Dice: 0.8726 | IoU: 0.7740 | AJI: 0.5352 | PQ: 0.2614", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_14_panel.png"),
  panel_card("#10 testA_21", "Dice: 0.8708 | IoU: 0.7712 | AJI: 0.6160 | PQ: 0.2838", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_21_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8721 | IoU: 0.7732 | AJI: 0.6999 | PQ: 0.6821", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8442 | IoU: 0.7304 | AJI: 0.6891 | PQ: 0.6734", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-44-2665-01B-06-BS6", "Dice: 0.8439 | IoU: 0.7299 | AJI: 0.6617 | PQ: 0.6601", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#4 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8408 | IoU: 0.7253 | AJI: 0.6830 | PQ: 0.6518", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8302 | IoU: 0.7097 | AJI: 0.6644 | PQ: 0.6397", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8229 | IoU: 0.6991 | AJI: 0.6435 | PQ: 0.6338", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8383 | IoU: 0.7216 | AJI: 0.6537 | PQ: 0.6261", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7666 | IoU: 0.6215 | AJI: 0.5725 | PQ: 0.5419", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8120 | IoU: 0.6835 | AJI: 0.5925 | PQ: 0.5543", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8003 | IoU: 0.6671 | AJI: 0.5838 | PQ: 0.5704", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8039 | IoU: 0.6721 | AJI: 0.6187 | PQ: 0.5924", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-69-7764-01A-01-TS1", "Dice: 0.7998 | IoU: 0.6664 | AJI: 0.6270 | PQ: 0.6017", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8556 | IoU: 0.7476 | AJI: 0.6514 | PQ: 0.6161", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8222 | IoU: 0.6981 | AJI: 0.6717 | PQ: 0.6255", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_11_11_1", "Dice: 0.8760 | IoU: 0.7794 | AJI: 0.7326 | PQ: 0.7239", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#2 Slide_04_04_1", "Dice: 0.8838 | IoU: 0.7918 | AJI: 0.6979 | PQ: 0.6962", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#3 Slide_01_01_2", "Dice: 0.8883 | IoU: 0.7990 | AJI: 0.6430 | PQ: 0.6930", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#4 Slide_01_01_4", "Dice: 0.8405 | IoU: 0.7249 | AJI: 0.6920 | PQ: 0.6891", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#5 Slide_03_03_1", "Dice: 0.8074 | IoU: 0.6770 | AJI: 0.6633 | PQ: 0.6875", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#6 Slide_09_09_1", "Dice: 0.8558 | IoU: 0.7479 | AJI: 0.7325 | PQ: 0.6847", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#7 Slide_07_07_2", "Dice: 0.8323 | IoU: 0.7127 | AJI: 0.6994 | PQ: 0.6719", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_07_07_2_panel.png"),
  panel_card("#8 Slide_02_02_2", "Dice: 0.8129 | IoU: 0.6848 | AJI: 0.6625 | PQ: 0.6714", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_2_panel.png"),
  panel_card("#9 Slide_08_08_1", "Dice: 0.8316 | IoU: 0.7117 | AJI: 0.6692 | PQ: 0.6691", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#10 Slide_03_03_2", "Dice: 0.8074 | IoU: 0.6770 | AJI: 0.6770 | PQ: 0.6667", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_2_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.3963 | IoU: 0.2471 | AJI: 0.2471 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_04_04_3", "Dice: 0.0279 | IoU: 0.0141 | AJI: 0.0141 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#3 Slide_10_10_4", "Dice: 0.4235 | IoU: 0.2686 | AJI: 0.1671 | PQ: 0.1946", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#4 Slide_04_04_5", "Dice: 0.2984 | IoU: 0.1753 | AJI: 0.1753 | PQ: 0.2096", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#5 Slide_01_01_5", "Dice: 0.4745 | IoU: 0.3110 | AJI: 0.3110 | PQ: 0.2748", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#6 Slide_04_04_2", "Dice: 0.6553 | IoU: 0.4873 | AJI: 0.4873 | PQ: 0.3209", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#7 Slide_06_06_3", "Dice: 0.5772 | IoU: 0.4057 | AJI: 0.3573 | PQ: 0.3432", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#8 Slide_04_04_7", "Dice: 0.6098 | IoU: 0.4387 | AJI: 0.4266 | PQ: 0.3975", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#9 Slide_11_11_2", "Dice: 0.5882 | IoU: 0.4166 | AJI: 0.3982 | PQ: 0.4343", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_2_panel.png"),
  panel_card("#10 Slide_06_06_2", "Dice: 0.7540 | IoU: 0.6051 | AJI: 0.5386 | PQ: 0.4653", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_2_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.9203 | IoU: 0.8524 | AJI: 0.8524 | BPQ: 0.8491 | CPQ: 0.8491", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9151 | IoU: 0.8434 | AJI: 0.8434 | BPQ: 0.8410 | CPQ: 0.8410", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9116 | IoU: 0.8375 | AJI: 0.8316 | BPQ: 0.8300 | CPQ: 0.8300", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#4 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9042 | IoU: 0.8251 | AJI: 0.8246 | BPQ: 0.8202 | CPQ: 0.8202", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#5 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9064 | IoU: 0.8289 | AJI: 0.8246 | BPQ: 0.8146 | CPQ: 0.8146", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#6 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.8917 | IoU: 0.8046 | AJI: 0.8046 | BPQ: 0.8120 | CPQ: 0.8120", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#7 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.8962 | IoU: 0.8120 | AJI: 0.8120 | BPQ: 0.8093 | CPQ: 0.8093", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#8 TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002", "Off Dice: 0.8885 | IoU: 0.7994 | AJI: 0.7933 | BPQ: 0.7552 | CPQ: 0.8061", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#9 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.9001 | IoU: 0.8183 | AJI: 0.8171 | BPQ: 0.8007 | CPQ: 0.8007", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#10 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_005", "Off Dice: 0.8850 | IoU: 0.7937 | AJI: 0.7937 | BPQ: 0.7722 | CPQ: 0.7849", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_005_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.3611 | IoU: 0.2203 | AJI: 0.2111 | BPQ: 0.2120 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#2 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8838 | IoU: 0.7919 | AJI: 0.7910 | BPQ: 0.6894 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.5712 | IoU: 0.3997 | AJI: 0.3288 | BPQ: 0.1538 | CPQ: 0.0813", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#4 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5", "Off Dice: 0.9314 | IoU: 0.8717 | AJI: 0.8662 | BPQ: 0.7757 | CPQ: 0.1166", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#5 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.2857 | IoU: 0.1666 | AJI: 0.1525 | BPQ: 0.2641 | CPQ: 0.1444", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#6 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.8539 | IoU: 0.7450 | AJI: 0.7285 | BPQ: 0.6901 | CPQ: 0.1640", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#7 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_3", "Off Dice: 0.8534 | IoU: 0.7442 | AJI: 0.7442 | BPQ: 0.7450 | CPQ: 0.2036", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#8 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_002", "Off Dice: 0.6636 | IoU: 0.4965 | AJI: 0.4666 | BPQ: 0.6326 | CPQ: 0.2405", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#9 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4", "Off Dice: 0.8281 | IoU: 0.7067 | AJI: 0.7067 | BPQ: 0.7474 | CPQ: 0.2479", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#10 TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004", "Off Dice: 0.8583 | IoU: 0.7517 | AJI: 0.7273 | BPQ: 0.6674 | CPQ: 0.2498", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004_monusac_panel.png")
)

=== 4. `mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr` (Mean PQ: `0.6230`)

_Summary PQ_ — GLaS: `0.6058` · MoNuSeg: `0.6415` · TNBC: `0.5371` · MoNuSAC Official Binary_PQ: `0.7071` · MoNuSAC Official Class_PQ: `0.6233`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_35", "Dice: 0.9733 | IoU: 0.9480 | AJI: 0.9480 | PQ: 0.9432", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_35_panel.png"),
  panel_card("#2 testA_31", "Dice: 0.9708 | IoU: 0.9433 | AJI: 0.9433 | PQ: 0.9395", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_31_panel.png"),
  panel_card("#3 testA_20", "Dice: 0.9639 | IoU: 0.9303 | AJI: 0.9303 | PQ: 0.9315", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_20_panel.png"),
  panel_card("#4 testA_50", "Dice: 0.9540 | IoU: 0.9120 | AJI: 0.9120 | PQ: 0.8989", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_50_panel.png"),
  panel_card("#5 testA_58", "Dice: 0.9687 | IoU: 0.9394 | AJI: 0.9044 | PQ: 0.8896", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_58_panel.png"),
  panel_card("#6 testB_5", "Dice: 0.9592 | IoU: 0.9216 | AJI: 0.9216 | PQ: 0.8879", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_5_panel.png"),
  panel_card("#7 testA_4", "Dice: 0.9590 | IoU: 0.9212 | AJI: 0.9212 | PQ: 0.8815", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_4_panel.png"),
  panel_card("#8 testA_52", "Dice: 0.9641 | IoU: 0.9306 | AJI: 0.8461 | PQ: 0.8612", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_52_panel.png"),
  panel_card("#9 testA_47", "Dice: 0.9509 | IoU: 0.9064 | AJI: 0.5769 | PQ: 0.8499", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_47_panel.png"),
  panel_card("#10 testA_43", "Dice: 0.9663 | IoU: 0.9348 | AJI: 0.8233 | PQ: 0.8485", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_43_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7534 | IoU: 0.6043 | AJI: 0.0844 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7223 | IoU: 0.5653 | AJI: 0.1074 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_1", "Dice: 0.6825 | IoU: 0.5181 | AJI: 0.2484 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_1_panel.png"),
  panel_card("#4 testB_14", "Dice: 0.5927 | IoU: 0.4212 | AJI: 0.3823 | PQ: 0.0571", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_14_panel.png"),
  panel_card("#5 testA_14", "Dice: 0.7824 | IoU: 0.6426 | AJI: 0.2403 | PQ: 0.0949", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_14_panel.png"),
  panel_card("#6 testA_15", "Dice: 0.6190 | IoU: 0.4482 | AJI: 0.3042 | PQ: 0.1119", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_15_panel.png"),
  panel_card("#7 testA_38", "Dice: 0.7594 | IoU: 0.6122 | AJI: 0.6122 | PQ: 0.1837", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_38_panel.png"),
  panel_card("#8 testB_6", "Dice: 0.8548 | IoU: 0.7465 | AJI: 0.4572 | PQ: 0.1933", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_6_panel.png"),
  panel_card("#9 testA_2", "Dice: 0.8412 | IoU: 0.7259 | AJI: 0.6742 | PQ: 0.2691", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_2_panel.png"),
  panel_card("#10 testA_1", "Dice: 0.8850 | IoU: 0.7938 | AJI: 0.2019 | PQ: 0.2744", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_1_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8823 | IoU: 0.7894 | AJI: 0.7286 | PQ: 0.7135", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8515 | IoU: 0.7413 | AJI: 0.7111 | PQ: 0.6940", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8447 | IoU: 0.7312 | AJI: 0.6941 | PQ: 0.6873", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8474 | IoU: 0.7352 | AJI: 0.6917 | PQ: 0.6692", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#5 TCGA-44-2665-01B-06-BS6", "Dice: 0.8421 | IoU: 0.7273 | AJI: 0.6612 | PQ: 0.6689", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#6 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8320 | IoU: 0.7123 | AJI: 0.6550 | PQ: 0.6548", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png"),
  panel_card("#7 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8629 | IoU: 0.7589 | AJI: 0.6696 | PQ: 0.6455", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8074 | IoU: 0.6771 | AJI: 0.5625 | PQ: 0.5511", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#2 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7804 | IoU: 0.6399 | AJI: 0.6030 | PQ: 0.5647", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8098 | IoU: 0.6804 | AJI: 0.6005 | PQ: 0.5922", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-69-7764-01A-01-TS1", "Dice: 0.8101 | IoU: 0.6808 | AJI: 0.6378 | PQ: 0.6247", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8202 | IoU: 0.6952 | AJI: 0.6545 | PQ: 0.6318", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8199 | IoU: 0.6948 | AJI: 0.6728 | PQ: 0.6389", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8476 | IoU: 0.7356 | AJI: 0.6748 | PQ: 0.6440", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8747 | IoU: 0.7773 | AJI: 0.7463 | PQ: 0.7458", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_11_11_1", "Dice: 0.8848 | IoU: 0.7933 | AJI: 0.7492 | PQ: 0.7445", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#3 Slide_04_04_1", "Dice: 0.8872 | IoU: 0.7973 | AJI: 0.7151 | PQ: 0.7169", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#4 Slide_02_02_2", "Dice: 0.8099 | IoU: 0.6806 | AJI: 0.6670 | PQ: 0.7084", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_02_02_2_panel.png"),
  panel_card("#5 Slide_06_06_1", "Dice: 0.8397 | IoU: 0.7237 | AJI: 0.7026 | PQ: 0.6892", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_06_06_1_panel.png"),
  panel_card("#6 Slide_01_01_2", "Dice: 0.8866 | IoU: 0.7962 | AJI: 0.6715 | PQ: 0.6798", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#7 Slide_04_04_8", "Dice: 0.8660 | IoU: 0.7637 | AJI: 0.6703 | PQ: 0.6752", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_8_panel.png"),
  panel_card("#8 Slide_02_02_3", "Dice: 0.8475 | IoU: 0.7353 | AJI: 0.7008 | PQ: 0.6691", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#9 Slide_07_07_2", "Dice: 0.8080 | IoU: 0.6778 | AJI: 0.6555 | PQ: 0.6675", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_07_07_2_panel.png"),
  panel_card("#10 Slide_09_09_5", "Dice: 0.8286 | IoU: 0.7074 | AJI: 0.6839 | PQ: 0.6665", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_5_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_10_10_4", "Dice: 0.0284 | IoU: 0.0144 | AJI: 0.0144 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#2 Slide_09_09_6", "Dice: 0.1840 | IoU: 0.1013 | AJI: 0.0537 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#3 Slide_04_04_5", "Dice: 0.1777 | IoU: 0.0975 | AJI: 0.0975 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#4 Slide_04_04_3", "Dice: 0.0000 | IoU: 0.0000 | AJI: 0.0000 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#5 Slide_04_04_2", "Dice: 0.4000 | IoU: 0.2500 | AJI: 0.2500 | PQ: 0.2009", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#6 Slide_01_01_5", "Dice: 0.3614 | IoU: 0.2206 | AJI: 0.2206 | PQ: 0.2071", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#7 Slide_06_06_3", "Dice: 0.5726 | IoU: 0.4012 | AJI: 0.3476 | PQ: 0.3013", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#8 Slide_03_03_5", "Dice: 0.6194 | IoU: 0.4487 | AJI: 0.4179 | PQ: 0.4369", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_5_panel.png"),
  panel_card("#9 Slide_04_04_7", "Dice: 0.6899 | IoU: 0.5266 | AJI: 0.5154 | PQ: 0.4459", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#10 Slide_01_01_1", "Dice: 0.7340 | IoU: 0.5798 | AJI: 0.5436 | PQ: 0.4706", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_1_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9334 | IoU: 0.8751 | AJI: 0.8751 | BPQ: 0.8737 | CPQ: 0.8737", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_5", "Off Dice: 0.9407 | IoU: 0.8881 | AJI: 0.8879 | BPQ: 0.8553 | CPQ: 0.8537", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#3 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9167 | IoU: 0.8461 | AJI: 0.8461 | BPQ: 0.8440 | CPQ: 0.8440", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#4 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8870 | IoU: 0.7970 | AJI: 0.7693 | BPQ: 0.7581 | CPQ: 0.8258", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#5 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9050 | IoU: 0.8264 | AJI: 0.8207 | BPQ: 0.8182 | CPQ: 0.8182", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#6 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9091 | IoU: 0.8333 | AJI: 0.8296 | BPQ: 0.8157 | CPQ: 0.8157", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#7 TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002", "Off Dice: 0.8932 | IoU: 0.8070 | AJI: 0.8013 | BPQ: 0.7956 | CPQ: 0.8143", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#8 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.9034 | IoU: 0.8239 | AJI: 0.8239 | BPQ: 0.8142 | CPQ: 0.8142", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#9 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.8862 | IoU: 0.7957 | AJI: 0.7957 | BPQ: 0.8018 | CPQ: 0.8018", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#10 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5", "Off Dice: 0.8922 | IoU: 0.8054 | AJI: 0.8054 | BPQ: 0.8035 | CPQ: 0.8008", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2", "Off Dice: 0.8611 | IoU: 0.7561 | AJI: 0.7561 | BPQ: 0.5557 | CPQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#2 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8808 | IoU: 0.7870 | AJI: 0.7865 | BPQ: 0.6856 | CPQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.8589 | IoU: 0.7527 | AJI: 0.1315 | BPQ: 0.1281 | CPQ: 0.0491", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#4 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.7925 | IoU: 0.6562 | AJI: 0.6562 | BPQ: 0.4658 | CPQ: 0.1332", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#5 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8452 | IoU: 0.7319 | AJI: 0.7310 | BPQ: 0.6743 | CPQ: 0.1518", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#6 TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003", "Off Dice: 0.7185 | IoU: 0.5607 | AJI: 0.3918 | BPQ: 0.4371 | CPQ: 0.2063", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#7 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.7374 | IoU: 0.5840 | AJI: 0.5066 | BPQ: 0.6427 | CPQ: 0.2167", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#8 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1", "Off Dice: 0.8592 | IoU: 0.7531 | AJI: 0.6705 | BPQ: 0.6563 | CPQ: 0.2189", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#9 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3", "Off Dice: 0.6811 | IoU: 0.5164 | AJI: 0.4272 | BPQ: 0.3994 | CPQ: 0.2247", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#10 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.5720 | IoU: 0.4005 | AJI: 0.3697 | BPQ: 0.3295 | CPQ: 0.2393", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png")
)

=== 5. `mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive` (Mean PQ: `0.6212`)

_Summary PQ_ — GLaS: `0.6031` · MoNuSeg: `0.6277` · TNBC: `0.5489` · MoNuSAC Official Binary_PQ: `0.6991` · MoNuSAC Official Class_PQ: `0.6271`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_35", "Dice: 0.9758 | IoU: 0.9528 | AJI: 0.9528 | PQ: 0.9222", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_35_panel.png"),
  panel_card("#2 testA_51", "Dice: 0.9587 | IoU: 0.9207 | AJI: 0.9207 | PQ: 0.9212", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_51_panel.png"),
  panel_card("#3 testA_53", "Dice: 0.9623 | IoU: 0.9274 | AJI: 0.9274 | PQ: 0.9170", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_53_panel.png"),
  panel_card("#4 testA_4", "Dice: 0.9649 | IoU: 0.9321 | AJI: 0.9321 | PQ: 0.8974", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_4_panel.png"),
  panel_card("#5 testA_58", "Dice: 0.9632 | IoU: 0.9290 | AJI: 0.8959 | PQ: 0.8811", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_58_panel.png"),
  panel_card("#6 testA_31", "Dice: 0.9742 | IoU: 0.9497 | AJI: 0.9497 | PQ: 0.8629", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_31_panel.png"),
  panel_card("#7 testA_43", "Dice: 0.9688 | IoU: 0.9395 | AJI: 0.8257 | PQ: 0.8456", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_43_panel.png"),
  panel_card("#8 testB_11", "Dice: 0.9769 | IoU: 0.9549 | AJI: 0.9549 | PQ: 0.8403", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_11_panel.png"),
  panel_card("#9 testA_29", "Dice: 0.9608 | IoU: 0.9245 | AJI: 0.9245 | PQ: 0.8384", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_29_panel.png"),
  panel_card("#10 testA_16", "Dice: 0.9695 | IoU: 0.9407 | AJI: 0.9332 | PQ: 0.8189", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_16_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7271 | IoU: 0.5712 | AJI: 0.0727 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_14", "Dice: 0.4907 | IoU: 0.3251 | AJI: 0.1919 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_14_panel.png"),
  panel_card("#3 testB_16", "Dice: 0.7600 | IoU: 0.6129 | AJI: 0.1116 | PQ: 0.0877", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_16_panel.png"),
  panel_card("#4 testB_12", "Dice: 0.8842 | IoU: 0.7925 | AJI: 0.1674 | PQ: 0.1147", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_12_panel.png"),
  panel_card("#5 testB_15", "Dice: 0.8340 | IoU: 0.7152 | AJI: 0.2088 | PQ: 0.1904", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_15_panel.png"),
  panel_card("#6 testA_38", "Dice: 0.8365 | IoU: 0.7190 | AJI: 0.7190 | PQ: 0.2130", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_38_panel.png"),
  panel_card("#7 testA_42", "Dice: 0.8354 | IoU: 0.7174 | AJI: 0.4640 | PQ: 0.2179", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_42_panel.png"),
  panel_card("#8 testA_14", "Dice: 0.8338 | IoU: 0.7149 | AJI: 0.5113 | PQ: 0.2200", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_14_panel.png"),
  panel_card("#9 testB_1", "Dice: 0.6476 | IoU: 0.4789 | AJI: 0.4779 | PQ: 0.2245", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_1_panel.png"),
  panel_card("#10 testA_15", "Dice: 0.5980 | IoU: 0.4265 | AJI: 0.3424 | PQ: 0.2528", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_15_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8733 | IoU: 0.7750 | AJI: 0.7154 | PQ: 0.6906", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-44-2665-01B-06-BS6", "Dice: 0.8472 | IoU: 0.7349 | AJI: 0.6733 | PQ: 0.6817", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#3 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8464 | IoU: 0.7337 | AJI: 0.6967 | PQ: 0.6769", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8450 | IoU: 0.7315 | AJI: 0.6926 | PQ: 0.6744", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#5 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8446 | IoU: 0.7310 | AJI: 0.6765 | PQ: 0.6499", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8260 | IoU: 0.7036 | AJI: 0.6820 | PQ: 0.6481", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#7 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8339 | IoU: 0.7151 | AJI: 0.6747 | PQ: 0.6448", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8013 | IoU: 0.6684 | AJI: 0.5860 | PQ: 0.5415", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#2 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7816 | IoU: 0.6415 | AJI: 0.5948 | PQ: 0.5534", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8048 | IoU: 0.6734 | AJI: 0.5907 | PQ: 0.5750", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8040 | IoU: 0.6722 | AJI: 0.6162 | PQ: 0.5900", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-69-7764-01A-01-TS1", "Dice: 0.8045 | IoU: 0.6729 | AJI: 0.6346 | PQ: 0.6098", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8572 | IoU: 0.7500 | AJI: 0.6611 | PQ: 0.6139", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8214 | IoU: 0.6970 | AJI: 0.6450 | PQ: 0.6370", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8724 | IoU: 0.7736 | AJI: 0.7712 | PQ: 0.7459", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_11_11_1", "Dice: 0.8776 | IoU: 0.7818 | AJI: 0.7452 | PQ: 0.7383", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#3 Slide_08_08_1", "Dice: 0.8441 | IoU: 0.7303 | AJI: 0.7291 | PQ: 0.7246", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#4 Slide_04_04_1", "Dice: 0.8735 | IoU: 0.7754 | AJI: 0.7111 | PQ: 0.7221", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#5 Slide_01_01_4", "Dice: 0.8689 | IoU: 0.7682 | AJI: 0.7467 | PQ: 0.7172", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#6 Slide_02_02_3", "Dice: 0.8334 | IoU: 0.7144 | AJI: 0.7063 | PQ: 0.7055", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#7 Slide_03_03_1", "Dice: 0.8560 | IoU: 0.7483 | AJI: 0.7299 | PQ: 0.6964", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#8 Slide_01_01_2", "Dice: 0.8783 | IoU: 0.7830 | AJI: 0.6688 | PQ: 0.6869", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#9 Slide_07_07_2", "Dice: 0.8317 | IoU: 0.7119 | AJI: 0.7040 | PQ: 0.6765", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_07_07_2_panel.png"),
  panel_card("#10 Slide_03_03_3", "Dice: 0.7632 | IoU: 0.6171 | AJI: 0.6171 | PQ: 0.6722", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_3_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.0722 | IoU: 0.0375 | AJI: 0.0375 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_04_04_2", "Dice: 0.4563 | IoU: 0.2956 | AJI: 0.2956 | PQ: 0.1196", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#3 Slide_10_10_4", "Dice: 0.1812 | IoU: 0.0996 | AJI: 0.0766 | PQ: 0.1243", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#4 Slide_01_01_5", "Dice: 0.3615 | IoU: 0.2207 | AJI: 0.2207 | PQ: 0.2376", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#5 Slide_04_04_5", "Dice: 0.4566 | IoU: 0.2959 | AJI: 0.2959 | PQ: 0.2638", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#6 Slide_04_04_3", "Dice: 0.4942 | IoU: 0.3282 | AJI: 0.3282 | PQ: 0.3309", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#7 Slide_04_04_7", "Dice: 0.5041 | IoU: 0.3370 | AJI: 0.3338 | PQ: 0.3769", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#8 Slide_01_01_6", "Dice: 0.5494 | IoU: 0.3788 | AJI: 0.3788 | PQ: 0.3790", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_6_panel.png"),
  panel_card("#9 Slide_10_10_2", "Dice: 0.7386 | IoU: 0.5856 | AJI: 0.4922 | PQ: 0.3944", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_2_panel.png"),
  panel_card("#10 Slide_06_06_3", "Dice: 0.5914 | IoU: 0.4198 | AJI: 0.3874 | PQ: 0.3999", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5", "Off Dice: 0.9388 | IoU: 0.8847 | AJI: 0.8793 | BPQ: 0.8792 | CPQ: 0.8792", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9326 | IoU: 0.8737 | AJI: 0.8737 | BPQ: 0.8719 | CPQ: 0.8719", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.9255 | IoU: 0.8614 | AJI: 0.8614 | BPQ: 0.8690 | CPQ: 0.8690", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#4 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4", "Off Dice: 0.9216 | IoU: 0.8547 | AJI: 0.8547 | BPQ: 0.8440 | CPQ: 0.8440", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#5 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9149 | IoU: 0.8432 | AJI: 0.8432 | BPQ: 0.8397 | CPQ: 0.8397", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#6 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.9141 | IoU: 0.8417 | AJI: 0.8417 | BPQ: 0.8392 | CPQ: 0.8392", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#7 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1", "Off Dice: 0.9106 | IoU: 0.8358 | AJI: 0.8358 | BPQ: 0.8357 | CPQ: 0.8357", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#8 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9150 | IoU: 0.8434 | AJI: 0.8396 | BPQ: 0.8293 | CPQ: 0.8293", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#9 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9048 | IoU: 0.8262 | AJI: 0.8247 | BPQ: 0.8223 | CPQ: 0.8223", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#10 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8848 | IoU: 0.7933 | AJI: 0.7664 | BPQ: 0.7447 | CPQ: 0.8153", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.3662 | IoU: 0.2241 | AJI: 0.2122 | BPQ: 0.2266 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#2 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8585 | IoU: 0.7521 | AJI: 0.7518 | BPQ: 0.6510 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.4210 | IoU: 0.2666 | AJI: 0.2386 | BPQ: 0.1526 | CPQ: 0.0581", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#4 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.2810 | IoU: 0.1635 | AJI: 0.1494 | BPQ: 0.2406 | CPQ: 0.1153", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#5 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.8484 | IoU: 0.7368 | AJI: 0.7274 | BPQ: 0.7009 | CPQ: 0.1709", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#6 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6", "Off Dice: 0.8259 | IoU: 0.7034 | AJI: 0.6091 | BPQ: 0.6472 | CPQ: 0.1840", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png"),
  panel_card("#7 TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004", "Off Dice: 0.8404 | IoU: 0.7248 | AJI: 0.7012 | BPQ: 0.6257 | CPQ: 0.2489", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#8 TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5", "Off Dice: 0.9253 | IoU: 0.8609 | AJI: 0.8609 | BPQ: 0.8628 | CPQ: 0.2562", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#9 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8439 | IoU: 0.7299 | AJI: 0.7288 | BPQ: 0.7012 | CPQ: 0.2612", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#10 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_2", "Off Dice: 0.9033 | IoU: 0.8237 | AJI: 0.7899 | BPQ: 0.7715 | CPQ: 0.2649", "eval_results/multitask/mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_2_monusac_panel.png")
)

=== 6. `mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr` (Mean PQ: `0.6200`)

_Summary PQ_ — GLaS: `0.5957` · MoNuSeg: `0.6379` · TNBC: `0.5247` · MoNuSAC Official Binary_PQ: `0.7046` · MoNuSAC Official Class_PQ: `0.6371`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_35", "Dice: 0.9774 | IoU: 0.9558 | AJI: 0.9558 | PQ: 0.9506", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_35_panel.png"),
  panel_card("#2 testA_31", "Dice: 0.9663 | IoU: 0.9349 | AJI: 0.9349 | PQ: 0.9322", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_31_panel.png"),
  panel_card("#3 testA_46", "Dice: 0.9634 | IoU: 0.9293 | AJI: 0.9293 | PQ: 0.9145", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_46_panel.png"),
  panel_card("#4 testB_5", "Dice: 0.9635 | IoU: 0.9295 | AJI: 0.9295 | PQ: 0.8922", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_5_panel.png"),
  panel_card("#5 testA_58", "Dice: 0.9658 | IoU: 0.9339 | AJI: 0.8999 | PQ: 0.8909", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_58_panel.png"),
  panel_card("#6 testA_53", "Dice: 0.9508 | IoU: 0.9061 | AJI: 0.9061 | PQ: 0.8883", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_53_panel.png"),
  panel_card("#7 testA_4", "Dice: 0.9598 | IoU: 0.9226 | AJI: 0.9226 | PQ: 0.8757", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_4_panel.png"),
  panel_card("#8 testA_52", "Dice: 0.9664 | IoU: 0.9350 | AJI: 0.8501 | PQ: 0.8656", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_52_panel.png"),
  panel_card("#9 testA_12", "Dice: 0.9582 | IoU: 0.9197 | AJI: 0.9197 | PQ: 0.8598", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_12_panel.png"),
  panel_card("#10 testA_20", "Dice: 0.9657 | IoU: 0.9338 | AJI: 0.9338 | PQ: 0.8510", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_20_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7706 | IoU: 0.6269 | AJI: 0.0857 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7537 | IoU: 0.6048 | AJI: 0.1168 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.5074 | IoU: 0.3400 | AJI: 0.1972 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testB_12", "Dice: 0.8606 | IoU: 0.7553 | AJI: 0.1615 | PQ: 0.1458", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_12_panel.png"),
  panel_card("#5 testB_1", "Dice: 0.6470 | IoU: 0.4782 | AJI: 0.4705 | PQ: 0.2029", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_1_panel.png"),
  panel_card("#6 testA_51", "Dice: 0.8554 | IoU: 0.7474 | AJI: 0.4953 | PQ: 0.2201", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_51_panel.png"),
  panel_card("#7 testA_1", "Dice: 0.7289 | IoU: 0.5734 | AJI: 0.2431 | PQ: 0.2329", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_1_panel.png"),
  panel_card("#8 testA_22", "Dice: 0.8958 | IoU: 0.8113 | AJI: 0.3170 | PQ: 0.2443", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_22_panel.png"),
  panel_card("#9 testA_24", "Dice: 0.8036 | IoU: 0.6717 | AJI: 0.3034 | PQ: 0.2771", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testA_24_panel.png"),
  panel_card("#10 testB_6", "Dice: 0.8566 | IoU: 0.7491 | AJI: 0.4579 | PQ: 0.2804", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/glas/predictions/testB_6_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8765 | IoU: 0.7802 | AJI: 0.7217 | PQ: 0.7049", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-44-2665-01B-06-BS6", "Dice: 0.8596 | IoU: 0.7538 | AJI: 0.6818 | PQ: 0.6877", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#3 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8465 | IoU: 0.7338 | AJI: 0.6954 | PQ: 0.6804", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8444 | IoU: 0.7308 | AJI: 0.6846 | PQ: 0.6763", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8407 | IoU: 0.7252 | AJI: 0.6845 | PQ: 0.6583", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8201 | IoU: 0.6951 | AJI: 0.6551 | PQ: 0.6451", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#7 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8289 | IoU: 0.7078 | AJI: 0.6521 | PQ: 0.6443", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7890 | IoU: 0.6515 | AJI: 0.6063 | PQ: 0.5710", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8032 | IoU: 0.6711 | AJI: 0.5865 | PQ: 0.5802", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8168 | IoU: 0.6904 | AJI: 0.5877 | PQ: 0.5804", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8109 | IoU: 0.6819 | AJI: 0.6239 | PQ: 0.6006", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-69-7764-01A-01-TS1", "Dice: 0.8118 | IoU: 0.6832 | AJI: 0.6450 | PQ: 0.6264", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8629 | IoU: 0.7589 | AJI: 0.6585 | PQ: 0.6331", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8441 | IoU: 0.7302 | AJI: 0.6676 | PQ: 0.6426", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_11_11_1", "Dice: 0.8732 | IoU: 0.7749 | AJI: 0.7311 | PQ: 0.7263", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#2 Slide_03_03_1", "Dice: 0.8080 | IoU: 0.6779 | AJI: 0.6779 | PQ: 0.7185", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#3 Slide_09_09_1", "Dice: 0.8649 | IoU: 0.7619 | AJI: 0.7560 | PQ: 0.7161", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#4 Slide_04_04_1", "Dice: 0.8749 | IoU: 0.7776 | AJI: 0.7085 | PQ: 0.6860", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#5 Slide_07_07_1", "Dice: 0.8307 | IoU: 0.7105 | AJI: 0.7002 | PQ: 0.6764", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_07_07_1_panel.png"),
  panel_card("#6 Slide_08_08_1", "Dice: 0.8296 | IoU: 0.7088 | AJI: 0.6952 | PQ: 0.6719", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#7 Slide_01_01_2", "Dice: 0.8694 | IoU: 0.7690 | AJI: 0.6362 | PQ: 0.6699", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#8 Slide_01_01_4", "Dice: 0.8201 | IoU: 0.6951 | AJI: 0.6872 | PQ: 0.6630", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#9 Slide_02_02_3", "Dice: 0.8352 | IoU: 0.7170 | AJI: 0.6744 | PQ: 0.6531", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#10 Slide_05_05_3", "Dice: 0.8430 | IoU: 0.7286 | AJI: 0.7086 | PQ: 0.6479", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_05_05_3_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_10_10_4", "Dice: 0.0000 | IoU: 0.0000 | AJI: 0.0000 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#2 Slide_09_09_6", "Dice: 0.2124 | IoU: 0.1188 | AJI: 0.0676 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#3 Slide_04_04_5", "Dice: 0.1025 | IoU: 0.0540 | AJI: 0.0540 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#4 Slide_04_04_3", "Dice: 0.0991 | IoU: 0.0522 | AJI: 0.0522 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#5 Slide_04_04_2", "Dice: 0.2865 | IoU: 0.1672 | AJI: 0.1672 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#6 Slide_01_01_5", "Dice: 0.4640 | IoU: 0.3021 | AJI: 0.3021 | PQ: 0.2741", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#7 Slide_06_06_3", "Dice: 0.6294 | IoU: 0.4593 | AJI: 0.4015 | PQ: 0.3636", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#8 Slide_04_04_7", "Dice: 0.6965 | IoU: 0.5343 | AJI: 0.5273 | PQ: 0.4567", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#9 Slide_03_03_5", "Dice: 0.6627 | IoU: 0.4956 | AJI: 0.4838 | PQ: 0.4657", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_5_panel.png"),
  panel_card("#10 Slide_01_01_6", "Dice: 0.7765 | IoU: 0.6346 | AJI: 0.6346 | PQ: 0.4751", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_6_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5", "Off Dice: 0.9453 | IoU: 0.8963 | AJI: 0.8893 | BPQ: 0.8896 | CPQ: 0.8896", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9149 | IoU: 0.8432 | AJI: 0.8432 | BPQ: 0.8404 | CPQ: 0.8404", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.9035 | IoU: 0.8239 | AJI: 0.8239 | BPQ: 0.8270 | CPQ: 0.8270", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#4 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1", "Off Dice: 0.9029 | IoU: 0.8230 | AJI: 0.8230 | BPQ: 0.8251 | CPQ: 0.8251", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#5 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9107 | IoU: 0.8360 | AJI: 0.8320 | BPQ: 0.8192 | CPQ: 0.8192", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#6 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.8988 | IoU: 0.8162 | AJI: 0.8162 | BPQ: 0.8131 | CPQ: 0.8131", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#7 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.8983 | IoU: 0.8154 | AJI: 0.8111 | BPQ: 0.8114 | CPQ: 0.8114", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#8 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_5", "Off Dice: 0.9233 | IoU: 0.8575 | AJI: 0.8573 | BPQ: 0.7793 | CPQ: 0.8105", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#9 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.8975 | IoU: 0.8141 | AJI: 0.8129 | BPQ: 0.7989 | CPQ: 0.7989", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#10 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8818 | IoU: 0.7887 | AJI: 0.7511 | BPQ: 0.7441 | CPQ: 0.7974", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.4439 | IoU: 0.2853 | AJI: 0.2749 | BPQ: 0.2614 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#2 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.6107 | IoU: 0.4395 | AJI: 0.3456 | BPQ: 0.1971 | CPQ: 0.0759", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#3 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.3423 | IoU: 0.2065 | AJI: 0.1897 | BPQ: 0.2746 | CPQ: 0.1553", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#4 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.8394 | IoU: 0.7233 | AJI: 0.7123 | BPQ: 0.6928 | CPQ: 0.1684", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#5 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001", "Off Dice: 0.8095 | IoU: 0.6799 | AJI: 0.5014 | BPQ: 0.5014 | CPQ: 0.1719", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001_monusac_panel.png"),
  panel_card("#6 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8040 | IoU: 0.6722 | AJI: 0.6707 | BPQ: 0.6399 | CPQ: 0.2150", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#7 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1", "Off Dice: 0.8641 | IoU: 0.7607 | AJI: 0.6647 | BPQ: 0.6472 | CPQ: 0.2166", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#8 TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003", "Off Dice: 0.7379 | IoU: 0.5847 | AJI: 0.3788 | BPQ: 0.4884 | CPQ: 0.2423", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#9 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3", "Off Dice: 0.8641 | IoU: 0.7607 | AJI: 0.6377 | BPQ: 0.4414 | CPQ: 0.2428", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#10 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_002", "Off Dice: 0.6645 | IoU: 0.4975 | AJI: 0.4794 | BPQ: 0.6529 | CPQ: 0.2445", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_002_monusac_panel.png")
)

=== 7. `mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr` (Mean PQ: `0.6182`)

_Summary PQ_ — GLaS: `0.6205` · MoNuSeg: `0.6192` · TNBC: `0.5217` · MoNuSAC Official Binary_PQ: `0.6965` · MoNuSAC Official Class_PQ: `0.6331`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_35", "Dice: 0.9789 | IoU: 0.9587 | AJI: 0.9587 | PQ: 0.9518", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_35_panel.png"),
  panel_card("#2 testA_31", "Dice: 0.9691 | IoU: 0.9401 | AJI: 0.9401 | PQ: 0.9376", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_31_panel.png"),
  panel_card("#3 testA_20", "Dice: 0.9640 | IoU: 0.9305 | AJI: 0.9305 | PQ: 0.9315", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_20_panel.png"),
  panel_card("#4 testA_52", "Dice: 0.9693 | IoU: 0.9405 | AJI: 0.9405 | PQ: 0.9222", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_52_panel.png"),
  panel_card("#5 testA_46", "Dice: 0.9664 | IoU: 0.9350 | AJI: 0.9350 | PQ: 0.9016", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_46_panel.png"),
  panel_card("#6 testA_29", "Dice: 0.9646 | IoU: 0.9316 | AJI: 0.9316 | PQ: 0.8920", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_29_panel.png"),
  panel_card("#7 testA_58", "Dice: 0.9675 | IoU: 0.9370 | AJI: 0.9026 | PQ: 0.8908", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_58_panel.png"),
  panel_card("#8 testA_50", "Dice: 0.9583 | IoU: 0.9200 | AJI: 0.9189 | PQ: 0.8790", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_50_panel.png"),
  panel_card("#9 testA_53", "Dice: 0.9480 | IoU: 0.9011 | AJI: 0.9011 | PQ: 0.8744", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_53_panel.png"),
  panel_card("#10 testA_47", "Dice: 0.9659 | IoU: 0.9340 | AJI: 0.9340 | PQ: 0.8711", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_47_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7535 | IoU: 0.6045 | AJI: 0.0836 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7313 | IoU: 0.5764 | AJI: 0.1085 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.5454 | IoU: 0.3750 | AJI: 0.2097 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testA_1", "Dice: 0.8811 | IoU: 0.7875 | AJI: 0.1047 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_1_panel.png"),
  panel_card("#5 testB_1", "Dice: 0.6887 | IoU: 0.5252 | AJI: 0.5244 | PQ: 0.1971", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_1_panel.png"),
  panel_card("#6 testA_15", "Dice: 0.5502 | IoU: 0.3795 | AJI: 0.2843 | PQ: 0.2590", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_15_panel.png"),
  panel_card("#7 testA_24", "Dice: 0.8204 | IoU: 0.6955 | AJI: 0.3166 | PQ: 0.2603", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_24_panel.png"),
  panel_card("#8 testA_22", "Dice: 0.8704 | IoU: 0.7706 | AJI: 0.1667 | PQ: 0.2865", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_22_panel.png"),
  panel_card("#9 testB_2", "Dice: 0.8903 | IoU: 0.8023 | AJI: 0.1868 | PQ: 0.2892", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_2_panel.png"),
  panel_card("#10 testA_38", "Dice: 0.8721 | IoU: 0.7732 | AJI: 0.7732 | PQ: 0.3177", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_38_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8440 | IoU: 0.7301 | AJI: 0.6908 | PQ: 0.6775", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8411 | IoU: 0.7257 | AJI: 0.6820 | PQ: 0.6752", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8652 | IoU: 0.7624 | AJI: 0.6921 | PQ: 0.6751", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#4 TCGA-44-2665-01B-06-BS6", "Dice: 0.8465 | IoU: 0.7338 | AJI: 0.6633 | PQ: 0.6630", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8323 | IoU: 0.7128 | AJI: 0.6620 | PQ: 0.6437", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8210 | IoU: 0.6963 | AJI: 0.6719 | PQ: 0.6381", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8345 | IoU: 0.7160 | AJI: 0.6555 | PQ: 0.6316", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.7927 | IoU: 0.6566 | AJI: 0.5453 | PQ: 0.5179", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#2 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7752 | IoU: 0.6329 | AJI: 0.5777 | PQ: 0.5529", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.7988 | IoU: 0.6651 | AJI: 0.5730 | PQ: 0.5615", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8020 | IoU: 0.6694 | AJI: 0.6036 | PQ: 0.5848", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-69-7764-01A-01-TS1", "Dice: 0.8011 | IoU: 0.6682 | AJI: 0.6194 | PQ: 0.5979", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8574 | IoU: 0.7504 | AJI: 0.6557 | PQ: 0.6224", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8147 | IoU: 0.6874 | AJI: 0.6278 | PQ: 0.6267", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8792 | IoU: 0.7844 | AJI: 0.7492 | PQ: 0.7448", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_11_11_1", "Dice: 0.8701 | IoU: 0.7701 | AJI: 0.7062 | PQ: 0.7012", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#3 Slide_04_04_1", "Dice: 0.8870 | IoU: 0.7969 | AJI: 0.6750 | PQ: 0.6974", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#4 Slide_03_03_1", "Dice: 0.8251 | IoU: 0.7023 | AJI: 0.6932 | PQ: 0.6851", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#5 Slide_01_01_2", "Dice: 0.8821 | IoU: 0.7891 | AJI: 0.6465 | PQ: 0.6792", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#6 Slide_07_07_2", "Dice: 0.8219 | IoU: 0.6976 | AJI: 0.6960 | PQ: 0.6726", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_07_07_2_panel.png"),
  panel_card("#7 Slide_02_02_2", "Dice: 0.8149 | IoU: 0.6876 | AJI: 0.6652 | PQ: 0.6619", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_02_02_2_panel.png"),
  panel_card("#8 Slide_03_03_2", "Dice: 0.8088 | IoU: 0.6790 | AJI: 0.6790 | PQ: 0.6604", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_2_panel.png"),
  panel_card("#9 Slide_01_01_4", "Dice: 0.8103 | IoU: 0.6811 | AJI: 0.6310 | PQ: 0.6530", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#10 Slide_07_07_1", "Dice: 0.8262 | IoU: 0.7038 | AJI: 0.6762 | PQ: 0.6504", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_07_07_1_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_10_10_4", "Dice: 0.0000 | IoU: 0.0000 | AJI: 0.0000 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#2 Slide_09_09_6", "Dice: 0.1489 | IoU: 0.0804 | AJI: 0.0648 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#3 Slide_04_04_5", "Dice: 0.0264 | IoU: 0.0134 | AJI: 0.0134 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#4 Slide_04_04_3", "Dice: 0.0390 | IoU: 0.0199 | AJI: 0.0199 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#5 Slide_04_04_2", "Dice: 0.1472 | IoU: 0.0795 | AJI: 0.0795 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#6 Slide_11_11_2", "Dice: 0.4643 | IoU: 0.3023 | AJI: 0.2795 | PQ: 0.2974", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_2_panel.png"),
  panel_card("#7 Slide_04_04_7", "Dice: 0.4537 | IoU: 0.2934 | AJI: 0.2779 | PQ: 0.3131", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#8 Slide_01_01_5", "Dice: 0.4631 | IoU: 0.3013 | AJI: 0.3013 | PQ: 0.3217", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#9 Slide_06_06_3", "Dice: 0.6867 | IoU: 0.5229 | AJI: 0.4594 | PQ: 0.3919", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#10 Slide_06_06_2", "Dice: 0.7301 | IoU: 0.5749 | AJI: 0.4986 | PQ: 0.4457", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_2_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9141 | IoU: 0.8417 | AJI: 0.8412 | BPQ: 0.8389 | CPQ: 0.8389", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9111 | IoU: 0.8366 | AJI: 0.8366 | BPQ: 0.8331 | CPQ: 0.8331", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.8965 | IoU: 0.8124 | AJI: 0.8124 | BPQ: 0.8201 | CPQ: 0.8201", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#4 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.8940 | IoU: 0.8082 | AJI: 0.8082 | BPQ: 0.8069 | CPQ: 0.8069", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#5 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1", "Off Dice: 0.8948 | IoU: 0.8097 | AJI: 0.8097 | BPQ: 0.8058 | CPQ: 0.8058", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#6 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.8973 | IoU: 0.8138 | AJI: 0.8138 | BPQ: 0.8057 | CPQ: 0.8057", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#7 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.8959 | IoU: 0.8115 | AJI: 0.8103 | BPQ: 0.8011 | CPQ: 0.8011", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#8 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.8940 | IoU: 0.8083 | AJI: 0.7998 | BPQ: 0.7984 | CPQ: 0.7984", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#9 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9051 | IoU: 0.8267 | AJI: 0.7983 | BPQ: 0.7961 | CPQ: 0.7961", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#10 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8824 | IoU: 0.7896 | AJI: 0.7453 | BPQ: 0.7428 | CPQ: 0.7844", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.5280 | IoU: 0.3587 | AJI: 0.3207 | BPQ: 0.1749 | CPQ: 0.0962", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3", "Off Dice: 0.5570 | IoU: 0.3860 | AJI: 0.3860 | BPQ: 0.4847 | CPQ: 0.1052", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#3 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.5330 | IoU: 0.3633 | AJI: 0.3223 | BPQ: 0.2440 | CPQ: 0.1471", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#4 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8744 | IoU: 0.7769 | AJI: 0.7431 | BPQ: 0.5994 | CPQ: 0.1694", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#5 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.8645 | IoU: 0.7613 | AJI: 0.7446 | BPQ: 0.7151 | CPQ: 0.1769", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#6 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.8358 | IoU: 0.7179 | AJI: 0.7130 | BPQ: 0.5823 | CPQ: 0.1807", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#7 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1", "Off Dice: 0.8572 | IoU: 0.7501 | AJI: 0.6443 | BPQ: 0.6330 | CPQ: 0.2118", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#8 TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003", "Off Dice: 0.7324 | IoU: 0.5778 | AJI: 0.5672 | BPQ: 0.4780 | CPQ: 0.2347", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#9 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8457 | IoU: 0.7326 | AJI: 0.7318 | BPQ: 0.6041 | CPQ: 0.2391", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#10 TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_001", "Off Dice: 0.8556 | IoU: 0.7476 | AJI: 0.5472 | BPQ: 0.5153 | CPQ: 0.2433", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_001_monusac_panel.png")
)

=== 8. `mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive` (Mean PQ: `0.6176`)

_Summary PQ_ — GLaS: `0.6060` · MoNuSeg: `0.6244` · TNBC: `0.5531` · MoNuSAC Official Binary_PQ: `0.6982` · MoNuSAC Official Class_PQ: `0.6065`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_31", "Dice: 0.9723 | IoU: 0.9461 | AJI: 0.9461 | PQ: 0.9435", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_31_panel.png"),
  panel_card("#2 testA_35", "Dice: 0.9719 | IoU: 0.9453 | AJI: 0.9453 | PQ: 0.9394", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_35_panel.png"),
  panel_card("#3 testA_2", "Dice: 0.9518 | IoU: 0.9080 | AJI: 0.9080 | PQ: 0.9061", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_2_panel.png"),
  panel_card("#4 testA_50", "Dice: 0.9547 | IoU: 0.9134 | AJI: 0.9134 | PQ: 0.9040", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_50_panel.png"),
  panel_card("#5 testA_30", "Dice: 0.9569 | IoU: 0.9173 | AJI: 0.9173 | PQ: 0.9017", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_30_panel.png"),
  panel_card("#6 testA_4", "Dice: 0.9662 | IoU: 0.9346 | AJI: 0.9346 | PQ: 0.8997", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_4_panel.png"),
  panel_card("#7 testA_16", "Dice: 0.9519 | IoU: 0.9082 | AJI: 0.9082 | PQ: 0.8931", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_16_panel.png"),
  panel_card("#8 testB_5", "Dice: 0.9617 | IoU: 0.9262 | AJI: 0.9262 | PQ: 0.8920", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_5_panel.png"),
  panel_card("#9 testA_44", "Dice: 0.9738 | IoU: 0.9490 | AJI: 0.9490 | PQ: 0.8900", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_44_panel.png"),
  panel_card("#10 testA_52", "Dice: 0.9660 | IoU: 0.9343 | AJI: 0.9343 | PQ: 0.8859", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_52_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7840 | IoU: 0.6448 | AJI: 0.0824 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7979 | IoU: 0.6637 | AJI: 0.1046 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.6272 | IoU: 0.4569 | AJI: 0.3993 | PQ: 0.0840", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testB_12", "Dice: 0.9002 | IoU: 0.8185 | AJI: 0.1721 | PQ: 0.1437", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_12_panel.png"),
  panel_card("#5 testB_6", "Dice: 0.7742 | IoU: 0.6316 | AJI: 0.3648 | PQ: 0.1453", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_6_panel.png"),
  panel_card("#6 testA_38", "Dice: 0.8968 | IoU: 0.8129 | AJI: 0.8129 | PQ: 0.1936", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_38_panel.png"),
  panel_card("#7 testB_1", "Dice: 0.6805 | IoU: 0.5157 | AJI: 0.5157 | PQ: 0.2100", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_1_panel.png"),
  panel_card("#8 testA_15", "Dice: 0.5879 | IoU: 0.4163 | AJI: 0.3507 | PQ: 0.2557", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_15_panel.png"),
  panel_card("#9 testB_15", "Dice: 0.8509 | IoU: 0.7404 | AJI: 0.2800 | PQ: 0.2738", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_15_panel.png"),
  panel_card("#10 testA_1", "Dice: 0.9720 | IoU: 0.9456 | AJI: 0.2076 | PQ: 0.2959", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_1_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8785 | IoU: 0.7834 | AJI: 0.7112 | PQ: 0.6962", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8494 | IoU: 0.7382 | AJI: 0.6927 | PQ: 0.6797", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8432 | IoU: 0.7289 | AJI: 0.6800 | PQ: 0.6685", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#4 TCGA-44-2665-01B-06-BS6", "Dice: 0.8613 | IoU: 0.7564 | AJI: 0.6632 | PQ: 0.6681", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#5 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8439 | IoU: 0.7299 | AJI: 0.6664 | PQ: 0.6527", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#6 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8458 | IoU: 0.7329 | AJI: 0.6576 | PQ: 0.6454", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png"),
  panel_card("#7 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8227 | IoU: 0.6988 | AJI: 0.6800 | PQ: 0.6368", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7737 | IoU: 0.6309 | AJI: 0.5566 | PQ: 0.5380", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8075 | IoU: 0.6772 | AJI: 0.5660 | PQ: 0.5472", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8029 | IoU: 0.6707 | AJI: 0.5651 | PQ: 0.5677", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8075 | IoU: 0.6772 | AJI: 0.6115 | PQ: 0.5919", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-69-7764-01A-01-TS1", "Dice: 0.8053 | IoU: 0.6741 | AJI: 0.6260 | PQ: 0.6055", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8586 | IoU: 0.7522 | AJI: 0.6379 | PQ: 0.6113", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8240 | IoU: 0.7006 | AJI: 0.6400 | PQ: 0.6325", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8836 | IoU: 0.7914 | AJI: 0.7589 | PQ: 0.7636", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_11_11_1", "Dice: 0.8769 | IoU: 0.7808 | AJI: 0.7115 | PQ: 0.7294", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#3 Slide_01_01_6", "Dice: 0.8646 | IoU: 0.7614 | AJI: 0.7614 | PQ: 0.7220", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_6_panel.png"),
  panel_card("#4 Slide_01_01_4", "Dice: 0.8646 | IoU: 0.7615 | AJI: 0.7153 | PQ: 0.6854", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#5 Slide_04_04_1", "Dice: 0.8804 | IoU: 0.7864 | AJI: 0.6864 | PQ: 0.6817", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#6 Slide_03_03_1", "Dice: 0.8288 | IoU: 0.7077 | AJI: 0.6681 | PQ: 0.6773", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#7 Slide_08_08_1", "Dice: 0.8377 | IoU: 0.7208 | AJI: 0.6533 | PQ: 0.6722", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#8 Slide_03_03_3", "Dice: 0.7658 | IoU: 0.6204 | AJI: 0.6204 | PQ: 0.6700", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_3_panel.png"),
  panel_card("#9 Slide_02_02_2", "Dice: 0.8150 | IoU: 0.6878 | AJI: 0.6605 | PQ: 0.6645", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_02_02_2_panel.png"),
  panel_card("#10 Slide_01_01_2", "Dice: 0.8886 | IoU: 0.7995 | AJI: 0.6309 | PQ: 0.6627", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_04_04_3", "Dice: 0.0735 | IoU: 0.0381 | AJI: 0.0381 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#2 Slide_04_04_2", "Dice: 0.3491 | IoU: 0.2115 | AJI: 0.1928 | PQ: 0.1182", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#3 Slide_04_04_5", "Dice: 0.2999 | IoU: 0.1764 | AJI: 0.1764 | PQ: 0.1693", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#4 Slide_10_10_4", "Dice: 0.5071 | IoU: 0.3396 | AJI: 0.2126 | PQ: 0.2166", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#5 Slide_09_09_6", "Dice: 0.5936 | IoU: 0.4221 | AJI: 0.4221 | PQ: 0.2297", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#6 Slide_06_06_3", "Dice: 0.5789 | IoU: 0.4073 | AJI: 0.3741 | PQ: 0.3413", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#7 Slide_01_01_5", "Dice: 0.6230 | IoU: 0.4524 | AJI: 0.4119 | PQ: 0.3479", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#8 Slide_04_04_7", "Dice: 0.5573 | IoU: 0.3863 | AJI: 0.3742 | PQ: 0.3604", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#9 Slide_06_06_2", "Dice: 0.7383 | IoU: 0.5851 | AJI: 0.5095 | PQ: 0.4487", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_2_panel.png"),
  panel_card("#10 Slide_10_10_2", "Dice: 0.7521 | IoU: 0.6026 | AJI: 0.5498 | PQ: 0.4920", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_2_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9175 | IoU: 0.8476 | AJI: 0.8476 | BPQ: 0.8451 | CPQ: 0.8451", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#2 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9139 | IoU: 0.8414 | AJI: 0.8381 | BPQ: 0.8286 | CPQ: 0.8286", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#3 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9087 | IoU: 0.8327 | AJI: 0.8240 | BPQ: 0.8207 | CPQ: 0.8207", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#4 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.9062 | IoU: 0.8286 | AJI: 0.8286 | BPQ: 0.8188 | CPQ: 0.8188", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#5 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5", "Off Dice: 0.9001 | IoU: 0.8183 | AJI: 0.8183 | BPQ: 0.8148 | CPQ: 0.8144", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#6 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.8983 | IoU: 0.8154 | AJI: 0.8154 | BPQ: 0.8122 | CPQ: 0.8122", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#7 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.9039 | IoU: 0.8247 | AJI: 0.8234 | BPQ: 0.8016 | CPQ: 0.8016", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#8 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001", "Off Dice: 0.8984 | IoU: 0.8155 | AJI: 0.7786 | BPQ: 0.7843 | CPQ: 0.7843", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001_monusac_panel.png"),
  panel_card("#9 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7", "Off Dice: 0.9011 | IoU: 0.8201 | AJI: 0.7811 | BPQ: 0.7821 | CPQ: 0.7821", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7_monusac_panel.png"),
  panel_card("#10 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8878 | IoU: 0.7982 | AJI: 0.7419 | BPQ: 0.7412 | CPQ: 0.7782", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4", "Off Dice: 0.8133 | IoU: 0.6853 | AJI: 0.6853 | BPQ: 0.5359 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2", "Off Dice: 0.8170 | IoU: 0.6906 | AJI: 0.6906 | BPQ: 0.5202 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#3 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4", "Off Dice: 0.8888 | IoU: 0.7998 | AJI: 0.7998 | BPQ: 0.7795 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#4 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.3727 | IoU: 0.2290 | AJI: 0.2064 | BPQ: 0.0653 | CPQ: 0.0364", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#5 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8877 | IoU: 0.7981 | AJI: 0.7979 | BPQ: 0.6639 | CPQ: 0.0987", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#6 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2", "Off Dice: 0.8814 | IoU: 0.7880 | AJI: 0.5607 | BPQ: 0.4232 | CPQ: 0.1093", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#7 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8356 | IoU: 0.7177 | AJI: 0.7174 | BPQ: 0.6394 | CPQ: 0.1237", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#8 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.8349 | IoU: 0.7166 | AJI: 0.7166 | BPQ: 0.5246 | CPQ: 0.1808", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#9 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.8936 | IoU: 0.8077 | AJI: 0.6504 | BPQ: 0.6441 | CPQ: 0.1809", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#10 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.5333 | IoU: 0.3636 | AJI: 0.2920 | BPQ: 0.2648 | CPQ: 0.1848", "eval_results/multitask/mt_3enc_glas256_j4_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png")
)

=== 9. `mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive` (Mean PQ: `0.6175`)

_Summary PQ_ — GLaS: `0.5836` · MoNuSeg: `0.6237` · TNBC: `0.5679` · MoNuSAC Official Binary_PQ: `0.7053` · MoNuSAC Official Class_PQ: `0.6071`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_35", "Dice: 0.9766 | IoU: 0.9544 | AJI: 0.9544 | PQ: 0.9231", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_35_panel.png"),
  panel_card("#2 testA_4", "Dice: 0.9668 | IoU: 0.9357 | AJI: 0.9357 | PQ: 0.9100", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_4_panel.png"),
  panel_card("#3 testA_50", "Dice: 0.9642 | IoU: 0.9309 | AJI: 0.9309 | PQ: 0.8881", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_50_panel.png"),
  panel_card("#4 testA_58", "Dice: 0.9621 | IoU: 0.9269 | AJI: 0.8941 | PQ: 0.8679", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_58_panel.png"),
  panel_card("#5 testA_30", "Dice: 0.9636 | IoU: 0.9297 | AJI: 0.8625 | PQ: 0.8463", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_30_panel.png"),
  panel_card("#6 testA_20", "Dice: 0.9618 | IoU: 0.9265 | AJI: 0.9265 | PQ: 0.8463", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_20_panel.png"),
  panel_card("#7 testA_52", "Dice: 0.9688 | IoU: 0.9395 | AJI: 0.8550 | PQ: 0.8273", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_52_panel.png"),
  panel_card("#8 testA_36", "Dice: 0.9601 | IoU: 0.9232 | AJI: 0.9119 | PQ: 0.8183", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_36_panel.png"),
  panel_card("#9 testB_11", "Dice: 0.9575 | IoU: 0.9185 | AJI: 0.9185 | PQ: 0.8157", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_11_panel.png"),
  panel_card("#10 testB_18", "Dice: 0.9646 | IoU: 0.9316 | AJI: 0.6106 | PQ: 0.8122", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_18_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7304 | IoU: 0.5753 | AJI: 0.0694 | PQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.8016 | IoU: 0.6689 | AJI: 0.1035 | PQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testA_1", "Dice: 0.9269 | IoU: 0.8637 | AJI: 0.1061 | PQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_1_panel.png"),
  panel_card("#4 testB_14", "Dice: 0.6400 | IoU: 0.4706 | AJI: 0.3741 | PQ: 0.0602", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_14_panel.png"),
  panel_card("#5 testA_14", "Dice: 0.7599 | IoU: 0.6128 | AJI: 0.3171 | PQ: 0.0930", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_14_panel.png"),
  panel_card("#6 testB_12", "Dice: 0.8331 | IoU: 0.7140 | AJI: 0.1475 | PQ: 0.1155", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_12_panel.png"),
  panel_card("#7 testB_1", "Dice: 0.7074 | IoU: 0.5472 | AJI: 0.3049 | PQ: 0.1487", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_1_panel.png"),
  panel_card("#8 testB_15", "Dice: 0.7456 | IoU: 0.5943 | AJI: 0.1042 | PQ: 0.1694", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_15_panel.png"),
  panel_card("#9 testA_38", "Dice: 0.8041 | IoU: 0.6724 | AJI: 0.6724 | PQ: 0.2143", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_38_panel.png"),
  panel_card("#10 testA_13", "Dice: 0.9193 | IoU: 0.8506 | AJI: 0.2657 | PQ: 0.2438", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_13_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8700 | IoU: 0.7699 | AJI: 0.7103 | PQ: 0.6864", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8483 | IoU: 0.7366 | AJI: 0.6979 | PQ: 0.6811", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-44-2665-01B-06-BS6", "Dice: 0.8483 | IoU: 0.7366 | AJI: 0.6682 | PQ: 0.6628", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#4 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8410 | IoU: 0.7256 | AJI: 0.6767 | PQ: 0.6585", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8404 | IoU: 0.7248 | AJI: 0.6772 | PQ: 0.6571", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8283 | IoU: 0.7069 | AJI: 0.6491 | PQ: 0.6404", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8376 | IoU: 0.7205 | AJI: 0.6514 | PQ: 0.6317", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7745 | IoU: 0.6319 | AJI: 0.5804 | PQ: 0.5454", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8080 | IoU: 0.6778 | AJI: 0.6009 | PQ: 0.5698", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8217 | IoU: 0.6974 | AJI: 0.5939 | PQ: 0.5739", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#4 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.7991 | IoU: 0.6654 | AJI: 0.6506 | PQ: 0.5983", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#5 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8128 | IoU: 0.6847 | AJI: 0.6230 | PQ: 0.6025", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8599 | IoU: 0.7542 | AJI: 0.6383 | PQ: 0.6081", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-69-7764-01A-01-TS1", "Dice: 0.8104 | IoU: 0.6813 | AJI: 0.6347 | PQ: 0.6158", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8672 | IoU: 0.7656 | AJI: 0.7348 | PQ: 0.7303", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_11_11_1", "Dice: 0.8762 | IoU: 0.7797 | AJI: 0.7244 | PQ: 0.7173", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#3 Slide_09_09_5", "Dice: 0.8319 | IoU: 0.7122 | AJI: 0.7120 | PQ: 0.7079", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_5_panel.png"),
  panel_card("#4 Slide_03_03_2", "Dice: 0.8348 | IoU: 0.7165 | AJI: 0.7165 | PQ: 0.6945", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_2_panel.png"),
  panel_card("#5 Slide_04_04_1", "Dice: 0.8750 | IoU: 0.7778 | AJI: 0.7049 | PQ: 0.6895", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#6 Slide_01_01_2", "Dice: 0.8806 | IoU: 0.7866 | AJI: 0.6271 | PQ: 0.6755", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#7 Slide_02_02_3", "Dice: 0.8310 | IoU: 0.7108 | AJI: 0.6940 | PQ: 0.6750", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#8 Slide_01_01_4", "Dice: 0.8359 | IoU: 0.7181 | AJI: 0.6450 | PQ: 0.6699", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#9 Slide_03_03_1", "Dice: 0.8130 | IoU: 0.6849 | AJI: 0.6553 | PQ: 0.6588", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#10 Slide_11_11_2", "Dice: 0.7970 | IoU: 0.6625 | AJI: 0.6373 | PQ: 0.6550", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_2_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.0000 | IoU: 0.0000 | AJI: 0.0000 | PQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_04_04_3", "Dice: 0.4262 | IoU: 0.2708 | AJI: 0.2708 | PQ: 0.2396", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#3 Slide_04_04_2", "Dice: 0.6676 | IoU: 0.5010 | AJI: 0.4832 | PQ: 0.3883", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#4 Slide_06_06_3", "Dice: 0.6741 | IoU: 0.5085 | AJI: 0.4592 | PQ: 0.4034", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#5 Slide_01_01_6", "Dice: 0.5122 | IoU: 0.3442 | AJI: 0.3442 | PQ: 0.4253", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_6_panel.png"),
  panel_card("#6 Slide_06_06_2", "Dice: 0.7203 | IoU: 0.5629 | AJI: 0.4853 | PQ: 0.4327", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_2_panel.png"),
  panel_card("#7 Slide_04_04_7", "Dice: 0.7210 | IoU: 0.5638 | AJI: 0.5378 | PQ: 0.4499", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#8 Slide_01_01_5", "Dice: 0.7615 | IoU: 0.6149 | AJI: 0.5484 | PQ: 0.4553", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#9 Slide_04_04_6", "Dice: 0.6877 | IoU: 0.5240 | AJI: 0.5193 | PQ: 0.4689", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_6_panel.png"),
  panel_card("#10 Slide_10_10_2", "Dice: 0.7098 | IoU: 0.5501 | AJI: 0.5189 | PQ: 0.5161", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_2_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9172 | IoU: 0.8471 | AJI: 0.8471 | BPQ: 0.8414 | CPQ: 0.8414", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#2 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4", "Off Dice: 0.9157 | IoU: 0.8445 | AJI: 0.8445 | BPQ: 0.8353 | CPQ: 0.8353", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9157 | IoU: 0.8445 | AJI: 0.8412 | BPQ: 0.8300 | CPQ: 0.8300", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#4 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.9082 | IoU: 0.8318 | AJI: 0.8318 | BPQ: 0.8245 | CPQ: 0.8245", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#5 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.8914 | IoU: 0.8040 | AJI: 0.8040 | BPQ: 0.8060 | CPQ: 0.8060", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#6 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.8991 | IoU: 0.8167 | AJI: 0.8159 | BPQ: 0.8060 | CPQ: 0.8060", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#7 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.8914 | IoU: 0.8041 | AJI: 0.8041 | BPQ: 0.8038 | CPQ: 0.8038", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#8 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8821 | IoU: 0.7891 | AJI: 0.7429 | BPQ: 0.7371 | CPQ: 0.7997", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#9 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001", "Off Dice: 0.9008 | IoU: 0.8196 | AJI: 0.7805 | BPQ: 0.7912 | CPQ: 0.7912", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001_monusac_panel.png"),
  panel_card("#10 TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001", "Off Dice: 0.9005 | IoU: 0.8189 | AJI: 0.7641 | BPQ: 0.7928 | CPQ: 0.7874", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4", "Off Dice: 0.6680 | IoU: 0.5015 | AJI: 0.5015 | BPQ: 0.3864 | CPQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2", "Off Dice: 0.7805 | IoU: 0.6400 | AJI: 0.6400 | BPQ: 0.4795 | CPQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#3 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.3889 | IoU: 0.2414 | AJI: 0.2325 | BPQ: 0.2710 | CPQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#4 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.8421 | IoU: 0.7273 | AJI: 0.7273 | BPQ: 0.7310 | CPQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#5 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.3689 | IoU: 0.2262 | AJI: 0.1765 | BPQ: 0.0528 | CPQ: 0.0239", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#6 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.3667 | IoU: 0.2245 | AJI: 0.1939 | BPQ: 0.2260 | CPQ: 0.1018", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#7 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2", "Off Dice: 0.8657 | IoU: 0.7632 | AJI: 0.7632 | BPQ: 0.6428 | CPQ: 0.1078", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#8 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_2", "Off Dice: 0.6630 | IoU: 0.4959 | AJI: 0.4787 | BPQ: 0.2444 | CPQ: 0.1120", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#9 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3", "Off Dice: 0.6540 | IoU: 0.4859 | AJI: 0.4013 | BPQ: 0.2287 | CPQ: 0.1144", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#10 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8785 | IoU: 0.7833 | AJI: 0.7824 | BPQ: 0.7311 | CPQ: 0.1249", "eval_results/multitask/mt_sdenet_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png")
)

=== 10. `mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive` (Mean PQ: `0.6124`)

_Summary PQ_ — GLaS: `0.5848` · MoNuSeg: `0.6271` · TNBC: `0.5369` · MoNuSAC Official Binary_PQ: `0.7023` · MoNuSAC Official Class_PQ: `0.6109`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_31", "Dice: 0.9738 | IoU: 0.9489 | AJI: 0.9489 | PQ: 0.9477", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_31_panel.png"),
  panel_card("#2 testA_16", "Dice: 0.9723 | IoU: 0.9460 | AJI: 0.9460 | PQ: 0.9247", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_16_panel.png"),
  panel_card("#3 testB_18", "Dice: 0.9692 | IoU: 0.9403 | AJI: 0.9403 | PQ: 0.9194", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_18_panel.png"),
  panel_card("#4 testA_50", "Dice: 0.9571 | IoU: 0.9177 | AJI: 0.9177 | PQ: 0.9076", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_50_panel.png"),
  panel_card("#5 testA_58", "Dice: 0.9682 | IoU: 0.9383 | AJI: 0.9046 | PQ: 0.8918", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_58_panel.png"),
  panel_card("#6 testB_3", "Dice: 0.9814 | IoU: 0.9634 | AJI: 0.9634 | PQ: 0.8771", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_3_panel.png"),
  panel_card("#7 testA_56", "Dice: 0.9595 | IoU: 0.9221 | AJI: 0.9221 | PQ: 0.8556", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_56_panel.png"),
  panel_card("#8 testA_20", "Dice: 0.9655 | IoU: 0.9333 | AJI: 0.9333 | PQ: 0.8508", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_20_panel.png"),
  panel_card("#9 testA_46", "Dice: 0.9650 | IoU: 0.9324 | AJI: 0.7979 | PQ: 0.8467", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_46_panel.png"),
  panel_card("#10 testA_36", "Dice: 0.9632 | IoU: 0.9291 | AJI: 0.9291 | PQ: 0.8444", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_36_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7805 | IoU: 0.6401 | AJI: 0.0737 | PQ: 0.0000", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7559 | IoU: 0.6076 | AJI: 0.1012 | PQ: 0.0000", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.5848 | IoU: 0.4132 | AJI: 0.3182 | PQ: 0.0000", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testA_1", "Dice: 0.9717 | IoU: 0.9450 | AJI: 0.1061 | PQ: 0.1011", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_1_panel.png"),
  panel_card("#5 testB_2", "Dice: 0.9246 | IoU: 0.8598 | AJI: 0.2878 | PQ: 0.1817", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_2_panel.png"),
  panel_card("#6 testB_15", "Dice: 0.8257 | IoU: 0.7032 | AJI: 0.2144 | PQ: 0.1869", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_15_panel.png"),
  panel_card("#7 testB_12", "Dice: 0.8864 | IoU: 0.7959 | AJI: 0.1643 | PQ: 0.2258", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_12_panel.png"),
  panel_card("#8 testA_38", "Dice: 0.9369 | IoU: 0.8813 | AJI: 0.8813 | PQ: 0.2406", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_38_panel.png"),
  panel_card("#9 testB_1", "Dice: 0.7185 | IoU: 0.5607 | AJI: 0.5594 | PQ: 0.2453", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_1_panel.png"),
  panel_card("#10 testA_24", "Dice: 0.8054 | IoU: 0.6742 | AJI: 0.3747 | PQ: 0.2467", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_24_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8781 | IoU: 0.7827 | AJI: 0.7195 | PQ: 0.6996", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8451 | IoU: 0.7317 | AJI: 0.6990 | PQ: 0.6854", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-44-2665-01B-06-BS6", "Dice: 0.8574 | IoU: 0.7504 | AJI: 0.6725 | PQ: 0.6776", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#4 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8412 | IoU: 0.7260 | AJI: 0.6766 | PQ: 0.6591", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8399 | IoU: 0.7239 | AJI: 0.6836 | PQ: 0.6569", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8124 | IoU: 0.6840 | AJI: 0.6137 | PQ: 0.6448", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png"),
  panel_card("#7 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8240 | IoU: 0.7007 | AJI: 0.6761 | PQ: 0.6304", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7633 | IoU: 0.6172 | AJI: 0.5652 | PQ: 0.5342", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8060 | IoU: 0.6750 | AJI: 0.5724 | PQ: 0.5605", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.7993 | IoU: 0.6658 | AJI: 0.5880 | PQ: 0.5657", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8118 | IoU: 0.6832 | AJI: 0.6207 | PQ: 0.6011", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-69-7764-01A-01-TS1", "Dice: 0.8072 | IoU: 0.6768 | AJI: 0.6342 | PQ: 0.6104", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8608 | IoU: 0.7556 | AJI: 0.6505 | PQ: 0.6241", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8408 | IoU: 0.7253 | AJI: 0.6593 | PQ: 0.6287", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8761 | IoU: 0.7795 | AJI: 0.7791 | PQ: 0.7646", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_11_11_1", "Dice: 0.8734 | IoU: 0.7753 | AJI: 0.7258 | PQ: 0.7061", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#3 Slide_01_01_2", "Dice: 0.8783 | IoU: 0.7830 | AJI: 0.6406 | PQ: 0.6894", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#4 Slide_04_04_1", "Dice: 0.8604 | IoU: 0.7550 | AJI: 0.6827 | PQ: 0.6599", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#5 Slide_01_01_4", "Dice: 0.8262 | IoU: 0.7038 | AJI: 0.6779 | PQ: 0.6595", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#6 Slide_01_01_3", "Dice: 0.6581 | IoU: 0.4904 | AJI: 0.4904 | PQ: 0.6564", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_3_panel.png"),
  panel_card("#7 Slide_04_04_5", "Dice: 0.7645 | IoU: 0.6188 | AJI: 0.6188 | PQ: 0.6526", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#8 Slide_08_08_1", "Dice: 0.8288 | IoU: 0.7077 | AJI: 0.6646 | PQ: 0.6513", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#9 Slide_02_02_3", "Dice: 0.8219 | IoU: 0.6976 | AJI: 0.6477 | PQ: 0.6506", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#10 Slide_07_07_1", "Dice: 0.8114 | IoU: 0.6826 | AJI: 0.6514 | PQ: 0.6444", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_07_07_1_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.0896 | IoU: 0.0469 | AJI: 0.0307 | PQ: 0.0000", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_04_04_2", "Dice: 0.2353 | IoU: 0.1334 | AJI: 0.1334 | PQ: 0.1057", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#3 Slide_04_04_7", "Dice: 0.4948 | IoU: 0.3287 | AJI: 0.3259 | PQ: 0.3099", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#4 Slide_01_01_5", "Dice: 0.4638 | IoU: 0.3019 | AJI: 0.3019 | PQ: 0.3221", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#5 Slide_04_04_3", "Dice: 0.5133 | IoU: 0.3452 | AJI: 0.3452 | PQ: 0.3642", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#6 Slide_06_06_3", "Dice: 0.6033 | IoU: 0.4320 | AJI: 0.3951 | PQ: 0.3708", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#7 Slide_10_10_4", "Dice: 0.5551 | IoU: 0.3842 | AJI: 0.3842 | PQ: 0.4014", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#8 Slide_02_02_1", "Dice: 0.7264 | IoU: 0.5704 | AJI: 0.5154 | PQ: 0.4391", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_02_02_1_panel.png"),
  panel_card("#9 Slide_11_11_2", "Dice: 0.6262 | IoU: 0.4558 | AJI: 0.4422 | PQ: 0.4397", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_2_panel.png"),
  panel_card("#10 Slide_03_03_4", "Dice: 0.5195 | IoU: 0.3509 | AJI: 0.3509 | PQ: 0.4434", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_4_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9240 | IoU: 0.8587 | AJI: 0.8571 | BPQ: 0.8643 | CPQ: 0.8643", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#2 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5", "Off Dice: 0.8897 | IoU: 0.8014 | AJI: 0.8014 | BPQ: 0.8050 | CPQ: 0.8195", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#3 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9115 | IoU: 0.8373 | AJI: 0.8339 | BPQ: 0.8148 | CPQ: 0.8148", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#4 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.9045 | IoU: 0.8257 | AJI: 0.8246 | BPQ: 0.8134 | CPQ: 0.8134", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#5 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8826 | IoU: 0.7899 | AJI: 0.7751 | BPQ: 0.7573 | CPQ: 0.8024", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#6 TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001", "Off Dice: 0.9040 | IoU: 0.8249 | AJI: 0.8201 | BPQ: 0.8042 | CPQ: 0.7982", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001_monusac_panel.png"),
  panel_card("#7 TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002", "Off Dice: 0.8967 | IoU: 0.8128 | AJI: 0.8064 | BPQ: 0.7646 | CPQ: 0.7957", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#8 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001", "Off Dice: 0.9002 | IoU: 0.8186 | AJI: 0.7783 | BPQ: 0.7949 | CPQ: 0.7949", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001_monusac_panel.png"),
  panel_card("#9 TCGA-A2-A0ES-01Z-00-DX1_TCGA-A2-A0ES-01Z-00-DX1_003", "Off Dice: 0.8769 | IoU: 0.7808 | AJI: 0.7808 | BPQ: 0.7898 | CPQ: 0.7898", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-A2-A0ES-01Z-00-DX1_TCGA-A2-A0ES-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#10 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7", "Off Dice: 0.8999 | IoU: 0.8179 | AJI: 0.7824 | BPQ: 0.7769 | CPQ: 0.7769", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2", "Off Dice: 0.8193 | IoU: 0.6939 | AJI: 0.6939 | BPQ: 0.5181 | CPQ: 0.0000", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_4", "Off Dice: 0.6350 | IoU: 0.4652 | AJI: 0.4652 | BPQ: 0.4767 | CPQ: 0.0000", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.8816 | IoU: 0.7883 | AJI: 0.7883 | BPQ: 0.7935 | CPQ: 0.0000", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#4 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.9005 | IoU: 0.8190 | AJI: 0.8190 | BPQ: 0.7264 | CPQ: 0.0702", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#5 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.6791 | IoU: 0.5141 | AJI: 0.2867 | BPQ: 0.1883 | CPQ: 0.0972", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#6 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_3", "Off Dice: 0.6783 | IoU: 0.5132 | AJI: 0.4696 | BPQ: 0.5012 | CPQ: 0.1007", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#7 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.3696 | IoU: 0.2267 | AJI: 0.2055 | BPQ: 0.2859 | CPQ: 0.1405", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#8 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4", "Off Dice: 0.9273 | IoU: 0.8644 | AJI: 0.8644 | BPQ: 0.8528 | CPQ: 0.1578", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#9 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5", "Off Dice: 0.9285 | IoU: 0.8666 | AJI: 0.8611 | BPQ: 0.8610 | CPQ: 0.1682", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#10 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8302 | IoU: 0.7097 | AJI: 0.7097 | BPQ: 0.6359 | CPQ: 0.1693", "eval_results/multitask/mt_trimodal_transunet_l4_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png")
)

=== 11. `mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr` (Mean PQ: `0.6113`)

_Summary PQ_ — GLaS: `0.5939` · MoNuSeg: `0.6262` · TNBC: `0.5271` · MoNuSAC Official Binary_PQ: `0.6921` · MoNuSAC Official Class_PQ: `0.6173`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_20", "Dice: 0.9659 | IoU: 0.9340 | AJI: 0.9340 | PQ: 0.9367", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_20_panel.png"),
  panel_card("#2 testA_46", "Dice: 0.9648 | IoU: 0.9319 | AJI: 0.9319 | PQ: 0.9198", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_46_panel.png"),
  panel_card("#3 testA_50", "Dice: 0.9594 | IoU: 0.9220 | AJI: 0.9220 | PQ: 0.9119", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_50_panel.png"),
  panel_card("#4 testB_5", "Dice: 0.9651 | IoU: 0.9325 | AJI: 0.9325 | PQ: 0.9051", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_5_panel.png"),
  panel_card("#5 testA_30", "Dice: 0.9578 | IoU: 0.9191 | AJI: 0.9191 | PQ: 0.9048", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_30_panel.png"),
  panel_card("#6 testA_35", "Dice: 0.9765 | IoU: 0.9540 | AJI: 0.9540 | PQ: 0.8980", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_35_panel.png"),
  panel_card("#7 testA_47", "Dice: 0.9599 | IoU: 0.9229 | AJI: 0.9229 | PQ: 0.8688", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_47_panel.png"),
  panel_card("#8 testA_36", "Dice: 0.9631 | IoU: 0.9289 | AJI: 0.9289 | PQ: 0.8673", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_36_panel.png"),
  panel_card("#9 testA_58", "Dice: 0.9666 | IoU: 0.9354 | AJI: 0.9332 | PQ: 0.8631", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_58_panel.png"),
  panel_card("#10 testA_52", "Dice: 0.9675 | IoU: 0.9371 | AJI: 0.8518 | PQ: 0.8619", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_52_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7956 | IoU: 0.6605 | AJI: 0.0887 | PQ: 0.0000", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7598 | IoU: 0.6126 | AJI: 0.1052 | PQ: 0.0000", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.7059 | IoU: 0.5455 | AJI: 0.4367 | PQ: 0.0760", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testA_38", "Dice: 0.6519 | IoU: 0.4835 | AJI: 0.4825 | PQ: 0.1437", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_38_panel.png"),
  panel_card("#5 testA_39", "Dice: 0.8313 | IoU: 0.7113 | AJI: 0.4956 | PQ: 0.1447", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_39_panel.png"),
  panel_card("#6 testB_1", "Dice: 0.6574 | IoU: 0.4896 | AJI: 0.3225 | PQ: 0.1980", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_1_panel.png"),
  panel_card("#7 testA_14", "Dice: 0.8090 | IoU: 0.6793 | AJI: 0.3620 | PQ: 0.2124", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_14_panel.png"),
  panel_card("#8 testA_1", "Dice: 0.7873 | IoU: 0.6491 | AJI: 0.2440 | PQ: 0.2719", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_1_panel.png"),
  panel_card("#9 testA_24", "Dice: 0.8429 | IoU: 0.7284 | AJI: 0.3686 | PQ: 0.2863", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_24_panel.png"),
  panel_card("#10 testA_11", "Dice: 0.8504 | IoU: 0.7397 | AJI: 0.7329 | PQ: 0.3090", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_11_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8733 | IoU: 0.7750 | AJI: 0.7066 | PQ: 0.6889", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8477 | IoU: 0.7357 | AJI: 0.6858 | PQ: 0.6843", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-44-2665-01B-06-BS6", "Dice: 0.8538 | IoU: 0.7449 | AJI: 0.6692 | PQ: 0.6713", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#4 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8472 | IoU: 0.7349 | AJI: 0.6822 | PQ: 0.6704", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8393 | IoU: 0.7230 | AJI: 0.6706 | PQ: 0.6487", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8246 | IoU: 0.7015 | AJI: 0.6754 | PQ: 0.6330", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#7 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8230 | IoU: 0.6992 | AJI: 0.6370 | PQ: 0.6319", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7760 | IoU: 0.6340 | AJI: 0.5700 | PQ: 0.5454", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8082 | IoU: 0.6782 | AJI: 0.5722 | PQ: 0.5617", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8110 | IoU: 0.6821 | AJI: 0.5922 | PQ: 0.5753", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8148 | IoU: 0.6875 | AJI: 0.6302 | PQ: 0.6076", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-69-7764-01A-01-TS1", "Dice: 0.8067 | IoU: 0.6760 | AJI: 0.6196 | PQ: 0.6093", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8594 | IoU: 0.7534 | AJI: 0.6474 | PQ: 0.6160", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8425 | IoU: 0.7279 | AJI: 0.6476 | PQ: 0.6236", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8721 | IoU: 0.7732 | AJI: 0.7310 | PQ: 0.7274", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_03_03_2", "Dice: 0.8565 | IoU: 0.7491 | AJI: 0.7488 | PQ: 0.7011", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_2_panel.png"),
  panel_card("#3 Slide_11_11_1", "Dice: 0.8699 | IoU: 0.7698 | AJI: 0.7150 | PQ: 0.6902", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#4 Slide_01_01_2", "Dice: 0.8818 | IoU: 0.7885 | AJI: 0.6261 | PQ: 0.6865", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#5 Slide_04_04_1", "Dice: 0.8782 | IoU: 0.7828 | AJI: 0.7100 | PQ: 0.6851", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#6 Slide_02_02_3", "Dice: 0.8471 | IoU: 0.7348 | AJI: 0.6739 | PQ: 0.6665", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#7 Slide_03_03_3", "Dice: 0.7771 | IoU: 0.6355 | AJI: 0.6355 | PQ: 0.6637", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_3_panel.png"),
  panel_card("#8 Slide_01_01_4", "Dice: 0.8268 | IoU: 0.7047 | AJI: 0.6438 | PQ: 0.6626", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#9 Slide_08_08_1", "Dice: 0.8252 | IoU: 0.7024 | AJI: 0.6287 | PQ: 0.6559", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#10 Slide_07_07_2", "Dice: 0.8306 | IoU: 0.7103 | AJI: 0.6678 | PQ: 0.6555", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_07_07_2_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.1811 | IoU: 0.0996 | AJI: 0.0591 | PQ: 0.0000", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_04_04_5", "Dice: 0.0492 | IoU: 0.0252 | AJI: 0.0252 | PQ: 0.0000", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#3 Slide_04_04_3", "Dice: 0.0000 | IoU: 0.0000 | AJI: 0.0000 | PQ: 0.0000", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#4 Slide_04_04_2", "Dice: 0.1978 | IoU: 0.1098 | AJI: 0.1098 | PQ: 0.1512", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#5 Slide_10_10_4", "Dice: 0.4353 | IoU: 0.2782 | AJI: 0.2782 | PQ: 0.2573", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#6 Slide_04_04_7", "Dice: 0.5610 | IoU: 0.3898 | AJI: 0.3432 | PQ: 0.2709", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#7 Slide_06_06_3", "Dice: 0.6265 | IoU: 0.4562 | AJI: 0.3689 | PQ: 0.3674", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#8 Slide_01_01_5", "Dice: 0.6781 | IoU: 0.5129 | AJI: 0.4426 | PQ: 0.3729", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#9 Slide_01_01_6", "Dice: 0.7693 | IoU: 0.6251 | AJI: 0.6251 | PQ: 0.4564", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_6_panel.png"),
  panel_card("#10 Slide_06_06_2", "Dice: 0.7334 | IoU: 0.5791 | AJI: 0.4938 | PQ: 0.4638", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_2_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5", "Off Dice: 0.9142 | IoU: 0.8420 | AJI: 0.8420 | BPQ: 0.8458 | CPQ: 0.8642", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9163 | IoU: 0.8455 | AJI: 0.8455 | BPQ: 0.8428 | CPQ: 0.8428", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9096 | IoU: 0.8342 | AJI: 0.8297 | BPQ: 0.8307 | CPQ: 0.8307", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#4 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.9060 | IoU: 0.8282 | AJI: 0.8282 | BPQ: 0.8302 | CPQ: 0.8302", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#5 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.8988 | IoU: 0.8162 | AJI: 0.8162 | BPQ: 0.8143 | CPQ: 0.8143", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#6 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.8955 | IoU: 0.8107 | AJI: 0.8107 | BPQ: 0.8118 | CPQ: 0.8118", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#7 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9026 | IoU: 0.8225 | AJI: 0.8192 | BPQ: 0.8092 | CPQ: 0.8092", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#8 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8831 | IoU: 0.7906 | AJI: 0.7795 | BPQ: 0.7611 | CPQ: 0.8056", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#9 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.8964 | IoU: 0.8122 | AJI: 0.8108 | BPQ: 0.7946 | CPQ: 0.7946", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#10 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.8865 | IoU: 0.7962 | AJI: 0.7962 | BPQ: 0.7936 | CPQ: 0.7936", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8191 | IoU: 0.6936 | AJI: 0.6936 | BPQ: 0.6476 | CPQ: 0.0000", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.4743 | IoU: 0.3109 | AJI: 0.2884 | BPQ: 0.1692 | CPQ: 0.0694", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#3 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.3259 | IoU: 0.1947 | AJI: 0.1690 | BPQ: 0.2102 | CPQ: 0.0929", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#4 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.8363 | IoU: 0.7187 | AJI: 0.7068 | BPQ: 0.5291 | CPQ: 0.1745", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#5 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6", "Off Dice: 0.8392 | IoU: 0.7229 | AJI: 0.5524 | BPQ: 0.5948 | CPQ: 0.1760", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png"),
  panel_card("#6 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001", "Off Dice: 0.8124 | IoU: 0.6841 | AJI: 0.5039 | BPQ: 0.5253 | CPQ: 0.1833", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001_monusac_panel.png"),
  panel_card("#7 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_004", "Off Dice: 0.8397 | IoU: 0.7237 | AJI: 0.6703 | BPQ: 0.6429 | CPQ: 0.2152", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#8 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.7325 | IoU: 0.5780 | AJI: 0.5069 | BPQ: 0.6193 | CPQ: 0.2176", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#9 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_3", "Off Dice: 0.7584 | IoU: 0.6108 | AJI: 0.6108 | BPQ: 0.5125 | CPQ: 0.2200", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#10 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8472 | IoU: 0.7349 | AJI: 0.7340 | BPQ: 0.6377 | CPQ: 0.2208", "eval_results/multitask/mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png")
)

=== 12. `mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive` (Mean PQ: `0.6113`)

_Summary PQ_ — GLaS: `0.5521` · MoNuSeg: `0.6363` · TNBC: `0.5490` · MoNuSAC Official Binary_PQ: `0.7053` · MoNuSAC Official Class_PQ: `0.6137`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_20", "Dice: 0.9636 | IoU: 0.9297 | AJI: 0.9297 | PQ: 0.9351", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_20_panel.png"),
  panel_card("#2 testA_35", "Dice: 0.9760 | IoU: 0.9532 | AJI: 0.9532 | PQ: 0.9223", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_35_panel.png"),
  panel_card("#3 testA_50", "Dice: 0.9582 | IoU: 0.9197 | AJI: 0.9197 | PQ: 0.9103", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_50_panel.png"),
  panel_card("#4 testA_43", "Dice: 0.9661 | IoU: 0.9344 | AJI: 0.9344 | PQ: 0.8984", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_43_panel.png"),
  panel_card("#5 testB_5", "Dice: 0.9645 | IoU: 0.9314 | AJI: 0.9314 | PQ: 0.8975", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_5_panel.png"),
  panel_card("#6 testA_46", "Dice: 0.9630 | IoU: 0.9286 | AJI: 0.9286 | PQ: 0.8912", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_46_panel.png"),
  panel_card("#7 testA_44", "Dice: 0.9746 | IoU: 0.9504 | AJI: 0.9504 | PQ: 0.8859", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_44_panel.png"),
  panel_card("#8 testA_52", "Dice: 0.9654 | IoU: 0.9330 | AJI: 0.9330 | PQ: 0.8730", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_52_panel.png"),
  panel_card("#9 testA_36", "Dice: 0.9588 | IoU: 0.9209 | AJI: 0.9127 | PQ: 0.8395", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_36_panel.png"),
  panel_card("#10 testA_6", "Dice: 0.9567 | IoU: 0.9171 | AJI: 0.9171 | PQ: 0.8317", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_6_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7923 | IoU: 0.6561 | AJI: 0.0878 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7331 | IoU: 0.5787 | AJI: 0.1093 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testA_15", "Dice: 0.6087 | IoU: 0.4375 | AJI: 0.2343 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_15_panel.png"),
  panel_card("#4 testA_39", "Dice: 0.7338 | IoU: 0.5795 | AJI: 0.4012 | PQ: 0.0853", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_39_panel.png"),
  panel_card("#5 testA_24", "Dice: 0.7721 | IoU: 0.6289 | AJI: 0.2006 | PQ: 0.0888", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_24_panel.png"),
  panel_card("#6 testB_14", "Dice: 0.7835 | IoU: 0.6441 | AJI: 0.4443 | PQ: 0.1147", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_14_panel.png"),
  panel_card("#7 testA_14", "Dice: 0.7461 | IoU: 0.5951 | AJI: 0.3953 | PQ: 0.1208", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_14_panel.png"),
  panel_card("#8 testA_17", "Dice: 0.7294 | IoU: 0.5740 | AJI: 0.2256 | PQ: 0.1242", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_17_panel.png"),
  panel_card("#9 testB_12", "Dice: 0.8467 | IoU: 0.7341 | AJI: 0.1778 | PQ: 0.1332", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_12_panel.png"),
  panel_card("#10 testA_1", "Dice: 0.8863 | IoU: 0.7958 | AJI: 0.1434 | PQ: 0.1505", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_1_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8769 | IoU: 0.7808 | AJI: 0.7113 | PQ: 0.7025", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8535 | IoU: 0.7445 | AJI: 0.7057 | PQ: 0.6914", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-44-2665-01B-06-BS6", "Dice: 0.8605 | IoU: 0.7552 | AJI: 0.6771 | PQ: 0.6834", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#4 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8348 | IoU: 0.7164 | AJI: 0.6736 | PQ: 0.6738", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8461 | IoU: 0.7333 | AJI: 0.6813 | PQ: 0.6633", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8329 | IoU: 0.7136 | AJI: 0.6551 | PQ: 0.6482", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8492 | IoU: 0.7379 | AJI: 0.6682 | PQ: 0.6448", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7745 | IoU: 0.6319 | AJI: 0.5789 | PQ: 0.5554", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8131 | IoU: 0.6851 | AJI: 0.5914 | PQ: 0.5688", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8084 | IoU: 0.6784 | AJI: 0.5878 | PQ: 0.5813", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8125 | IoU: 0.6842 | AJI: 0.6218 | PQ: 0.6111", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8188 | IoU: 0.6932 | AJI: 0.6656 | PQ: 0.6220", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#6 TCGA-69-7764-01A-01-TS1", "Dice: 0.8187 | IoU: 0.6931 | AJI: 0.6445 | PQ: 0.6266", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#7 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8652 | IoU: 0.7625 | AJI: 0.6427 | PQ: 0.6362", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8715 | IoU: 0.7723 | AJI: 0.7718 | PQ: 0.7478", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_04_04_1", "Dice: 0.8783 | IoU: 0.7830 | AJI: 0.6915 | PQ: 0.6977", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#3 Slide_03_03_1", "Dice: 0.8349 | IoU: 0.7165 | AJI: 0.7032 | PQ: 0.6936", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#4 Slide_11_11_1", "Dice: 0.8731 | IoU: 0.7748 | AJI: 0.7140 | PQ: 0.6899", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#5 Slide_02_02_3", "Dice: 0.8438 | IoU: 0.7298 | AJI: 0.6949 | PQ: 0.6863", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#6 Slide_01_01_4", "Dice: 0.8394 | IoU: 0.7233 | AJI: 0.6842 | PQ: 0.6774", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#7 Slide_08_08_1", "Dice: 0.8251 | IoU: 0.7023 | AJI: 0.6278 | PQ: 0.6735", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#8 Slide_03_03_2", "Dice: 0.8188 | IoU: 0.6932 | AJI: 0.6751 | PQ: 0.6706", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_2_panel.png"),
  panel_card("#9 Slide_01_01_2", "Dice: 0.8791 | IoU: 0.7842 | AJI: 0.6088 | PQ: 0.6616", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#10 Slide_03_03_3", "Dice: 0.7124 | IoU: 0.5533 | AJI: 0.5533 | PQ: 0.6570", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_3_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.0737 | IoU: 0.0383 | AJI: 0.0300 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_04_04_3", "Dice: 0.5015 | IoU: 0.3347 | AJI: 0.3347 | PQ: 0.1347", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#3 Slide_04_04_2", "Dice: 0.5907 | IoU: 0.4191 | AJI: 0.4097 | PQ: 0.1400", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#4 Slide_04_04_5", "Dice: 0.3900 | IoU: 0.2423 | AJI: 0.1560 | PQ: 0.1524", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#5 Slide_01_01_5", "Dice: 0.5533 | IoU: 0.3825 | AJI: 0.3825 | PQ: 0.3557", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#6 Slide_10_10_4", "Dice: 0.5210 | IoU: 0.3522 | AJI: 0.2407 | PQ: 0.3775", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#7 Slide_06_06_3", "Dice: 0.6456 | IoU: 0.4767 | AJI: 0.4191 | PQ: 0.3874", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#8 Slide_04_04_7", "Dice: 0.6800 | IoU: 0.5152 | AJI: 0.4829 | PQ: 0.4332", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#9 Slide_03_03_4", "Dice: 0.6011 | IoU: 0.4297 | AJI: 0.4297 | PQ: 0.4637", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_4_panel.png"),
  panel_card("#10 Slide_10_10_2", "Dice: 0.7451 | IoU: 0.5938 | AJI: 0.5460 | PQ: 0.4888", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_2_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9313 | IoU: 0.8715 | AJI: 0.8715 | BPQ: 0.8698 | CPQ: 0.8698", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9194 | IoU: 0.8508 | AJI: 0.8508 | BPQ: 0.8462 | CPQ: 0.8462", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#3 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9124 | IoU: 0.8389 | AJI: 0.8326 | BPQ: 0.8354 | CPQ: 0.8354", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#4 TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001", "Off Dice: 0.8994 | IoU: 0.8172 | AJI: 0.8126 | BPQ: 0.8008 | CPQ: 0.8302", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001_monusac_panel.png"),
  panel_card("#5 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4", "Off Dice: 0.9078 | IoU: 0.8312 | AJI: 0.8312 | BPQ: 0.8278 | CPQ: 0.8278", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#6 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9158 | IoU: 0.8447 | AJI: 0.8412 | BPQ: 0.8231 | CPQ: 0.8231", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#7 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8892 | IoU: 0.8006 | AJI: 0.7717 | BPQ: 0.7692 | CPQ: 0.8230", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#8 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.8927 | IoU: 0.8062 | AJI: 0.8062 | BPQ: 0.8129 | CPQ: 0.8129", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#9 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.9002 | IoU: 0.8186 | AJI: 0.8066 | BPQ: 0.7981 | CPQ: 0.7981", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#10 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001", "Off Dice: 0.9034 | IoU: 0.8239 | AJI: 0.7958 | BPQ: 0.7887 | CPQ: 0.7887", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4", "Off Dice: 0.9210 | IoU: 0.8536 | AJI: 0.8536 | BPQ: 0.8470 | CPQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8822 | IoU: 0.7893 | AJI: 0.7889 | BPQ: 0.6941 | CPQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.6098 | IoU: 0.4386 | AJI: 0.2520 | BPQ: 0.0899 | CPQ: 0.0477", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#4 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8433 | IoU: 0.7291 | AJI: 0.7291 | BPQ: 0.6805 | CPQ: 0.1234", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#5 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.8383 | IoU: 0.7216 | AJI: 0.7208 | BPQ: 0.5595 | CPQ: 0.1533", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#6 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.8442 | IoU: 0.7304 | AJI: 0.7157 | BPQ: 0.6935 | CPQ: 0.1759", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#7 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5", "Off Dice: 0.9514 | IoU: 0.9072 | AJI: 0.9009 | BPQ: 0.9006 | CPQ: 0.1840", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#8 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6", "Off Dice: 0.8803 | IoU: 0.7862 | AJI: 0.6524 | BPQ: 0.6430 | CPQ: 0.1960", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png"),
  panel_card("#9 TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5", "Off Dice: 0.9214 | IoU: 0.8543 | AJI: 0.8543 | BPQ: 0.8580 | CPQ: 0.2090", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#10 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1", "Off Dice: 0.8677 | IoU: 0.7663 | AJI: 0.6461 | BPQ: 0.6288 | CPQ: 0.2097", "eval_results/multitask/mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png")
)

=== 13. `mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr` (Mean PQ: `0.6087`)

_Summary PQ_ — GLaS: `0.5729` · MoNuSeg: `0.6214` · TNBC: `0.5492` · MoNuSAC Official Binary_PQ: `0.6924` · MoNuSAC Official Class_PQ: `0.6075`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_20", "Dice: 0.9640 | IoU: 0.9305 | AJI: 0.9305 | PQ: 0.9326", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_20_panel.png"),
  panel_card("#2 testA_31", "Dice: 0.9642 | IoU: 0.9308 | AJI: 0.9308 | PQ: 0.9274", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_31_panel.png"),
  panel_card("#3 testA_46", "Dice: 0.9633 | IoU: 0.9291 | AJI: 0.9291 | PQ: 0.9170", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_46_panel.png"),
  panel_card("#4 testA_35", "Dice: 0.9704 | IoU: 0.9425 | AJI: 0.9425 | PQ: 0.9132", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_35_panel.png"),
  panel_card("#5 testB_11", "Dice: 0.9651 | IoU: 0.9326 | AJI: 0.9326 | PQ: 0.8950", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_11_panel.png"),
  panel_card("#6 testA_58", "Dice: 0.9665 | IoU: 0.9352 | AJI: 0.9007 | PQ: 0.8861", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_58_panel.png"),
  panel_card("#7 testA_44", "Dice: 0.9713 | IoU: 0.9442 | AJI: 0.9442 | PQ: 0.8839", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_44_panel.png"),
  panel_card("#8 testA_53", "Dice: 0.9460 | IoU: 0.8975 | AJI: 0.8975 | PQ: 0.8790", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_53_panel.png"),
  panel_card("#9 testB_17", "Dice: 0.9750 | IoU: 0.9512 | AJI: 0.9512 | PQ: 0.8498", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_17_panel.png"),
  panel_card("#10 testA_36", "Dice: 0.9597 | IoU: 0.9225 | AJI: 0.9119 | PQ: 0.8412", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_36_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.8127 | IoU: 0.6844 | AJI: 0.0887 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.8054 | IoU: 0.6741 | AJI: 0.1329 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testA_1", "Dice: 0.7382 | IoU: 0.5850 | AJI: 0.1456 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_1_panel.png"),
  panel_card("#4 testB_14", "Dice: 0.6532 | IoU: 0.4850 | AJI: 0.3767 | PQ: 0.0613", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_14_panel.png"),
  panel_card("#5 testB_1", "Dice: 0.6162 | IoU: 0.4453 | AJI: 0.4447 | PQ: 0.1358", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_1_panel.png"),
  panel_card("#6 testA_38", "Dice: 0.7723 | IoU: 0.6291 | AJI: 0.6291 | PQ: 0.1366", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_38_panel.png"),
  panel_card("#7 testA_24", "Dice: 0.7994 | IoU: 0.6658 | AJI: 0.1528 | PQ: 0.1834", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_24_panel.png"),
  panel_card("#8 testA_15", "Dice: 0.6304 | IoU: 0.4603 | AJI: 0.3343 | PQ: 0.1977", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_15_panel.png"),
  panel_card("#9 testB_2", "Dice: 0.8945 | IoU: 0.8092 | AJI: 0.1886 | PQ: 0.2122", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testB_2_panel.png"),
  panel_card("#10 testA_13", "Dice: 0.8792 | IoU: 0.7845 | AJI: 0.2465 | PQ: 0.2195", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/glas/predictions/testA_13_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8666 | IoU: 0.7646 | AJI: 0.6839 | PQ: 0.6792", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-44-2665-01B-06-BS6", "Dice: 0.8615 | IoU: 0.7568 | AJI: 0.6774 | PQ: 0.6757", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#3 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8418 | IoU: 0.7268 | AJI: 0.6721 | PQ: 0.6728", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8380 | IoU: 0.7212 | AJI: 0.6768 | PQ: 0.6697", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8383 | IoU: 0.7217 | AJI: 0.6699 | PQ: 0.6505", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8282 | IoU: 0.7068 | AJI: 0.6854 | PQ: 0.6484", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8403 | IoU: 0.7245 | AJI: 0.6480 | PQ: 0.6447", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.7922 | IoU: 0.6559 | AJI: 0.5116 | PQ: 0.5070", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#2 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7787 | IoU: 0.6376 | AJI: 0.5501 | PQ: 0.5450", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8036 | IoU: 0.6716 | AJI: 0.5750 | PQ: 0.5720", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8038 | IoU: 0.6719 | AJI: 0.6013 | PQ: 0.5901", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-69-7764-01A-01-TS1", "Dice: 0.7981 | IoU: 0.6641 | AJI: 0.6084 | PQ: 0.6040", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8550 | IoU: 0.7467 | AJI: 0.6244 | PQ: 0.6131", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8172 | IoU: 0.6909 | AJI: 0.6352 | PQ: 0.6267", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8819 | IoU: 0.7887 | AJI: 0.7882 | PQ: 0.7630", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_11_11_1", "Dice: 0.8932 | IoU: 0.8070 | AJI: 0.7338 | PQ: 0.7380", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#3 Slide_04_04_1", "Dice: 0.8925 | IoU: 0.8059 | AJI: 0.7107 | PQ: 0.7121", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#4 Slide_03_03_1", "Dice: 0.8567 | IoU: 0.7492 | AJI: 0.7305 | PQ: 0.7021", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#5 Slide_01_01_4", "Dice: 0.8589 | IoU: 0.7528 | AJI: 0.7129 | PQ: 0.6984", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#6 Slide_01_01_2", "Dice: 0.8891 | IoU: 0.8004 | AJI: 0.6419 | PQ: 0.6975", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#7 Slide_08_08_1", "Dice: 0.8399 | IoU: 0.7239 | AJI: 0.6718 | PQ: 0.6848", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#8 Slide_02_02_2", "Dice: 0.8353 | IoU: 0.7172 | AJI: 0.7038 | PQ: 0.6793", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_02_02_2_panel.png"),
  panel_card("#9 Slide_09_09_5", "Dice: 0.8245 | IoU: 0.7014 | AJI: 0.6961 | PQ: 0.6581", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_5_panel.png"),
  panel_card("#10 Slide_05_05_4", "Dice: 0.8563 | IoU: 0.7487 | AJI: 0.6920 | PQ: 0.6560", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_05_05_4_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.0408 | IoU: 0.0208 | AJI: 0.0161 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_04_04_2", "Dice: 0.2970 | IoU: 0.1744 | AJI: 0.1744 | PQ: 0.1383", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#3 Slide_10_10_4", "Dice: 0.2299 | IoU: 0.1299 | AJI: 0.1299 | PQ: 0.1432", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#4 Slide_04_04_3", "Dice: 0.2117 | IoU: 0.1184 | AJI: 0.1184 | PQ: 0.2179", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#5 Slide_01_01_5", "Dice: 0.4161 | IoU: 0.2627 | AJI: 0.2627 | PQ: 0.2499", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#6 Slide_06_06_3", "Dice: 0.5835 | IoU: 0.4120 | AJI: 0.3639 | PQ: 0.3546", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#7 Slide_04_04_5", "Dice: 0.6737 | IoU: 0.5079 | AJI: 0.5079 | PQ: 0.4231", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#8 Slide_01_01_3", "Dice: 0.3690 | IoU: 0.2263 | AJI: 0.2263 | PQ: 0.4469", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_3_panel.png"),
  panel_card("#9 Slide_11_11_2", "Dice: 0.4508 | IoU: 0.2910 | AJI: 0.2743 | PQ: 0.4511", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_2_panel.png"),
  panel_card("#10 Slide_06_06_2", "Dice: 0.7286 | IoU: 0.5730 | AJI: 0.4670 | PQ: 0.4624", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_2_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9256 | IoU: 0.8615 | AJI: 0.8615 | BPQ: 0.8579 | CPQ: 0.8579", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4", "Off Dice: 0.9255 | IoU: 0.8614 | AJI: 0.8614 | BPQ: 0.8534 | CPQ: 0.8534", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9043 | IoU: 0.8254 | AJI: 0.8254 | BPQ: 0.8313 | CPQ: 0.8313", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#4 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.9016 | IoU: 0.8208 | AJI: 0.8208 | BPQ: 0.8292 | CPQ: 0.8292", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#5 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9093 | IoU: 0.8337 | AJI: 0.8301 | BPQ: 0.8132 | CPQ: 0.8132", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#6 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8840 | IoU: 0.7921 | AJI: 0.7459 | BPQ: 0.7375 | CPQ: 0.8062", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#7 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4", "Off Dice: 0.8957 | IoU: 0.8111 | AJI: 0.8111 | BPQ: 0.8058 | CPQ: 0.8058", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#8 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.9038 | IoU: 0.8245 | AJI: 0.8233 | BPQ: 0.8022 | CPQ: 0.8022", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#9 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2", "Off Dice: 0.9191 | IoU: 0.8502 | AJI: 0.8466 | BPQ: 0.8302 | CPQ: 0.7992", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#10 TCGA-A2-A0ES-01Z-00-DX1_TCGA-A2-A0ES-01Z-00-DX1_003", "Off Dice: 0.8825 | IoU: 0.7897 | AJI: 0.7897 | BPQ: 0.7957 | CPQ: 0.7957", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-A2-A0ES-01Z-00-DX1_TCGA-A2-A0ES-01Z-00-DX1_003_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.8893 | IoU: 0.8007 | AJI: 0.0937 | BPQ: 0.1177 | CPQ: 0.0482", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#2 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8779 | IoU: 0.7823 | AJI: 0.7815 | BPQ: 0.6756 | CPQ: 0.0922", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6", "Off Dice: 0.9049 | IoU: 0.8264 | AJI: 0.4868 | BPQ: 0.5280 | CPQ: 0.1465", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png"),
  panel_card("#4 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.6504 | IoU: 0.4820 | AJI: 0.2130 | BPQ: 0.6172 | CPQ: 0.1621", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#5 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3", "Off Dice: 0.8062 | IoU: 0.6753 | AJI: 0.6739 | BPQ: 0.6375 | CPQ: 0.1662", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#6 TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003", "Off Dice: 0.5930 | IoU: 0.4214 | AJI: 0.3946 | BPQ: 0.4733 | CPQ: 0.1941", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#7 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3", "Off Dice: 0.9395 | IoU: 0.8859 | AJI: 0.7393 | BPQ: 0.5919 | CPQ: 0.2159", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#8 TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003", "Off Dice: 0.8427 | IoU: 0.7281 | AJI: 0.6704 | BPQ: 0.6615 | CPQ: 0.2211", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003_monusac_panel.png"),
  panel_card("#9 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8651 | IoU: 0.7623 | AJI: 0.7620 | BPQ: 0.6942 | CPQ: 0.2251", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#10 TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004", "Off Dice: 0.8083 | IoU: 0.6783 | AJI: 0.6560 | BPQ: 0.5949 | CPQ: 0.2327", "eval_results/multitask/mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004_monusac_panel.png")
)

=== 14. `mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive` (Mean PQ: `0.6086`)

_Summary PQ_ — GLaS: `0.5986` · MoNuSeg: `0.6254` · TNBC: `0.5191` · MoNuSAC Official Binary_PQ: `0.6970` · MoNuSAC Official Class_PQ: `0.6027`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_31", "Dice: 0.9716 | IoU: 0.9447 | AJI: 0.9447 | PQ: 0.9430", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_31_panel.png"),
  panel_card("#2 testA_30", "Dice: 0.9615 | IoU: 0.9259 | AJI: 0.9259 | PQ: 0.9127", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_30_panel.png"),
  panel_card("#3 testA_4", "Dice: 0.9672 | IoU: 0.9365 | AJI: 0.9365 | PQ: 0.9106", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_4_panel.png"),
  panel_card("#4 testA_50", "Dice: 0.9544 | IoU: 0.9128 | AJI: 0.9128 | PQ: 0.9056", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_50_panel.png"),
  panel_card("#5 testA_29", "Dice: 0.9630 | IoU: 0.9287 | AJI: 0.9287 | PQ: 0.9021", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_29_panel.png"),
  panel_card("#6 testA_58", "Dice: 0.9678 | IoU: 0.9375 | AJI: 0.9039 | PQ: 0.8715", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_58_panel.png"),
  panel_card("#7 testA_2", "Dice: 0.9310 | IoU: 0.8709 | AJI: 0.8709 | PQ: 0.8632", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_2_panel.png"),
  panel_card("#8 testA_56", "Dice: 0.9586 | IoU: 0.9206 | AJI: 0.9206 | PQ: 0.8496", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_56_panel.png"),
  panel_card("#9 testA_12", "Dice: 0.9490 | IoU: 0.9029 | AJI: 0.9029 | PQ: 0.8461", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_12_panel.png"),
  panel_card("#10 testA_35", "Dice: 0.9756 | IoU: 0.9524 | AJI: 0.6904 | PQ: 0.8381", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_35_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7266 | IoU: 0.5706 | AJI: 0.0730 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7680 | IoU: 0.6233 | AJI: 0.1235 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.5554 | IoU: 0.3844 | AJI: 0.2874 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testA_1", "Dice: 0.8954 | IoU: 0.8106 | AJI: 0.1031 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_1_panel.png"),
  panel_card("#5 testA_38", "Dice: 0.7894 | IoU: 0.6521 | AJI: 0.6521 | PQ: 0.1594", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_38_panel.png"),
  panel_card("#6 testA_15", "Dice: 0.4980 | IoU: 0.3316 | AJI: 0.3020 | PQ: 0.2060", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_15_panel.png"),
  panel_card("#7 testB_6", "Dice: 0.8321 | IoU: 0.7124 | AJI: 0.4013 | PQ: 0.2154", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_6_panel.png"),
  panel_card("#8 testA_14", "Dice: 0.9046 | IoU: 0.8258 | AJI: 0.5763 | PQ: 0.2748", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_14_panel.png"),
  panel_card("#9 testB_2", "Dice: 0.9061 | IoU: 0.8283 | AJI: 0.1968 | PQ: 0.2832", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_2_panel.png"),
  panel_card("#10 testA_22", "Dice: 0.8969 | IoU: 0.8130 | AJI: 0.1776 | PQ: 0.3026", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_22_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8674 | IoU: 0.7658 | AJI: 0.6985 | PQ: 0.6785", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8482 | IoU: 0.7365 | AJI: 0.6860 | PQ: 0.6776", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8411 | IoU: 0.7257 | AJI: 0.6874 | PQ: 0.6641", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8411 | IoU: 0.7258 | AJI: 0.6844 | PQ: 0.6622", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#5 TCGA-44-2665-01B-06-BS6", "Dice: 0.8328 | IoU: 0.7136 | AJI: 0.6498 | PQ: 0.6543", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#6 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8262 | IoU: 0.7039 | AJI: 0.6517 | PQ: 0.6450", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8464 | IoU: 0.7337 | AJI: 0.6655 | PQ: 0.6441", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7726 | IoU: 0.6295 | AJI: 0.5736 | PQ: 0.5374", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8107 | IoU: 0.6817 | AJI: 0.5901 | PQ: 0.5586", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8030 | IoU: 0.6709 | AJI: 0.5864 | PQ: 0.5662", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-69-7764-01A-01-TS1", "Dice: 0.8048 | IoU: 0.6734 | AJI: 0.6256 | PQ: 0.6016", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8126 | IoU: 0.6843 | AJI: 0.6376 | PQ: 0.6063", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8606 | IoU: 0.7552 | AJI: 0.6516 | PQ: 0.6230", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8240 | IoU: 0.7007 | AJI: 0.6830 | PQ: 0.6374", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_11_11_1", "Dice: 0.8719 | IoU: 0.7729 | AJI: 0.7171 | PQ: 0.7311", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#2 Slide_09_09_1", "Dice: 0.8694 | IoU: 0.7690 | AJI: 0.7342 | PQ: 0.7237", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#3 Slide_04_04_1", "Dice: 0.8703 | IoU: 0.7703 | AJI: 0.7192 | PQ: 0.7030", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#4 Slide_01_01_2", "Dice: 0.8873 | IoU: 0.7975 | AJI: 0.6505 | PQ: 0.6819", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#5 Slide_01_01_4", "Dice: 0.8372 | IoU: 0.7200 | AJI: 0.6717 | PQ: 0.6657", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#6 Slide_03_03_1", "Dice: 0.8040 | IoU: 0.6722 | AJI: 0.6438 | PQ: 0.6638", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#7 Slide_02_02_3", "Dice: 0.8232 | IoU: 0.6995 | AJI: 0.6768 | PQ: 0.6630", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#8 Slide_03_03_3", "Dice: 0.7534 | IoU: 0.6044 | AJI: 0.6044 | PQ: 0.6486", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_3_panel.png"),
  panel_card("#9 Slide_03_03_2", "Dice: 0.8061 | IoU: 0.6752 | AJI: 0.6694 | PQ: 0.6483", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_2_panel.png"),
  panel_card("#10 Slide_05_05_3", "Dice: 0.8484 | IoU: 0.7367 | AJI: 0.6751 | PQ: 0.6444", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_05_05_3_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.0000 | IoU: 0.0000 | AJI: 0.0000 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_04_04_3", "Dice: 0.0195 | IoU: 0.0099 | AJI: 0.0099 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#3 Slide_04_04_2", "Dice: 0.2342 | IoU: 0.1326 | AJI: 0.1326 | PQ: 0.0930", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#4 Slide_10_10_4", "Dice: 0.5536 | IoU: 0.3827 | AJI: 0.3660 | PQ: 0.2480", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#5 Slide_04_04_5", "Dice: 0.5222 | IoU: 0.3534 | AJI: 0.3534 | PQ: 0.2616", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#6 Slide_06_06_3", "Dice: 0.4639 | IoU: 0.3020 | AJI: 0.2694 | PQ: 0.2641", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#7 Slide_01_01_5", "Dice: 0.4097 | IoU: 0.2577 | AJI: 0.2494 | PQ: 0.2896", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#8 Slide_02_02_1", "Dice: 0.5998 | IoU: 0.4283 | AJI: 0.4283 | PQ: 0.3378", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_02_02_1_panel.png"),
  panel_card("#9 Slide_10_10_2", "Dice: 0.6405 | IoU: 0.4712 | AJI: 0.4454 | PQ: 0.3652", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_10_10_2_panel.png"),
  panel_card("#10 Slide_01_01_1", "Dice: 0.7121 | IoU: 0.5529 | AJI: 0.5070 | PQ: 0.4034", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_1_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5", "Off Dice: 0.9445 | IoU: 0.8949 | AJI: 0.8870 | BPQ: 0.8879 | CPQ: 0.8879", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9246 | IoU: 0.8598 | AJI: 0.8598 | BPQ: 0.8570 | CPQ: 0.8570", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9044 | IoU: 0.8255 | AJI: 0.8225 | BPQ: 0.8220 | CPQ: 0.8220", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#4 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5", "Off Dice: 0.9035 | IoU: 0.8240 | AJI: 0.8240 | BPQ: 0.8096 | CPQ: 0.8156", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#5 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9011 | IoU: 0.8201 | AJI: 0.8201 | BPQ: 0.8155 | CPQ: 0.8155", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#6 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9020 | IoU: 0.8214 | AJI: 0.8178 | BPQ: 0.8127 | CPQ: 0.8127", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#7 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4", "Off Dice: 0.8947 | IoU: 0.8094 | AJI: 0.8094 | BPQ: 0.7952 | CPQ: 0.7952", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#8 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.8963 | IoU: 0.8121 | AJI: 0.8109 | BPQ: 0.7940 | CPQ: 0.7940", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#9 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8807 | IoU: 0.7868 | AJI: 0.7503 | BPQ: 0.7330 | CPQ: 0.7889", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#10 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7", "Off Dice: 0.8922 | IoU: 0.8054 | AJI: 0.7518 | BPQ: 0.7631 | CPQ: 0.7631", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2", "Off Dice: 0.7852 | IoU: 0.6463 | AJI: 0.6463 | BPQ: 0.5417 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#2 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.8713 | IoU: 0.7720 | AJI: 0.7720 | BPQ: 0.7756 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#3 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8319 | IoU: 0.7121 | AJI: 0.7119 | BPQ: 0.6923 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#4 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.4662 | IoU: 0.3039 | AJI: 0.2494 | BPQ: 0.1194 | CPQ: 0.0422", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#5 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.8615 | IoU: 0.7567 | AJI: 0.4599 | BPQ: 0.3873 | CPQ: 0.1489", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#6 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8260 | IoU: 0.7036 | AJI: 0.7013 | BPQ: 0.6888 | CPQ: 0.1721", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#7 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.7112 | IoU: 0.5519 | AJI: 0.5191 | BPQ: 0.5798 | CPQ: 0.2007", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#8 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1", "Off Dice: 0.8661 | IoU: 0.7638 | AJI: 0.6571 | BPQ: 0.6390 | CPQ: 0.2138", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#9 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_1", "Off Dice: 0.8316 | IoU: 0.7117 | AJI: 0.6356 | BPQ: 0.6567 | CPQ: 0.2181", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#10 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_003", "Off Dice: 0.8332 | IoU: 0.7141 | AJI: 0.6680 | BPQ: 0.6647 | CPQ: 0.2223", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_003_monusac_panel.png")
)

=== 15. `mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive` (Mean PQ: `0.6084`)

_Summary PQ_ — GLaS: `0.5586` · MoNuSeg: `0.6262` · TNBC: `0.5448` · MoNuSAC Official Binary_PQ: `0.7011` · MoNuSAC Official Class_PQ: `0.6111`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_50", "Dice: 0.9573 | IoU: 0.9181 | AJI: 0.9181 | PQ: 0.9044", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_50_panel.png"),
  panel_card("#2 testA_58", "Dice: 0.9660 | IoU: 0.9342 | AJI: 0.9004 | PQ: 0.8729", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_58_panel.png"),
  panel_card("#3 testA_6", "Dice: 0.9676 | IoU: 0.9373 | AJI: 0.9373 | PQ: 0.8617", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_6_panel.png"),
  panel_card("#4 testA_31", "Dice: 0.9712 | IoU: 0.9440 | AJI: 0.9440 | PQ: 0.8569", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_31_panel.png"),
  panel_card("#5 testA_12", "Dice: 0.9505 | IoU: 0.9057 | AJI: 0.9057 | PQ: 0.8485", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_12_panel.png"),
  panel_card("#6 testB_11", "Dice: 0.9642 | IoU: 0.9308 | AJI: 0.9308 | PQ: 0.8190", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_11_panel.png"),
  panel_card("#7 testA_56", "Dice: 0.9608 | IoU: 0.9245 | AJI: 0.9245 | PQ: 0.8161", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_56_panel.png"),
  panel_card("#8 testA_46", "Dice: 0.9622 | IoU: 0.9272 | AJI: 0.6586 | PQ: 0.8136", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_46_panel.png"),
  panel_card("#9 testB_3", "Dice: 0.9787 | IoU: 0.9583 | AJI: 0.9260 | PQ: 0.8130", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_3_panel.png"),
  panel_card("#10 testA_35", "Dice: 0.9729 | IoU: 0.9473 | AJI: 0.6864 | PQ: 0.8092", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_35_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7707 | IoU: 0.6269 | AJI: 0.0826 | PQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7749 | IoU: 0.6325 | AJI: 0.1267 | PQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.5623 | IoU: 0.3911 | AJI: 0.3329 | PQ: 0.0658", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testA_14", "Dice: 0.7965 | IoU: 0.6619 | AJI: 0.3313 | PQ: 0.0788", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_14_panel.png"),
  panel_card("#5 testA_38", "Dice: 0.7074 | IoU: 0.5472 | AJI: 0.5472 | PQ: 0.1478", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_38_panel.png"),
  panel_card("#6 testB_12", "Dice: 0.8991 | IoU: 0.8166 | AJI: 0.1719 | PQ: 0.1539", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_12_panel.png"),
  panel_card("#7 testA_7", "Dice: 0.8523 | IoU: 0.7427 | AJI: 0.1972 | PQ: 0.1585", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_7_panel.png"),
  panel_card("#8 testA_1", "Dice: 0.9757 | IoU: 0.9525 | AJI: 0.1225 | PQ: 0.2211", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_1_panel.png"),
  panel_card("#9 testB_15", "Dice: 0.8138 | IoU: 0.6861 | AJI: 0.2520 | PQ: 0.2688", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testB_15_panel.png"),
  panel_card("#10 testA_39", "Dice: 0.8579 | IoU: 0.7511 | AJI: 0.7511 | PQ: 0.2912", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/glas/predictions/testA_39_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8542 | IoU: 0.7455 | AJI: 0.7102 | PQ: 0.7009", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#2 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8621 | IoU: 0.7577 | AJI: 0.6985 | PQ: 0.6872", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#3 TCGA-44-2665-01B-06-BS6", "Dice: 0.8565 | IoU: 0.7491 | AJI: 0.6757 | PQ: 0.6823", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#4 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8441 | IoU: 0.7303 | AJI: 0.6808 | PQ: 0.6685", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#5 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8198 | IoU: 0.6946 | AJI: 0.6428 | PQ: 0.6404", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png"),
  panel_card("#6 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8286 | IoU: 0.7074 | AJI: 0.6540 | PQ: 0.6360", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#7 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8671 | IoU: 0.7653 | AJI: 0.6522 | PQ: 0.6322", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7674 | IoU: 0.6226 | AJI: 0.5669 | PQ: 0.5404", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8013 | IoU: 0.6685 | AJI: 0.5882 | PQ: 0.5699", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8180 | IoU: 0.6920 | AJI: 0.6029 | PQ: 0.5803", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#4 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.7951 | IoU: 0.6599 | AJI: 0.6317 | PQ: 0.5948", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#5 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8112 | IoU: 0.6823 | AJI: 0.6164 | PQ: 0.6037", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8236 | IoU: 0.7000 | AJI: 0.6324 | PQ: 0.6149", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png"),
  panel_card("#7 TCGA-69-7764-01A-01-TS1", "Dice: 0.8062 | IoU: 0.6753 | AJI: 0.6311 | PQ: 0.6150", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8663 | IoU: 0.7642 | AJI: 0.7281 | PQ: 0.7208", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_11_11_1", "Dice: 0.8685 | IoU: 0.7676 | AJI: 0.6988 | PQ: 0.7007", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#3 Slide_04_04_1", "Dice: 0.8796 | IoU: 0.7851 | AJI: 0.6996 | PQ: 0.7006", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#4 Slide_02_02_3", "Dice: 0.8435 | IoU: 0.7294 | AJI: 0.6851 | PQ: 0.6760", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#5 Slide_01_01_2", "Dice: 0.8882 | IoU: 0.7989 | AJI: 0.6188 | PQ: 0.6746", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#6 Slide_01_01_4", "Dice: 0.8234 | IoU: 0.6998 | AJI: 0.6624 | PQ: 0.6730", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#7 Slide_08_08_2", "Dice: 0.8303 | IoU: 0.7098 | AJI: 0.6766 | PQ: 0.6666", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_08_08_2_panel.png"),
  panel_card("#8 Slide_08_08_1", "Dice: 0.8227 | IoU: 0.6988 | AJI: 0.6269 | PQ: 0.6634", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#9 Slide_01_01_3", "Dice: 0.7286 | IoU: 0.5731 | AJI: 0.5731 | PQ: 0.6561", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_3_panel.png"),
  panel_card("#10 Slide_03_03_2", "Dice: 0.8068 | IoU: 0.6762 | AJI: 0.6718 | PQ: 0.6557", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_2_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.4563 | IoU: 0.2956 | AJI: 0.2956 | PQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_04_04_3", "Dice: 0.1462 | IoU: 0.0789 | AJI: 0.0789 | PQ: 0.1943", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#3 Slide_06_06_3", "Dice: 0.3996 | IoU: 0.2497 | AJI: 0.2232 | PQ: 0.2123", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#4 Slide_01_01_5", "Dice: 0.5644 | IoU: 0.3931 | AJI: 0.3748 | PQ: 0.2872", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#5 Slide_04_04_2", "Dice: 0.5812 | IoU: 0.4096 | AJI: 0.3810 | PQ: 0.3588", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#6 Slide_01_01_6", "Dice: 0.4854 | IoU: 0.3205 | AJI: 0.3205 | PQ: 0.3970", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_01_01_6_panel.png"),
  panel_card("#7 Slide_06_06_2", "Dice: 0.7163 | IoU: 0.5580 | AJI: 0.4669 | PQ: 0.4146", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_06_06_2_panel.png"),
  panel_card("#8 Slide_04_04_6", "Dice: 0.6548 | IoU: 0.4868 | AJI: 0.4868 | PQ: 0.4430", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_04_04_6_panel.png"),
  panel_card("#9 Slide_03_03_4", "Dice: 0.5031 | IoU: 0.3361 | AJI: 0.3361 | PQ: 0.4614", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_03_03_4_panel.png"),
  panel_card("#10 Slide_11_11_2", "Dice: 0.5981 | IoU: 0.4267 | AJI: 0.3983 | PQ: 0.4674", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/tnbc/predictions/Slide_11_11_2_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5", "Off Dice: 0.9287 | IoU: 0.8669 | AJI: 0.8669 | BPQ: 0.8691 | CPQ: 0.8843", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#2 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9162 | IoU: 0.8453 | AJI: 0.8453 | BPQ: 0.8409 | CPQ: 0.8409", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#3 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.9031 | IoU: 0.8233 | AJI: 0.8233 | BPQ: 0.8309 | CPQ: 0.8309", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#4 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9134 | IoU: 0.8406 | AJI: 0.8368 | BPQ: 0.8278 | CPQ: 0.8278", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#5 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4", "Off Dice: 0.9086 | IoU: 0.8324 | AJI: 0.8324 | BPQ: 0.8226 | CPQ: 0.8226", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#6 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8849 | IoU: 0.7936 | AJI: 0.7603 | BPQ: 0.7571 | CPQ: 0.8192", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#7 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.8913 | IoU: 0.8040 | AJI: 0.8040 | BPQ: 0.8019 | CPQ: 0.8019", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#8 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.8969 | IoU: 0.8130 | AJI: 0.8122 | BPQ: 0.7919 | CPQ: 0.7919", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#9 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001", "Off Dice: 0.9002 | IoU: 0.8185 | AJI: 0.7852 | BPQ: 0.7914 | CPQ: 0.7914", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001_monusac_panel.png"),
  panel_card("#10 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7", "Off Dice: 0.9036 | IoU: 0.8241 | AJI: 0.7876 | BPQ: 0.7902 | CPQ: 0.7902", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_7_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2", "Off Dice: 0.7957 | IoU: 0.6608 | AJI: 0.6608 | BPQ: 0.4947 | CPQ: 0.0000", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3", "Off Dice: 0.3781 | IoU: 0.2331 | AJI: 0.2331 | BPQ: 0.1682 | CPQ: 0.0757", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#3 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.5236 | IoU: 0.3547 | AJI: 0.2959 | BPQ: 0.2172 | CPQ: 0.1126", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#4 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6", "Off Dice: 0.8375 | IoU: 0.7204 | AJI: 0.6502 | BPQ: 0.6200 | CPQ: 0.1447", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png"),
  panel_card("#5 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8008 | IoU: 0.6678 | AJI: 0.6590 | BPQ: 0.5685 | CPQ: 0.1517", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#6 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3", "Off Dice: 0.7376 | IoU: 0.5843 | AJI: 0.5843 | BPQ: 0.4525 | CPQ: 0.1533", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#7 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.3962 | IoU: 0.2470 | AJI: 0.2265 | BPQ: 0.2363 | CPQ: 0.1610", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#8 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.7957 | IoU: 0.6606 | AJI: 0.4615 | BPQ: 0.4356 | CPQ: 0.1929", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#9 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8626 | IoU: 0.7584 | AJI: 0.7575 | BPQ: 0.6564 | CPQ: 0.2017", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#10 TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003", "Off Dice: 0.7581 | IoU: 0.6104 | AJI: 0.5960 | BPQ: 0.5264 | CPQ: 0.2152", "eval_results/multitask/mt_sdenet_transunet_l12_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png")
)

=== 16. `mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr` (Mean PQ: `0.6016`)

_Summary PQ_ — GLaS: `0.5854` · MoNuSeg: `0.6272` · TNBC: `0.4913` · MoNuSAC Official Binary_PQ: `0.7007` · MoNuSAC Official Class_PQ: `0.6032`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_31", "Dice: 0.9626 | IoU: 0.9279 | AJI: 0.9279 | PQ: 0.9251", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_31_panel.png"),
  panel_card("#2 testA_50", "Dice: 0.9624 | IoU: 0.9275 | AJI: 0.9275 | PQ: 0.9175", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_50_panel.png"),
  panel_card("#3 testA_52", "Dice: 0.9664 | IoU: 0.9350 | AJI: 0.9350 | PQ: 0.9150", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_52_panel.png"),
  panel_card("#4 testA_30", "Dice: 0.9602 | IoU: 0.9235 | AJI: 0.9235 | PQ: 0.9070", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_30_panel.png"),
  panel_card("#5 testB_5", "Dice: 0.9666 | IoU: 0.9354 | AJI: 0.9354 | PQ: 0.9013", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_5_panel.png"),
  panel_card("#6 testA_35", "Dice: 0.9752 | IoU: 0.9516 | AJI: 0.9516 | PQ: 0.8968", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_35_panel.png"),
  panel_card("#7 testA_44", "Dice: 0.9768 | IoU: 0.9546 | AJI: 0.9546 | PQ: 0.8921", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_44_panel.png"),
  panel_card("#8 testA_58", "Dice: 0.9672 | IoU: 0.9365 | AJI: 0.9365 | PQ: 0.8892", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_58_panel.png"),
  panel_card("#9 testA_57", "Dice: 0.9799 | IoU: 0.9606 | AJI: 0.7331 | PQ: 0.8832", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_57_panel.png"),
  panel_card("#10 testA_53", "Dice: 0.9430 | IoU: 0.8921 | AJI: 0.8921 | PQ: 0.8715", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_53_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.8029 | IoU: 0.6707 | AJI: 0.0885 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7463 | IoU: 0.5952 | AJI: 0.1207 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.4639 | IoU: 0.3020 | AJI: 0.1937 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testB_1", "Dice: 0.6511 | IoU: 0.4827 | AJI: 0.3674 | PQ: 0.0582", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_1_panel.png"),
  panel_card("#5 testA_1", "Dice: 0.8338 | IoU: 0.7150 | AJI: 0.1993 | PQ: 0.1222", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_1_panel.png"),
  panel_card("#6 testA_14", "Dice: 0.8115 | IoU: 0.6829 | AJI: 0.2414 | PQ: 0.1298", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_14_panel.png"),
  panel_card("#7 testA_38", "Dice: 0.8467 | IoU: 0.7341 | AJI: 0.7341 | PQ: 0.1486", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_38_panel.png"),
  panel_card("#8 testB_6", "Dice: 0.8375 | IoU: 0.7205 | AJI: 0.4477 | PQ: 0.1727", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_6_panel.png"),
  panel_card("#9 testA_26", "Dice: 0.7707 | IoU: 0.6269 | AJI: 0.6269 | PQ: 0.2163", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_26_panel.png"),
  panel_card("#10 testA_15", "Dice: 0.6621 | IoU: 0.4949 | AJI: 0.3545 | PQ: 0.2288", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_15_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8761 | IoU: 0.7795 | AJI: 0.7170 | PQ: 0.7004", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8463 | IoU: 0.7335 | AJI: 0.6898 | PQ: 0.6791", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-44-2665-01B-06-BS6", "Dice: 0.8466 | IoU: 0.7341 | AJI: 0.6643 | PQ: 0.6742", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#4 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8432 | IoU: 0.7289 | AJI: 0.6818 | PQ: 0.6654", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8422 | IoU: 0.7275 | AJI: 0.6792 | PQ: 0.6589", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8223 | IoU: 0.6982 | AJI: 0.6418 | PQ: 0.6405", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png"),
  panel_card("#7 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8219 | IoU: 0.6976 | AJI: 0.6798 | PQ: 0.6393", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7676 | IoU: 0.6229 | AJI: 0.5802 | PQ: 0.5325", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8016 | IoU: 0.6688 | AJI: 0.5785 | PQ: 0.5459", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8072 | IoU: 0.6767 | AJI: 0.5821 | PQ: 0.5734", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8081 | IoU: 0.6781 | AJI: 0.6277 | PQ: 0.6023", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-69-7764-01A-01-TS1", "Dice: 0.8068 | IoU: 0.6762 | AJI: 0.6342 | PQ: 0.6116", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8611 | IoU: 0.7560 | AJI: 0.6478 | PQ: 0.6198", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8487 | IoU: 0.7371 | AJI: 0.6583 | PQ: 0.6378", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8704 | IoU: 0.7705 | AJI: 0.7387 | PQ: 0.7156", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_11_11_1", "Dice: 0.8673 | IoU: 0.7656 | AJI: 0.7261 | PQ: 0.7054", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#3 Slide_04_04_1", "Dice: 0.8857 | IoU: 0.7948 | AJI: 0.7047 | PQ: 0.7003", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#4 Slide_01_01_2", "Dice: 0.8751 | IoU: 0.7780 | AJI: 0.6328 | PQ: 0.6920", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#5 Slide_02_02_3", "Dice: 0.8361 | IoU: 0.7184 | AJI: 0.6750 | PQ: 0.6784", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#6 Slide_01_01_4", "Dice: 0.7862 | IoU: 0.6477 | AJI: 0.6320 | PQ: 0.6551", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#7 Slide_10_10_1", "Dice: 0.8453 | IoU: 0.7320 | AJI: 0.6348 | PQ: 0.6528", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_1_panel.png"),
  panel_card("#8 Slide_08_08_1", "Dice: 0.8060 | IoU: 0.6750 | AJI: 0.6417 | PQ: 0.6507", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#9 Slide_07_07_1", "Dice: 0.8113 | IoU: 0.6825 | AJI: 0.6560 | PQ: 0.6389", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_07_07_1_panel.png"),
  panel_card("#10 Slide_05_05_3", "Dice: 0.8520 | IoU: 0.7422 | AJI: 0.7167 | PQ: 0.6385", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_05_05_3_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_04_04_5", "Dice: 0.1903 | IoU: 0.1051 | AJI: 0.1051 | PQ: 0.0000", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#2 Slide_04_04_2", "Dice: 0.2445 | IoU: 0.1393 | AJI: 0.1393 | PQ: 0.1095", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#3 Slide_04_04_3", "Dice: 0.4356 | IoU: 0.2784 | AJI: 0.2575 | PQ: 0.1171", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#4 Slide_09_09_6", "Dice: 0.1324 | IoU: 0.0709 | AJI: 0.0709 | PQ: 0.1256", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#5 Slide_06_06_3", "Dice: 0.4078 | IoU: 0.2562 | AJI: 0.2329 | PQ: 0.1984", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#6 Slide_10_10_4", "Dice: 0.3603 | IoU: 0.2197 | AJI: 0.1899 | PQ: 0.2101", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#7 Slide_03_03_4", "Dice: 0.4714 | IoU: 0.3084 | AJI: 0.2606 | PQ: 0.2279", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_4_panel.png"),
  panel_card("#8 Slide_04_04_7", "Dice: 0.4172 | IoU: 0.2636 | AJI: 0.2393 | PQ: 0.2330", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#9 Slide_01_01_6", "Dice: 0.5695 | IoU: 0.3981 | AJI: 0.3981 | PQ: 0.2517", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_6_panel.png"),
  panel_card("#10 Slide_01_01_5", "Dice: 0.2234 | IoU: 0.1258 | AJI: 0.1258 | PQ: 0.3019", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_5_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.9130 | IoU: 0.8399 | AJI: 0.8399 | BPQ: 0.8419 | CPQ: 0.8419", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5", "Off Dice: 0.9207 | IoU: 0.8531 | AJI: 0.8528 | BPQ: 0.8505 | CPQ: 0.8412", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#3 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.9127 | IoU: 0.8394 | AJI: 0.8394 | BPQ: 0.8379 | CPQ: 0.8379", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#4 TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002", "Off Dice: 0.9117 | IoU: 0.8377 | AJI: 0.8303 | BPQ: 0.8258 | CPQ: 0.8371", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-55-7570-01Z-00-DX1_TCGA-55-7570-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#5 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9105 | IoU: 0.8357 | AJI: 0.8357 | BPQ: 0.8312 | CPQ: 0.8312", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#6 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9098 | IoU: 0.8346 | AJI: 0.8286 | BPQ: 0.8304 | CPQ: 0.8304", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#7 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.9013 | IoU: 0.8204 | AJI: 0.8204 | BPQ: 0.8292 | CPQ: 0.8292", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#8 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9120 | IoU: 0.8382 | AJI: 0.8345 | BPQ: 0.8247 | CPQ: 0.8247", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#9 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4", "Off Dice: 0.8996 | IoU: 0.8175 | AJI: 0.8175 | BPQ: 0.8174 | CPQ: 0.8174", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#10 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8785 | IoU: 0.7834 | AJI: 0.7576 | BPQ: 0.7468 | CPQ: 0.8124", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8634 | IoU: 0.7596 | AJI: 0.7590 | BPQ: 0.6855 | CPQ: 0.0646", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.5699 | IoU: 0.3985 | AJI: 0.2836 | BPQ: 0.2206 | CPQ: 0.1149", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#3 TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003", "Off Dice: 0.6434 | IoU: 0.4742 | AJI: 0.4734 | BPQ: 0.3891 | CPQ: 0.1654", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#4 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5", "Off Dice: 0.9422 | IoU: 0.8908 | AJI: 0.8845 | BPQ: 0.8847 | CPQ: 0.1760", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#5 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.7628 | IoU: 0.6165 | AJI: 0.5899 | BPQ: 0.6335 | CPQ: 0.2034", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#6 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1", "Off Dice: 0.8693 | IoU: 0.7689 | AJI: 0.6538 | BPQ: 0.6362 | CPQ: 0.2129", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#7 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8623 | IoU: 0.7579 | AJI: 0.7565 | BPQ: 0.7639 | CPQ: 0.2214", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#8 TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003", "Off Dice: 0.8442 | IoU: 0.7305 | AJI: 0.6770 | BPQ: 0.6671 | CPQ: 0.2223", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003_monusac_panel.png"),
  panel_card("#9 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9316 | IoU: 0.8720 | AJI: 0.8720 | BPQ: 0.8711 | CPQ: 0.2227", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#10 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3", "Off Dice: 0.6714 | IoU: 0.5053 | AJI: 0.4240 | BPQ: 0.3276 | CPQ: 0.2252", "eval_results/multitask/mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png")
)

=== 17. `mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive` (Mean PQ: `0.6011`)

_Summary PQ_ — GLaS: `0.5548` · MoNuSeg: `0.6255` · TNBC: `0.5154` · MoNuSAC Official Binary_PQ: `0.6934` · MoNuSAC Official Class_PQ: `0.6166`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_2", "Dice: 0.9685 | IoU: 0.9389 | AJI: 0.9389 | PQ: 0.9375", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_2_panel.png"),
  panel_card("#2 testA_4", "Dice: 0.9675 | IoU: 0.9370 | AJI: 0.9370 | PQ: 0.9080", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_4_panel.png"),
  panel_card("#3 testA_35", "Dice: 0.9759 | IoU: 0.9529 | AJI: 0.7966 | PQ: 0.8703", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_35_panel.png"),
  panel_card("#4 testA_47", "Dice: 0.9634 | IoU: 0.9294 | AJI: 0.9294 | PQ: 0.8625", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_47_panel.png"),
  panel_card("#5 testA_58", "Dice: 0.9653 | IoU: 0.9329 | AJI: 0.9000 | PQ: 0.8531", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_58_panel.png"),
  panel_card("#6 testB_18", "Dice: 0.9542 | IoU: 0.9125 | AJI: 0.9125 | PQ: 0.8498", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_18_panel.png"),
  panel_card("#7 testA_52", "Dice: 0.9682 | IoU: 0.9384 | AJI: 0.8410 | PQ: 0.8464", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_52_panel.png"),
  panel_card("#8 testA_56", "Dice: 0.9552 | IoU: 0.9142 | AJI: 0.9142 | PQ: 0.8449", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_56_panel.png"),
  panel_card("#9 testA_50", "Dice: 0.9540 | IoU: 0.9120 | AJI: 0.7185 | PQ: 0.8387", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_50_panel.png"),
  panel_card("#10 testB_5", "Dice: 0.9664 | IoU: 0.9350 | AJI: 0.9350 | PQ: 0.8355", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_5_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7725 | IoU: 0.6293 | AJI: 0.0811 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.8257 | IoU: 0.7032 | AJI: 0.1089 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.5366 | IoU: 0.3667 | AJI: 0.2853 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testA_1", "Dice: 0.9010 | IoU: 0.8198 | AJI: 0.1192 | PQ: 0.1199", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_1_panel.png"),
  panel_card("#5 testB_6", "Dice: 0.8614 | IoU: 0.7566 | AJI: 0.2762 | PQ: 0.1453", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_6_panel.png"),
  panel_card("#6 testA_15", "Dice: 0.5782 | IoU: 0.4067 | AJI: 0.2977 | PQ: 0.2004", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_15_panel.png"),
  panel_card("#7 testB_15", "Dice: 0.8041 | IoU: 0.6724 | AJI: 0.1503 | PQ: 0.2231", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_15_panel.png"),
  panel_card("#8 testB_1", "Dice: 0.7597 | IoU: 0.6125 | AJI: 0.3636 | PQ: 0.2363", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_1_panel.png"),
  panel_card("#9 testA_49", "Dice: 0.8278 | IoU: 0.7061 | AJI: 0.4320 | PQ: 0.2492", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testA_49_panel.png"),
  panel_card("#10 testB_2", "Dice: 0.9007 | IoU: 0.8194 | AJI: 0.1970 | PQ: 0.2689", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/glas/predictions/testB_2_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8775 | IoU: 0.7817 | AJI: 0.7173 | PQ: 0.6878", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8513 | IoU: 0.7411 | AJI: 0.7060 | PQ: 0.6864", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8429 | IoU: 0.7285 | AJI: 0.6860 | PQ: 0.6678", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-44-2665-01B-06-BS6", "Dice: 0.8390 | IoU: 0.7227 | AJI: 0.6556 | PQ: 0.6643", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#5 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8419 | IoU: 0.7270 | AJI: 0.6777 | PQ: 0.6560", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#6 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8445 | IoU: 0.7309 | AJI: 0.6651 | PQ: 0.6406", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png"),
  panel_card("#7 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8263 | IoU: 0.7041 | AJI: 0.6426 | PQ: 0.6368", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7728 | IoU: 0.6297 | AJI: 0.5611 | PQ: 0.5404", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.8031 | IoU: 0.6710 | AJI: 0.5499 | PQ: 0.5526", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.8023 | IoU: 0.6698 | AJI: 0.5820 | PQ: 0.5674", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-69-7764-01A-01-TS1", "Dice: 0.8050 | IoU: 0.6737 | AJI: 0.6245 | PQ: 0.6048", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8156 | IoU: 0.6887 | AJI: 0.6323 | PQ: 0.6091", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8612 | IoU: 0.7563 | AJI: 0.6476 | PQ: 0.6201", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8165 | IoU: 0.6899 | AJI: 0.6705 | PQ: 0.6233", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_1", "Dice: 0.8762 | IoU: 0.7796 | AJI: 0.7473 | PQ: 0.7407", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#2 Slide_11_11_1", "Dice: 0.8633 | IoU: 0.7595 | AJI: 0.7108 | PQ: 0.7004", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#3 Slide_01_01_2", "Dice: 0.8781 | IoU: 0.7827 | AJI: 0.6698 | PQ: 0.6977", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#4 Slide_06_06_1", "Dice: 0.8338 | IoU: 0.7149 | AJI: 0.6754 | PQ: 0.6781", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_1_panel.png"),
  panel_card("#5 Slide_02_02_3", "Dice: 0.8484 | IoU: 0.7366 | AJI: 0.6892 | PQ: 0.6756", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#6 Slide_04_04_1", "Dice: 0.8626 | IoU: 0.7583 | AJI: 0.6895 | PQ: 0.6579", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#7 Slide_03_03_1", "Dice: 0.7887 | IoU: 0.6511 | AJI: 0.6288 | PQ: 0.6570", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#8 Slide_04_04_8", "Dice: 0.8507 | IoU: 0.7402 | AJI: 0.6321 | PQ: 0.6447", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_8_panel.png"),
  panel_card("#9 Slide_02_02_2", "Dice: 0.7926 | IoU: 0.6564 | AJI: 0.6440 | PQ: 0.6413", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_02_02_2_panel.png"),
  panel_card("#10 Slide_01_01_4", "Dice: 0.8112 | IoU: 0.6824 | AJI: 0.6440 | PQ: 0.6398", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_4_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.1241 | IoU: 0.0662 | AJI: 0.0662 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_04_04_3", "Dice: 0.1310 | IoU: 0.0701 | AJI: 0.0529 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#3 Slide_04_04_5", "Dice: 0.2689 | IoU: 0.1554 | AJI: 0.1554 | PQ: 0.0823", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#4 Slide_04_04_2", "Dice: 0.2329 | IoU: 0.1318 | AJI: 0.1216 | PQ: 0.1017", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#5 Slide_10_10_4", "Dice: 0.2731 | IoU: 0.1582 | AJI: 0.1576 | PQ: 0.1088", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#6 Slide_01_01_5", "Dice: 0.4352 | IoU: 0.2781 | AJI: 0.2781 | PQ: 0.2371", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#7 Slide_04_04_7", "Dice: 0.4147 | IoU: 0.2616 | AJI: 0.2581 | PQ: 0.2705", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#8 Slide_06_06_3", "Dice: 0.6026 | IoU: 0.4312 | AJI: 0.3785 | PQ: 0.3732", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#9 Slide_11_11_2", "Dice: 0.6337 | IoU: 0.4639 | AJI: 0.4378 | PQ: 0.4596", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_11_11_2_panel.png"),
  panel_card("#10 Slide_04_04_6", "Dice: 0.6727 | IoU: 0.5068 | AJI: 0.5033 | PQ: 0.4620", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/tnbc/predictions/Slide_04_04_6_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5", "Off Dice: 0.9447 | IoU: 0.8952 | AJI: 0.8898 | BPQ: 0.8893 | CPQ: 0.8893", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#2 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9262 | IoU: 0.8626 | AJI: 0.8626 | BPQ: 0.8591 | CPQ: 0.8591", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9203 | IoU: 0.8524 | AJI: 0.8461 | BPQ: 0.8478 | CPQ: 0.8478", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#4 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4", "Off Dice: 0.9047 | IoU: 0.8260 | AJI: 0.8260 | BPQ: 0.8257 | CPQ: 0.8257", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#5 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5", "Off Dice: 0.9106 | IoU: 0.8359 | AJI: 0.8359 | BPQ: 0.8102 | CPQ: 0.8252", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#6 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9059 | IoU: 0.8279 | AJI: 0.8279 | BPQ: 0.8216 | CPQ: 0.8216", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#7 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.8950 | IoU: 0.8099 | AJI: 0.8099 | BPQ: 0.8161 | CPQ: 0.8161", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#8 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.9011 | IoU: 0.8200 | AJI: 0.8200 | BPQ: 0.8098 | CPQ: 0.8098", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#9 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.8912 | IoU: 0.8038 | AJI: 0.8038 | BPQ: 0.8091 | CPQ: 0.8091", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#10 TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001", "Off Dice: 0.8909 | IoU: 0.8033 | AJI: 0.7985 | BPQ: 0.7921 | CPQ: 0.7877", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_001_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2", "Off Dice: 0.8298 | IoU: 0.7092 | AJI: 0.7092 | BPQ: 0.6185 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MH-A55W-01Z-00-DX1_TCGA-MH-A55W-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#2 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8906 | IoU: 0.8028 | AJI: 0.8027 | BPQ: 0.7245 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.7021 | IoU: 0.5409 | AJI: 0.2730 | BPQ: 0.0814 | CPQ: 0.0295", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#4 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2", "Off Dice: 0.9004 | IoU: 0.8189 | AJI: 0.8165 | BPQ: 0.6739 | CPQ: 0.1377", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#5 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.6883 | IoU: 0.5248 | AJI: 0.4405 | BPQ: 0.6116 | CPQ: 0.1575", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#6 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.7348 | IoU: 0.5808 | AJI: 0.4700 | BPQ: 0.4172 | CPQ: 0.1778", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#7 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.8772 | IoU: 0.7812 | AJI: 0.6183 | BPQ: 0.5782 | CPQ: 0.1887", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#8 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3", "Off Dice: 0.8450 | IoU: 0.7316 | AJI: 0.7219 | BPQ: 0.6892 | CPQ: 0.2250", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#9 TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004", "Off Dice: 0.8379 | IoU: 0.7210 | AJI: 0.7094 | BPQ: 0.6368 | CPQ: 0.2401", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#10 TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003", "Off Dice: 0.7504 | IoU: 0.6005 | AJI: 0.5940 | BPQ: 0.5557 | CPQ: 0.2722", "eval_results/multitask/mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive/monusac/predictions/TCGA-EW-A6SB-01Z-00-DX1_TCGA-EW-A6SB-01Z-00-DX1_003_monusac_panel.png")
)

=== 18. `mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr` (Mean PQ: `0.5960`)

_Summary PQ_ — GLaS: `0.5818` · MoNuSeg: `0.5823` · TNBC: `0.5030` · MoNuSAC Official Binary_PQ: `0.6922` · MoNuSAC Official Class_PQ: `0.6207`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_31", "Dice: 0.9726 | IoU: 0.9467 | AJI: 0.9467 | PQ: 0.9442", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_31_panel.png"),
  panel_card("#2 testA_35", "Dice: 0.9731 | IoU: 0.9475 | AJI: 0.9475 | PQ: 0.9431", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_35_panel.png"),
  panel_card("#3 testA_47", "Dice: 0.9636 | IoU: 0.9298 | AJI: 0.9298 | PQ: 0.9360", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_47_panel.png"),
  panel_card("#4 testA_20", "Dice: 0.9640 | IoU: 0.9306 | AJI: 0.9306 | PQ: 0.9314", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_20_panel.png"),
  panel_card("#5 testA_43", "Dice: 0.9669 | IoU: 0.9359 | AJI: 0.8685 | PQ: 0.8991", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_43_panel.png"),
  panel_card("#6 testB_5", "Dice: 0.9645 | IoU: 0.9314 | AJI: 0.9314 | PQ: 0.8927", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_5_panel.png"),
  panel_card("#7 testA_58", "Dice: 0.9660 | IoU: 0.9342 | AJI: 0.8995 | PQ: 0.8839", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_58_panel.png"),
  panel_card("#8 testA_44", "Dice: 0.9732 | IoU: 0.9477 | AJI: 0.9477 | PQ: 0.8739", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_44_panel.png"),
  panel_card("#9 testA_52", "Dice: 0.9665 | IoU: 0.9353 | AJI: 0.8517 | PQ: 0.8642", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_52_panel.png"),
  panel_card("#10 testA_50", "Dice: 0.9527 | IoU: 0.9098 | AJI: 0.9077 | PQ: 0.8571", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_50_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7310 | IoU: 0.5760 | AJI: 0.0811 | PQ: 0.0000", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7300 | IoU: 0.5748 | AJI: 0.1088 | PQ: 0.0000", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.3968 | IoU: 0.2475 | AJI: 0.1823 | PQ: 0.0710", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testA_1", "Dice: 0.8541 | IoU: 0.7454 | AJI: 0.1230 | PQ: 0.0747", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_1_panel.png"),
  panel_card("#5 testB_15", "Dice: 0.7706 | IoU: 0.6269 | AJI: 0.1413 | PQ: 0.0974", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_15_panel.png"),
  panel_card("#6 testB_12", "Dice: 0.8356 | IoU: 0.7177 | AJI: 0.1555 | PQ: 0.1294", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_12_panel.png"),
  panel_card("#7 testA_38", "Dice: 0.6884 | IoU: 0.5249 | AJI: 0.5249 | PQ: 0.1722", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_38_panel.png"),
  panel_card("#8 testA_15", "Dice: 0.6592 | IoU: 0.4917 | AJI: 0.3579 | PQ: 0.2476", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_15_panel.png"),
  panel_card("#9 testB_1", "Dice: 0.4930 | IoU: 0.3271 | AJI: 0.3271 | PQ: 0.2531", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testB_1_panel.png"),
  panel_card("#10 testA_59", "Dice: 0.9456 | IoU: 0.8968 | AJI: 0.3296 | PQ: 0.2576", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/glas/predictions/testA_59_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-44-2665-01B-06-BS6", "Dice: 0.8423 | IoU: 0.7275 | AJI: 0.6504 | PQ: 0.6621", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8370 | IoU: 0.7196 | AJI: 0.6888 | PQ: 0.6584", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8271 | IoU: 0.7052 | AJI: 0.6618 | PQ: 0.6442", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#4 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8586 | IoU: 0.7522 | AJI: 0.6394 | PQ: 0.6196", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#5 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8208 | IoU: 0.6961 | AJI: 0.6352 | PQ: 0.6195", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#6 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.7903 | IoU: 0.6533 | AJI: 0.6071 | PQ: 0.6173", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png"),
  panel_card("#7 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8138 | IoU: 0.6861 | AJI: 0.6273 | PQ: 0.6044", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.6617 | IoU: 0.4945 | AJI: 0.4787 | PQ: 0.4266", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#2 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.7684 | IoU: 0.6239 | AJI: 0.5311 | PQ: 0.5008", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.7611 | IoU: 0.6144 | AJI: 0.5367 | PQ: 0.5119", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.7434 | IoU: 0.5917 | AJI: 0.5741 | PQ: 0.5164", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#5 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8046 | IoU: 0.6731 | AJI: 0.6042 | PQ: 0.5787", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.8090 | IoU: 0.6793 | AJI: 0.6232 | PQ: 0.5961", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#7 TCGA-69-7764-01A-01-TS1", "Dice: 0.8023 | IoU: 0.6698 | AJI: 0.6238 | PQ: 0.5961", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_11_11_1", "Dice: 0.8830 | IoU: 0.7905 | AJI: 0.7242 | PQ: 0.7123", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#2 Slide_09_09_1", "Dice: 0.8502 | IoU: 0.7395 | AJI: 0.7094 | PQ: 0.6827", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#3 Slide_04_04_1", "Dice: 0.8750 | IoU: 0.7778 | AJI: 0.6659 | PQ: 0.6496", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#4 Slide_03_03_2", "Dice: 0.7961 | IoU: 0.6613 | AJI: 0.6414 | PQ: 0.6450", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_2_panel.png"),
  panel_card("#5 Slide_09_09_5", "Dice: 0.8133 | IoU: 0.6854 | AJI: 0.6850 | PQ: 0.6404", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_5_panel.png"),
  panel_card("#6 Slide_02_02_3", "Dice: 0.8370 | IoU: 0.7198 | AJI: 0.6533 | PQ: 0.6356", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_02_02_3_panel.png"),
  panel_card("#7 Slide_09_09_3", "Dice: 0.7844 | IoU: 0.6453 | AJI: 0.6453 | PQ: 0.6341", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_3_panel.png"),
  panel_card("#8 Slide_01_01_2", "Dice: 0.8778 | IoU: 0.7822 | AJI: 0.5709 | PQ: 0.6278", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_2_panel.png"),
  panel_card("#9 Slide_08_08_1", "Dice: 0.7897 | IoU: 0.6525 | AJI: 0.5689 | PQ: 0.6240", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#10 Slide_09_09_2", "Dice: 0.8114 | IoU: 0.6826 | AJI: 0.6575 | PQ: 0.6222", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_2_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.3261 | IoU: 0.1948 | AJI: 0.1948 | PQ: 0.0000", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_10_10_4", "Dice: 0.3444 | IoU: 0.2081 | AJI: 0.1377 | PQ: 0.1146", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#3 Slide_04_04_3", "Dice: 0.4457 | IoU: 0.2868 | AJI: 0.2868 | PQ: 0.1327", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#4 Slide_06_06_3", "Dice: 0.4294 | IoU: 0.2734 | AJI: 0.2445 | PQ: 0.1973", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#5 Slide_01_01_5", "Dice: 0.3700 | IoU: 0.2270 | AJI: 0.2270 | PQ: 0.2780", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#6 Slide_06_06_2", "Dice: 0.6578 | IoU: 0.4901 | AJI: 0.4256 | PQ: 0.3373", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_06_06_2_panel.png"),
  panel_card("#7 Slide_03_03_4", "Dice: 0.4770 | IoU: 0.3132 | AJI: 0.3132 | PQ: 0.3804", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_03_03_4_panel.png"),
  panel_card("#8 Slide_04_04_5", "Dice: 0.6308 | IoU: 0.4607 | AJI: 0.4607 | PQ: 0.3877", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#9 Slide_04_04_6", "Dice: 0.6082 | IoU: 0.4370 | AJI: 0.4206 | PQ: 0.4093", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_04_04_6_panel.png"),
  panel_card("#10 Slide_11_11_3", "Dice: 0.6904 | IoU: 0.5272 | AJI: 0.4266 | PQ: 0.4248", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/tnbc/predictions/Slide_11_11_3_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9328 | IoU: 0.8741 | AJI: 0.8741 | BPQ: 0.8727 | CPQ: 0.8727", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4", "Off Dice: 0.9202 | IoU: 0.8523 | AJI: 0.8523 | BPQ: 0.8446 | CPQ: 0.8446", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.9065 | IoU: 0.8291 | AJI: 0.8232 | BPQ: 0.8239 | CPQ: 0.8239", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#4 TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002", "Off Dice: 0.9007 | IoU: 0.8193 | AJI: 0.8193 | BPQ: 0.8171 | CPQ: 0.8171", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-55-7573-01Z-00-DX1_TCGA-55-7573-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#5 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9107 | IoU: 0.8360 | AJI: 0.8332 | BPQ: 0.8118 | CPQ: 0.8118", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#6 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.8913 | IoU: 0.8040 | AJI: 0.8040 | BPQ: 0.8088 | CPQ: 0.8088", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#7 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8797 | IoU: 0.7853 | AJI: 0.7345 | BPQ: 0.7188 | CPQ: 0.8047", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#8 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.8981 | IoU: 0.8150 | AJI: 0.8150 | BPQ: 0.8013 | CPQ: 0.8013", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#9 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001", "Off Dice: 0.9005 | IoU: 0.8190 | AJI: 0.7783 | BPQ: 0.7888 | CPQ: 0.7888", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001_monusac_panel.png"),
  panel_card("#10 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.8942 | IoU: 0.8087 | AJI: 0.8084 | BPQ: 0.7878 | CPQ: 0.7878", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3", "Off Dice: 0.4614 | IoU: 0.2999 | AJI: 0.2896 | BPQ: 0.2801 | CPQ: 0.0000", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#2 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8810 | IoU: 0.7872 | AJI: 0.7863 | BPQ: 0.7064 | CPQ: 0.0000", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.6342 | IoU: 0.4643 | AJI: 0.3106 | BPQ: 0.1213 | CPQ: 0.0544", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#4 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2", "Off Dice: 0.8968 | IoU: 0.8130 | AJI: 0.5782 | BPQ: 0.3776 | CPQ: 0.0924", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#5 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002", "Off Dice: 0.3605 | IoU: 0.2199 | AJI: 0.1820 | BPQ: 0.2157 | CPQ: 0.1048", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_002_monusac_panel.png"),
  panel_card("#6 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.8355 | IoU: 0.7175 | AJI: 0.7051 | BPQ: 0.6718 | CPQ: 0.1666", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#7 TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001", "Off Dice: 0.7608 | IoU: 0.6140 | AJI: 0.5954 | BPQ: 0.4957 | CPQ: 0.1695", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-MP-A4T7-01Z-00-DX1_TCGA-MP-A4T7-01Z-00-DX1_001_monusac_panel.png"),
  panel_card("#8 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6", "Off Dice: 0.8486 | IoU: 0.7370 | AJI: 0.6173 | BPQ: 0.6165 | CPQ: 0.1857", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_6_monusac_panel.png"),
  panel_card("#9 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1", "Off Dice: 0.8582 | IoU: 0.7517 | AJI: 0.6432 | BPQ: 0.6224 | CPQ: 0.2072", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_1_monusac_panel.png"),
  panel_card("#10 TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003", "Off Dice: 0.8559 | IoU: 0.7481 | AJI: 0.6750 | BPQ: 0.6668 | CPQ: 0.2221", "eval_results/multitask/mt_gm_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr/monusac/predictions/TCGA-49-6743-01Z-00-DX2_TCGA-49-6743-01Z-00-DX2_003_monusac_panel.png")
)

=== 19. `mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr` (Mean PQ: `0.5722`)

_Summary PQ_ — GLaS: `0.5109` · MoNuSeg: `0.6073` · TNBC: `0.5236` · MoNuSAC Official Binary_PQ: `0.6790` · MoNuSAC Official Class_PQ: `0.5402`

==== GLaS (80 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testA_35", "Dice: 0.9716 | IoU: 0.9447 | AJI: 0.9447 | PQ: 0.9147", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_35_panel.png"),
  panel_card("#2 testA_50", "Dice: 0.9495 | IoU: 0.9038 | AJI: 0.9038 | PQ: 0.8967", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_50_panel.png"),
  panel_card("#3 testA_52", "Dice: 0.9651 | IoU: 0.9325 | AJI: 0.8480 | PQ: 0.8649", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_52_panel.png"),
  panel_card("#4 testA_56", "Dice: 0.9592 | IoU: 0.9216 | AJI: 0.9216 | PQ: 0.8536", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_56_panel.png"),
  panel_card("#5 testA_53", "Dice: 0.9278 | IoU: 0.8654 | AJI: 0.8654 | PQ: 0.8497", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_53_panel.png"),
  panel_card("#6 testA_36", "Dice: 0.9573 | IoU: 0.9180 | AJI: 0.9180 | PQ: 0.8410", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_36_panel.png"),
  panel_card("#7 testA_58", "Dice: 0.9637 | IoU: 0.9299 | AJI: 0.8531 | PQ: 0.8093", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_58_panel.png"),
  panel_card("#8 testA_30", "Dice: 0.9563 | IoU: 0.9163 | AJI: 0.8492 | PQ: 0.7908", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_30_panel.png"),
  panel_card("#9 testA_47", "Dice: 0.9516 | IoU: 0.9077 | AJI: 0.5780 | PQ: 0.7895", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_47_panel.png"),
  panel_card("#10 testB_5", "Dice: 0.9565 | IoU: 0.9166 | AJI: 0.6230 | PQ: 0.7846", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_5_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 testB_9", "Dice: 0.7555 | IoU: 0.6071 | AJI: 0.0795 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_9_panel.png"),
  panel_card("#2 testB_16", "Dice: 0.7537 | IoU: 0.6047 | AJI: 0.0994 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_16_panel.png"),
  panel_card("#3 testB_14", "Dice: 0.6307 | IoU: 0.4606 | AJI: 0.2663 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_14_panel.png"),
  panel_card("#4 testB_1", "Dice: 0.7243 | IoU: 0.5678 | AJI: 0.2562 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_1_panel.png"),
  panel_card("#5 testA_14", "Dice: 0.7316 | IoU: 0.5768 | AJI: 0.2082 | PQ: 0.0829", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_14_panel.png"),
  panel_card("#6 testA_1", "Dice: 0.8561 | IoU: 0.7484 | AJI: 0.1165 | PQ: 0.0997", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_1_panel.png"),
  panel_card("#7 testB_12", "Dice: 0.8688 | IoU: 0.7680 | AJI: 0.1614 | PQ: 0.1132", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testB_12_panel.png"),
  panel_card("#8 testA_12", "Dice: 0.9225 | IoU: 0.8562 | AJI: 0.1500 | PQ: 0.1460", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_12_panel.png"),
  panel_card("#9 testA_22", "Dice: 0.8527 | IoU: 0.7432 | AJI: 0.1297 | PQ: 0.1529", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_22_panel.png"),
  panel_card("#10 testA_51", "Dice: 0.9038 | IoU: 0.8245 | AJI: 0.4799 | PQ: 0.1654", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/glas/predictions/testA_51_panel.png")
)

==== MoNuSeg (14 Test Images — Top 7 Best & Bottom 7 Worst by `Binary_PQ`)

*Best 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-44-2665-01B-06-BS6", "Dice: 0.8601 | IoU: 0.7545 | AJI: 0.6674 | PQ: 0.6819", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-44-2665-01B-06-BS6_panel.png"),
  panel_card("#2 TCGA-IZ-8196-01A-01-BS1", "Dice: 0.8403 | IoU: 0.7245 | AJI: 0.6739 | PQ: 0.6684", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-IZ-8196-01A-01-BS1_panel.png"),
  panel_card("#3 TCGA-ZF-A9R5-01A-01-TS1", "Dice: 0.8558 | IoU: 0.7480 | AJI: 0.6637 | PQ: 0.6543", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-ZF-A9R5-01A-01-TS1_panel.png"),
  panel_card("#4 TCGA-EJ-A46H-01A-03-TSC", "Dice: 0.8306 | IoU: 0.7103 | AJI: 0.6565 | PQ: 0.6509", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-EJ-A46H-01A-03-TSC_panel.png"),
  panel_card("#5 TCGA-GL-6846-01A-01-BS1", "Dice: 0.8275 | IoU: 0.7058 | AJI: 0.6354 | PQ: 0.6290", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-GL-6846-01A-01-BS1_panel.png"),
  panel_card("#6 TCGA-HT-8564-01Z-00-DX1", "Dice: 0.8282 | IoU: 0.7068 | AJI: 0.6721 | PQ: 0.6262", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HT-8564-01Z-00-DX1_panel.png"),
  panel_card("#7 TCGA-CU-A0YN-01A-02-BSB", "Dice: 0.8028 | IoU: 0.6705 | AJI: 0.6152 | PQ: 0.6257", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-CU-A0YN-01A-02-BSB_panel.png")
)

*Worst 7*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-AO-A0J2-01A-01-BSA", "Dice: 0.7907 | IoU: 0.6539 | AJI: 0.4998 | PQ: 0.5079", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AO-A0J2-01A-01-BSA_panel.png"),
  panel_card("#2 TCGA-AC-A2FO-01A-01-TS1", "Dice: 0.7744 | IoU: 0.6318 | AJI: 0.5420 | PQ: 0.5260", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-AC-A2FO-01A-01-TS1_panel.png"),
  panel_card("#3 TCGA-A6-6782-01A-01-BS1", "Dice: 0.7883 | IoU: 0.6506 | AJI: 0.5528 | PQ: 0.5629", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-A6-6782-01A-01-BS1_panel.png"),
  panel_card("#4 TCGA-2Z-A9J9-01A-01-TS1", "Dice: 0.7925 | IoU: 0.6563 | AJI: 0.5800 | PQ: 0.5666", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-2Z-A9J9-01A-01-TS1_panel.png"),
  panel_card("#5 TCGA-69-7764-01A-01-TS1", "Dice: 0.7884 | IoU: 0.6507 | AJI: 0.5923 | PQ: 0.5852", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-69-7764-01A-01-TS1_panel.png"),
  panel_card("#6 TCGA-FG-A4MU-01B-01-TS1", "Dice: 0.8503 | IoU: 0.7396 | AJI: 0.6324 | PQ: 0.6081", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-FG-A4MU-01B-01-TS1_panel.png"),
  panel_card("#7 TCGA-HC-7209-01A-01-TS1", "Dice: 0.8189 | IoU: 0.6934 | AJI: 0.5923 | PQ: 0.6084", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monuseg/predictions/TCGA-HC-7209-01A-01-TS1_panel.png")
)

==== TNBC Cross-Dataset (50 Test Images — Ranked by `Binary_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_11_11_1", "Dice: 0.8845 | IoU: 0.7930 | AJI: 0.7261 | PQ: 0.7136", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_11_11_1_panel.png"),
  panel_card("#2 Slide_04_04_1", "Dice: 0.8883 | IoU: 0.7990 | AJI: 0.6739 | PQ: 0.6840", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_1_panel.png"),
  panel_card("#3 Slide_01_01_4", "Dice: 0.8648 | IoU: 0.7619 | AJI: 0.7219 | PQ: 0.6827", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_4_panel.png"),
  panel_card("#4 Slide_03_03_1", "Dice: 0.8207 | IoU: 0.6959 | AJI: 0.6821 | PQ: 0.6787", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_1_panel.png"),
  panel_card("#5 Slide_09_09_1", "Dice: 0.8510 | IoU: 0.7406 | AJI: 0.6830 | PQ: 0.6730", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_1_panel.png"),
  panel_card("#6 Slide_08_08_1", "Dice: 0.8421 | IoU: 0.7273 | AJI: 0.6396 | PQ: 0.6640", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_08_08_1_panel.png"),
  panel_card("#7 Slide_03_03_2", "Dice: 0.8298 | IoU: 0.7091 | AJI: 0.7070 | PQ: 0.6602", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_2_panel.png"),
  panel_card("#8 Slide_08_08_2", "Dice: 0.8221 | IoU: 0.6979 | AJI: 0.6757 | PQ: 0.6580", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_08_08_2_panel.png"),
  panel_card("#9 Slide_07_07_1", "Dice: 0.8331 | IoU: 0.7140 | AJI: 0.6550 | PQ: 0.6503", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_07_07_1_panel.png"),
  panel_card("#10 Slide_07_07_2", "Dice: 0.8194 | IoU: 0.6941 | AJI: 0.6653 | PQ: 0.6463", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_07_07_2_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 Slide_09_09_6", "Dice: 0.0660 | IoU: 0.0341 | AJI: 0.0341 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_09_09_6_panel.png"),
  panel_card("#2 Slide_04_04_3", "Dice: 0.1143 | IoU: 0.0606 | AJI: 0.0606 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_3_panel.png"),
  panel_card("#3 Slide_04_04_2", "Dice: 0.1901 | IoU: 0.1050 | AJI: 0.1050 | PQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_2_panel.png"),
  panel_card("#4 Slide_04_04_5", "Dice: 0.3102 | IoU: 0.1836 | AJI: 0.1836 | PQ: 0.1016", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_5_panel.png"),
  panel_card("#5 Slide_01_01_5", "Dice: 0.2828 | IoU: 0.1647 | AJI: 0.1581 | PQ: 0.1686", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_01_01_5_panel.png"),
  panel_card("#6 Slide_06_06_3", "Dice: 0.4999 | IoU: 0.3333 | AJI: 0.3085 | PQ: 0.3042", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_06_06_3_panel.png"),
  panel_card("#7 Slide_04_04_7", "Dice: 0.4339 | IoU: 0.2771 | AJI: 0.1942 | PQ: 0.3251", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_04_04_7_panel.png"),
  panel_card("#8 Slide_10_10_4", "Dice: 0.5801 | IoU: 0.4085 | AJI: 0.4085 | PQ: 0.4244", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_10_10_4_panel.png"),
  panel_card("#9 Slide_03_03_4", "Dice: 0.6095 | IoU: 0.4384 | AJI: 0.4384 | PQ: 0.4567", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_03_03_4_panel.png"),
  panel_card("#10 Slide_11_11_3", "Dice: 0.7466 | IoU: 0.5957 | AJI: 0.5107 | PQ: 0.4674", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/tnbc/predictions/Slide_11_11_3_panel.png")
)

==== MoNuSAC (101 Test Images — Ranked by `Official_Class_PQ`)

*Best 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003", "Off Dice: 0.9125 | IoU: 0.8390 | AJI: 0.8390 | BPQ: 0.8384 | CPQ: 0.8384", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-A2-A04X-01Z-00-DX1_TCGA-A2-A04X-01Z-00-DX1_003_monusac_panel.png"),
  panel_card("#2 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5", "Off Dice: 0.9031 | IoU: 0.8233 | AJI: 0.8233 | BPQ: 0.8315 | CPQ: 0.8315", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#3 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2", "Off Dice: 0.8991 | IoU: 0.8166 | AJI: 0.8166 | BPQ: 0.8245 | CPQ: 0.8245", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#4 TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5", "Off Dice: 0.9059 | IoU: 0.8279 | AJI: 0.8270 | BPQ: 0.8106 | CPQ: 0.8223", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87H-01Z-00-DX1_TCGA-VP-A87H-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#5 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004", "Off Dice: 0.9037 | IoU: 0.8244 | AJI: 0.8206 | BPQ: 0.8119 | CPQ: 0.8119", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_004_monusac_panel.png"),
  panel_card("#6 TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4", "Off Dice: 0.8820 | IoU: 0.7888 | AJI: 0.7888 | BPQ: 0.8072 | CPQ: 0.8072", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-F9-A8NY-01Z-00-DX1_TCGA-F9-A8NY-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#7 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2", "Off Dice: 0.9004 | IoU: 0.8189 | AJI: 0.8172 | BPQ: 0.8056 | CPQ: 0.8056", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#8 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2", "Off Dice: 0.8821 | IoU: 0.7891 | AJI: 0.7289 | BPQ: 0.7406 | CPQ: 0.7929", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#9 TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001", "Off Dice: 0.8908 | IoU: 0.8031 | AJI: 0.7663 | BPQ: 0.7659 | CPQ: 0.7659", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-D8-A3Z6-01Z-00-DX2_TCGA-D8-A3Z6-01Z-00-DX2_001_monusac_panel.png"),
  panel_card("#10 TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_6", "Off Dice: 0.9071 | IoU: 0.8300 | AJI: 0.8300 | BPQ: 0.7673 | CPQ: 0.7537", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6367-01Z-00-DX1_TCGA-G9-6367-01Z-00-DX1_6_monusac_panel.png")
)

*Worst 10*

#grid(
  columns: (1fr, 1fr),
  gutter: 6pt,
  panel_card("#1 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4", "Off Dice: 0.9193 | IoU: 0.8506 | AJI: 0.8506 | BPQ: 0.8483 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#2 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4", "Off Dice: 0.8760 | IoU: 0.7794 | AJI: 0.7527 | BPQ: 0.6963 | CPQ: 0.0000", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_4_monusac_panel.png"),
  panel_card("#3 TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3", "Off Dice: 0.8582 | IoU: 0.7517 | AJI: 0.7402 | BPQ: 0.7031 | CPQ: 0.0391", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JG-01Z-00-DX1_TCGA-2Z-A9JG-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#4 TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004", "Off Dice: 0.6264 | IoU: 0.4560 | AJI: 0.3274 | BPQ: 0.0760 | CPQ: 0.0419", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-E2-A108-01Z-00-DX1_TCGA-E2-A108-01Z-00-DX1_004_monusac_panel.png"),
  panel_card("#5 TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5", "Off Dice: 0.9145 | IoU: 0.8425 | AJI: 0.8425 | BPQ: 0.8423 | CPQ: 0.0914", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-G9-6356-01Z-00-DX1_TCGA-G9-6356-01Z-00-DX1_5_monusac_panel.png"),
  panel_card("#6 TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2", "Off Dice: 0.8872 | IoU: 0.7973 | AJI: 0.7949 | BPQ: 0.7530 | CPQ: 0.1162", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7963-01Z-00-DX1_TCGA-DW-7963-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#7 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3", "Off Dice: 0.6594 | IoU: 0.4918 | AJI: 0.4366 | BPQ: 0.1481 | CPQ: 0.1276", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#8 TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3", "Off Dice: 0.8335 | IoU: 0.7146 | AJI: 0.7140 | BPQ: 0.5980 | CPQ: 0.1300", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-VP-A87E-01Z-00-DX1_TCGA-VP-A87E-01Z-00-DX1_3_monusac_panel.png"),
  panel_card("#9 TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2", "Off Dice: 0.6828 | IoU: 0.5183 | AJI: 0.3881 | BPQ: 0.6138 | CPQ: 0.1613", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-2Z-A9JN-01Z-00-DX1_TCGA-2Z-A9JN-01Z-00-DX1_2_monusac_panel.png"),
  panel_card("#10 TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5", "Off Dice: 0.9322 | IoU: 0.8729 | AJI: 0.8668 | BPQ: 0.8671 | CPQ: 0.1760", "eval_results/multitask/mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr/monusac/predictions/TCGA-DW-7838-01Z-00-DX1_TCGA-DW-7838-01Z-00-DX1_5_monusac_panel.png")
)
