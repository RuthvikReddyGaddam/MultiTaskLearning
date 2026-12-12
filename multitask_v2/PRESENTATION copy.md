# `Multitask Implementation`: Technical Architecture, Training Pipeline & Evaluation

---

## Dataset Overview

One shared backbone with decoupled decoders and heads trains jointly across **three tasks** plus **zero-shot TNBC testing**:

| Dataset | Task | Train Split | Val Split | Test Split | Native Resolution |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **GLaS** (`task_id = 0`) | Gland Segmentation (Binary or 4-Class J-Reg) | 69 imgs (`264` @ 512px / `792` @ 256px) | 16 imgs (`64` @ 512px / `192` @ 256px) | **80** imgs | `522×775`, `453×589`, `442×581`, `433×578`, `433×574`, `430×567` |
| **MoNuSeg** (`task_id = 1`) | Nuclear Instance Segmentation + Flow | 30 imgs (`480` @ 256px) | 7 imgs (`112` @ 256px) | **14** imgs | `1000×1000` |
| **MoNuSAC** (`task_id = 2`) | Nuclear Seg + Flow + 4-Class Phenotype | 170 sub-imgs (`1,746` @ 256px; `480`/epoch) | 39 sub-imgs (`285` @ 256px) | **101** `.svs` imgs (25 patients) | Variable (`<256px` to `>1000px`) |
| **TNBC** *(Test-Only)* | Cross-Dataset Nuclear Instance Generalization | — | — | **50** imgs | `512×512` |

```mermaid
flowchart LR
    A["Raw Images + Masks / XML"] --> B["Full-Image GT Precomputation"]
    B --> C["Adaptive-Stride Patchification (256 / 512)"]
    C --> D["Circular-Queue 1:1:1:1 MoNuSAC Resampling"]
    D --> E["Vector-Preserving Augmentations"]
    E --> F["3-Dataset Cyclic Batch Sampling (1:2:2 or 2:1:1)"]
    F --> G["Shared Encoder(s) + 2 Decoupled Decoders"]
    G --> H["4 Isolated Heads: Gland, Cell Seg, Cell Flow, Cell Class"]
    H --> I["Sliding-Window Inference + Flow-Cut + 5 Unified Metrics"]
```

---

## Ground-Truth Generation

Full-size images are precomputed into **8 synchronized arrays** before patchification:

1. **RGB Image (`[H, W, 3]`):** Tissue image scaled to `[0, 1]` floating point.

   ![GT Type 1: RGB Image](presentation_assets/gt_type_1_rgb.png)

2. **Instance Mask (`[H, W]` or `[4, H, W]`):** Positive integer instance IDs (`1..N`). MoNuSAC stores 4 channels (`Epithelial`, `Lymphocyte`, `Neutrophil`, `Macrophage`) merged into unified instances plus a 5-class semantic map (`0=background, 1..4=phenotypes`).

   ![GT Type 2: Instance Mask and 5-Class Phenotype Map](presentation_assets/gt_type_2_instance_phenotype.png)

3. **Binary Foreground Mask (`[1, H, W]`):** Foreground indicator (`1` inside any object, `0` outside) used for binary segmentation and foreground flow masking.

   ![GT Type 3: Binary Foreground Mask](presentation_assets/gt_type_3_binary.png)

4. **Per-Instance Boundary Mask (`[1, H, W]`):** 1-pixel object perimeters (any foreground pixel with at least one 4-neighbor having a different instance ID) used when full gland boundaries are enabled.

   ![GT Type 4: Per-Instance Boundary Mask](presentation_assets/gt_type_4_boundary.png)

5. **Cleaved Signed Distance Function (`[1, H, W]`):** Distance to nearest object edge for topology weighting.
   - Cuts a 1-px gap between touching objects so every instance edge sits at `0.0`.
   - **Positive (`> 0`):** distance outside objects into background; **Negative (`< 0`):** distance inside objects toward their centers; **Zero (`0.0`):** on boundaries.

   ![GT Type 5: Cleaved Signed Distance Function](presentation_assets/gt_type_5_sdf.png)

6. **Omnipose Medial-Axis Flow (`[2, H, W]`):** 2D unit-bounded vector field (`Fy`, `Fx` in $[-1, 1]$) pointing inward from boundaries toward each nucleus's skeleton, used for flow supervision and instance separation.

   ![GT Type 6: Omnipose Medial-Axis Flow](presentation_assets/gt_type_6_flow.png)

7. **3-Class & 4-Class Structural Targets (`[H, W]`):**
   - **3-Class:** `0` = Background, `1` = Interior, `2` = Boundary.
   - **4-Class (J-Reg):** Adds Class `3` = inter-instance gap in narrow crevices via Morphological Bottom-Hat:
     $$\text{BTH}(M) = \text{Closing}_k(M) - M, \qquad \text{Gap} = (\text{BTH}(M) > 0) \wedge (\text{inst} = 0)$$

   ![GT Type 7: 3-Class and 4-Class Structural Targets](presentation_assets/gt_type_7_jreg_targets.png)

8. **Loss Validity Mask (`[1, H, W]`):** `1.0` on real tissue, `0.0` on reflect-padded borders. All losses normalize over valid pixels only.

   ![GT Type 8: Loss Validity Mask](presentation_assets/gt_type_8_loss_mask.png)

### JCell Target Pixel Distribution (Training Splits)

| Dataset (Total Pixels) | Target Type | Class 0 (Background) | Class 1 (Interior) | Class 2 (Touching) | Class 3 (Gap) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GLaS** (`33,519,070`) | **3-Class** | `16,742,579` (`49.95%`) | `16,776,491` (`50.05%`) | `0` (`0.00%`) | — |
| **GLaS** (`33,519,070`) | **4-Class** | `16,378,883` (`48.86%`) | `16,776,491` (`50.05%`) | `0` (`0.00%`) | `363,696` (`1.09%`) |
| **MoNuSeg** (`30,000,000`) | **3-Class** | `22,620,496` (`75.40%`) | `7,247,841` (`24.16%`) | `131,663` (`0.44%`) | — |
| **MoNuSeg** (`30,000,000`) | **4-Class** | `21,680,678` (`72.27%`) | `7,247,841` (`24.16%`) | `131,663` (`0.44%`) | `939,818` (`3.13%`) |
| **MoNuSAC** (`101,142,835`) | **3-Class** | `83,442,673` (`82.50%`) | `17,584,985` (`17.39%`) | `115,177` (`0.11%`) | — |
| **MoNuSAC** (`101,142,835`) | **4-Class** | `81,711,991` (`80.79%`) | `17,584,985` (`17.39%`) | `115,177` (`0.11%`) | `1,730,682` (`1.71%`) |

### Step-by-Step Ground-Truth Pipelines

1. **Binary & Per-Instance Boundary Extraction (`binary_masks`, `boundary_masks`):**
   ![GT Pipeline 1: Binary and Boundary Extraction](presentation_assets/gt_pipeline_binary_boundary.png)

2. **Cleaved Signed Distance Function & Topology Weighting:**
   ![GT Pipeline 2: Cleaved SDF and Topology Weight](presentation_assets/gt_pipeline_sdf_topology.png)

3. **Omnipose Medial-Axis Eikonal Flow (`hv_maps`: `[Fy, Fx]`):**
   ![GT Pipeline 3: Omnipose Flow Generation](presentation_assets/gt_pipeline_omnipose_flow.png)

4. **3-Class / 4-Class J-Reg (Bottom-Hat Gap) & Reflect-Pad `loss_mask` (`targets_3class`, `targets_4class`, `loss_masks`):**
   ![GT Pipeline 4: J-Reg Bottom-Hat and Reflect-Padding](presentation_assets/gt_pipeline_jreg_padding.png)

---

## Patchification & Adaptive-Stride Extraction

Full-size precomputed arrays are tiled into `256×256` or `512×512` training/validation patches.

### Adaptive-Stride Formulation
When no fixed stride is specified, adaptive tiling computes the minimum patch count $N$ needed to cover dimension $L$ with patch size $P$ and spaces start coordinates uniformly across $[0, L - P]$:

$$N = \left\lceil \frac{L}{P} \right\rceil, \qquad s_i = \operatorname{round}\!\left(\frac{i \cdot (L - P)}{N - 1}\right) \;\text{for } i \in \{0, \dots, N-1\}$$

- **Uniform Overlap:** Places patch starts evenly across the image (e.g., on `522×775` GLaS @ 256px: `y=[0, 133, 266]`, `x=[0, 173, 346, 519]`).

---

## Dataset Creation, Circular Queues & Augmentations

### 1. Class-Balanced MoNuSAC Resampling via Circular Queues

```mermaid
flowchart LR
    ALL["MoNuSAC Training Patches (1,746)"] -->|"Index by classes present"| POOLS

    subgraph POOLS["4 Per-Class Circular Shuffle Queues & Pointers"]
        direction TB
        E["Epithelial Queue + Ptr"]
        L["Lymphocyte Queue + Ptr"]
        N["Neutrophil Queue + Ptr"]
        M["Macrophage Queue + Ptr"]
        E -. "End reached: reshuffle & Ptr=0" .-> E
        L -. "End reached: reshuffle & Ptr=0" .-> L
        N -. "End reached: reshuffle & Ptr=0" .-> N
        M -. "End reached: reshuffle & Ptr=0" .-> M
    end

    E -->|"Draw 120"| MIX["Interleave 480 Patches (1:1:1:1)"]
    L -->|"Draw 120"| MIX
    N -->|"Draw 120"| MIX
    M -->|"Draw 120"| MIX
    MIX --> OUT["Active Epoch MoNuSAC Pool (480)"]
```

### 2. Spatial + Vector-Preserving Augmentations
Every training sample undergoes spatial and appearance augmentation, transforming images, masks, and 2D flow vectors $(F_y, F_x)$ synchronously:

| Augmentation | Probability / Parameters | Applied Targets | Flow Vector Transform $(F_y, F_x)$ |
| :--- | :--- | :--- | :--- |
| **Horizontal Flip** | `p=0.5` | Image, Masks, Flow | $(F_y, F_x) \mapsto (F_y, -F_x)$ |
| **Vertical Flip** | `p=0.5` | Image, Masks, Flow | $(F_y, F_x) \mapsto (-F_y, F_x)$ |
| **Discrete $90^\circ$ Rotation** | `p=0.5` ($90^\circ, 180^\circ, 270^\circ$ CCW) | Image, Masks, Flow | $(F_y, F_x) \mapsto (-F_x, F_y)$ for $90^\circ$ CCW (plus $180^\circ, 270^\circ$) |
| **Continuous Affine** | `p=0.45`, $\theta \in [-15^\circ, 15^\circ]$, translate `0.08`, scale `[0.85, 1.15]`, shear `±5°` *(falls back to non-affine if valid pixels `< 64`)* | Image, Masks, Flow | $\begin{bmatrix} F'_y \\ F'_x \end{bmatrix} = \begin{bmatrix} \cos\theta & \sin\theta \\ -\sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} F_y \\ F_x \end{bmatrix}$ |
| **Elastic Deformation** | `p=0.25`, $\alpha=20, \sigma=5$ | Image, Masks *(flow-free GLaS only)* | Skipped when flow vectors are present |
| **Image-Only Appearance** | `p=0.80` jitter (`B=0.35, C=0.35, S=0.35, H=0.08`), sharpness (`p=0.25`), autocontrast (`p=0.15`), Gaussian blur (`k=3, p=0.15`), Gaussian noise (`p=0.25, σ ∈ [0.01, 0.03]`) | Image only | Unchanged |

![Individual and Combined Training Augmentations](presentation_assets/augmentation_panel.png)

---

## Multi-Dataset Batch Sampling & Collation

### How Images Are Sampled from All Three Datasets per Batch

```mermaid
flowchart LR
    subgraph Pools["Independent Cyclic Pools & Pointers"]
        direction TB
        G["GLaS Shuffled List (792 @ 256px) + Ptr"]
        M["MoNuSeg Shuffled List (480) + Ptr"]
        S["MoNuSAC Shuffled List (480/epoch) + Ptr"]
        G -. "End reached: reshuffle & reset Ptr=0" .-> G
        M -. "End reached: reshuffle & reset Ptr=0" .-> M
        S -. "End reached: reshuffle & reset Ptr=0" .-> S
    end

    G -->|"Draw k_GLaS"| CAT["Concatenate & Randomly Shuffle Within Batch"]
    M -->|"Draw k_MoNuSeg"| CAT
    S -->|"Draw k_MoNuSAC"| CAT

    CAT --> BATCH["Mixed Batch (Ratio 1:2:2 or 2:1:1)"]
    BATCH --> MASK["Boolean Task-Mask Routing (GLaS / MoNuSeg / MoNuSAC)"]
```

| Pipeline | GLaS Size | Cell Size | Task Ratio | Batch Size | Batch Composition | Forward Passes / Step | Collation Behavior |
| :--- | :---: | :---: | :---: | :---: | :--- | :---: | :--- |
| **Mixed-Resolution** | `512×512` | `256×256` | `1 : 2 : 2` | `10` | `2` GLaS + `4` MoNuSeg + `4` MoNuSAC | **2** (`gland`, `cell` sub-batches) | Splits batch by resolution into separate gland and cell tensors |
| **Uniform `256×256`** | `256×256` | `256×256` | `2 : 1 : 1` | `16` | `8` GLaS + `4` MoNuSeg + `4` MoNuSAC | **1** unified `[16, 3, 256, 256]` pass | Stacks all 16 patches together; fills per-sample flow (`0` for GLaS, `[Fy, Fx]` for cells) |

> **Shared Normalization Safety:** All encoders use **Group Normalization** (zero BatchNorm layers), so mixing GLaS and nuclear patches in a single unified batch causes no cross-task feature statistics drift.

---

## Model Architectures & Decoupled Heads

All models use **two decoupled decoders and four isolated heads** (`Gland Seg`, `Cell Seg`, `Cell Flow`, `Cell Class`): GLaS samples drive only the gland decoder and gland head; cell samples drive only the cell decoder and cell seg/flow heads; MoNuSAC samples additionally drive the 5-class phenotype head.

```mermaid
flowchart TB
    X["Input Batch [B, 3, H, W]"] --> IE["Image Encoder (Gray SDE + GroupNorm, 64-128-128-256)"]
    X --> EE["EdgeMap Encoder (optional)"]
    X --> GE["Geometric Encoder (optional)"]
    IE & EE & GE -->|"GLaS"| GD["Gland Decoder (Full SDE r=16,16,8 + Fusion)"]
    IE & EE & GE -->|"MoNuSeg + MoNuSAC"| CD["Cell Decoder (Full SDE r=16,16,8 + Fusion)"]
    GD --> GH["Gland Seg Head (1ch Bin or 4ch J4)"]
    CD --> CSH["Cell Seg Head (1ch Bin or 4ch J4)"]
    CD --> CFH["Cell Flow Head (2ch Tanh: Fy, Fx)"]
    CD -->|"MoNuSAC only"| CCH["Cell Class Head (5ch Phenotype)"]
```

### Core Building Blocks
1. **Squeeze Delineate and Excitation Block:** Extracts multi-scale LBP + Motif structural difference features (compression ratio $r$) fused with upsampled decoder features and channel-wise Squeeze-and-Excitation gating.
2. **Tri-Modal Attention Fusion Block:** Pools `(image, edge, geometry)` features to target grid sizes, adds positional + modality embeddings, runs joint self-attention on $[T_{\text{img}} \mid T_{\text{edge}} \mid T_{\text{geom}}]$, and applies a scaled residual update:
   $$F_{\text{out}} = F_{\text{img}} + \gamma \cdot \operatorname{Upsample}\!\Big(\operatorname{Proj}\big(\operatorname{MSA}([T_{\text{img}} \mid T_{\text{edge}} \mid T_{\text{geom}}])_{[:N_{\text{img}}]}\big)\Big)$$
3. **Architecture Variants, Config Settings & Parameter Counts:**

| Architecture | Total Params | Module Breakdown (Params) | Key Architecture Settings |
| :--- | :---: | :--- | :--- |
| **`3enc` (`256×256` GLaS)** | **`13.16M`**<br>(`13,155,268` bin / `13,155,463` j4) | Image Enc: `865,355` · Edge Enc: `3,345,920` · Geom Enc: `519,552` · Gland Dec: `4,119,448` · Cell Dec: `4,119,448` · 4 Heads: `185,545` | Channels `[64,128,128,256]`, `gray` SDE, `3×3` bottleneck; Decoders `[256,128,128,64]`, `Full` SDE `r=[16,16,8]`, pooled grid `[[16,16],[16,16],[32,32],[32,32]]` |
| **`3enc` (`512×512` GLaS)** | **`16.10M`**<br>(`16,104,583` flow / `16,104,778` j4) | Same encoders/heads; Gland Dec pos-embeds at `32,32,64,64` add `+2.95M` | Same as above, with Gland Decoder pooled grid `[[32,32],[32,32],[64,64],[64,64]]` |
| **`2enc_geom` (`512×512` GLaS)** | **`10.97M`**<br>(`10,969,735`) | Image Enc: `865,355` · Geom Enc: `519,552` · Gland Dec: `5,682,584` · Cell Dec: `3,716,504` · 4 Heads: `185,740` | Image + Geometric encoders only; Gland pooled `[[32,32],[32,32],[64,64],[64,64]]`, Cell pooled `[[16,16],[16,16],[32,32],[32,32]]` |
| **`2enc_edge` (`512×512` GLaS)** | **`13.80M`**<br>(`13,796,103`) | Image Enc: `865,355` · Edge Enc: `3,345,920` · Gland Dec: `5,682,584` · Cell Dec: `3,716,504` · 4 Heads: `185,740` | Image + EdgeMap encoders only; same decoder pooled grids & SDE settings |

### Decoder Heads & Loss Assignment per Head

| Decoder | Head | Shape / Layers | Supervised Task | Loss Function Used |
| :--- | :--- | :--- | :--- | :--- |
| **Gland Decoder** | **Gland Seg Head** | `64 → 1` ch (`1` conv, `37,057` params) or `64 → 4` ch (`37,252` params) | GLaS | **Binary:** `BCE + Dice (+ 0.5 Topo)` \| **J4:** `CE + Dice + 0.1 JReg (+ 0.5 Topo)` |
| **Cell Decoder** | **Cell Seg Head** | `64 → 1` ch (`1` conv, `37,057` params) or `64 → 4` ch (`37,252` params) | MoNuSeg + MoNuSAC | **Flow mode:** `BCE + Dice` \| **J4 mode:** `CE + Dice + 0.1 JReg` |
| **Cell Decoder** | **Cell Flow Head** | `64 → 2` ch + `Tanh` (`1` conv, `37,122` params) | MoNuSeg + MoNuSAC | **Flow Loss:** `1.0 L1 + 1.0 Norm + 0.5 Cosine + 0.5 BG` *(disabled in `cell_j4`)* |
| **Cell Decoder** | **Cell Class Head** | `64 → 5` ch (`2` convs, `74,309` params) | MoNuSAC only | **`cls_ce_dice`:** Weighted CE (`[0.5,1,1,2.5,2]`, LS `0.05`) + BatchDice \| **`cls_jreg`:** CE + `0.1 JReg` + BatchDice |

---

## Training Loss Functions & Combinations

Let $\Omega$ denote valid pixels (`loss_mask > 0.5`) with $|\Omega| = \sum_{p} m_p$.

### 1. Component Loss Formulations

* **Masked Binary Cross-Entropy:**
  $$\mathcal{L}_{\text{BCE}} = -\frac{1}{|\Omega|}\sum_{p \in \Omega} \Big[y_p \log \sigma(\hat{z}_p) + (1 - y_p)\log(1 - \sigma(\hat{z}_p))\Big]$$

* **Soft Dice / Batch-Aggregated Foreground Dice:**
  Computed over active classes $c \in \mathcal{C}_{\text{active}}$ (aggregating over the full batch $(B, H, W)$ and skipping classes absent in the batch):
  $$\mathcal{L}_{\text{Dice}} = 1 - \frac{1}{|\mathcal{C}_{\text{active}}|}\sum_{c \in \mathcal{C}_{\text{active}}} \frac{2\sum_{p \in \Omega} \hat{p}_{p,c}\,y_{p,c} + \epsilon}{\sum_{p \in \Omega} \hat{p}_{p,c} + \sum_{p \in \Omega} y_{p,c} + \epsilon}$$

* **SDF-Weighted Topology Loss:**
  Weights soft false negatives $\text{FN}_p = y_p(1 - \hat{p}_p)$ and soft false positives $\text{FP}_p = \hat{p}_p(1 - y_p)$ by proximity to cleaved instance boundaries $|\text{SDF}_p|$ ($a=3.0, k=1.0, s=2.0, \alpha=\beta=0.5$):
  $$w_p = 1 + a \exp\!\left(-k\left(\frac{|\text{SDF}_p|}{s}\right)^2\right), \qquad \mathcal{L}_{\text{Topo}} = \frac{1}{|\Omega|}\sum_{p \in \Omega} \big(\alpha\,\text{FN}_p + \beta\,\text{FP}_p\big) w_p$$

  ![SDF-Weighted Topology Loss Weight Function](presentation_assets/sdf_weight_function.png)

* **Pairwise Soft Youden's J-Regularization:**
  Given softmax probabilities $\hat{p}_{p,i}$ and one-hot ground truth $y_{p,j}$, let $M_{i,j} = \sum_{p \in \Omega} \hat{p}_{p,i}\,y_{p,j}$ and $N_i = \sum_{p \in \Omega} y_{p,i}$. With $\lambda = 0.5$:
  $$\mathcal{L}_{\text{JReg}} = \sum_{i \neq j:\, N_i N_j > 0} -\lambda \log \operatorname{clip}\!\left(\frac{1}{2}\left(\frac{M_{i,i}}{N_i} - \frac{M_{i,j}}{N_j}\right) + \frac{1}{2},\; \epsilon,\; 1\right)$$
  Combined with Cross-Entropy: $\mathcal{L}_{\text{CE+JReg}} = w_{\text{CE}}\mathcal{L}_{\text{CE}} + w_{\text{J}}\mathcal{L}_{\text{JReg}}$ ($w_{\text{J}}=0.1$).

* **Medial-Axis Flow Loss:**
  Over valid foreground $\Omega_{\text{fg}}$ and valid background $\Omega_{\text{bg}}$ with flow magnitude $\|\mathbf{F}_p\|_2 = \sqrt{F_{y,p}^2 + F_{x,p}^2 + \epsilon^2}$:
  $$\mathcal{L}_{\text{Flow}} = w_{\text{L1}}\underbrace{\frac{1}{|\Omega_{\text{fg}}|}\sum_{\Omega_{\text{fg}}}\|\hat{\mathbf{F}}_p - \mathbf{F}_p\|_1}_{\mathcal{L}_{\text{L1}}} + w_{\text{norm}}\underbrace{\frac{1}{|\Omega_{\text{fg}}|}\sum_{\Omega_{\text{fg}}}\big|\|\hat{\mathbf{F}}_p\|_2 - \|\mathbf{F}_p\|_2\big|}_{\mathcal{L}_{\text{norm}}} + w_{\text{cos}}\underbrace{\frac{\sum_{\Omega_{\text{fg}}}\|\mathbf{F}_p\|_2\big(1 - \cos(\hat{\mathbf{F}}_p, \mathbf{F}_p)\big)}{\sum_{\Omega_{\text{fg}}}\|\mathbf{F}_p\|_2}}_{\mathcal{L}_{\text{cos}}} + w_{\text{bg}}\underbrace{\frac{1}{|\Omega_{\text{bg}}|}\sum_{\Omega_{\text{bg}}}\|\hat{\mathbf{F}}_p\|_2}_{\mathcal{L}_{\text{bg}}}$$
  *(Default weights: $w_{\text{L1}}=1.0, w_{\text{norm}}=1.0, w_{\text{cos}}=0.5, w_{\text{bg}}=0.5$.)*

### 2. Multi-Task Loss Composition & Tested Combinations
$$\mathcal{L}_{\text{total}} = 1.0\,\mathcal{L}_{\text{GLaS}} + 1.0\,\mathcal{L}_{\text{MoNuSeg}} + 1.2\,\mathcal{L}_{\text{MoNuSAC}}$$

| Task Branch | Tested Variants | Exact Loss Combination |
| :--- | :--- | :--- |
| **Gland Seg Head** | `glas_bin` vs `glas_bin_topo` | $\mathcal{L}_{\text{BCE}} + \mathcal{L}_{\text{Dice}} + w_{\text{topo}}\mathcal{L}_{\text{Topo}}$ ($w_{\text{topo}} \in \{0.0, 0.5\}$) |
| **Gland Seg Head** | `glas_j4` vs `glas_j4_topo` | $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{Dice}} + 0.1\,\mathcal{L}_{\text{JReg}} + w_{\text{topo}}\mathcal{L}_{\text{Topo}}$ |
| **Cell Seg + Flow Heads** | `cell_flow` vs `cell_j4` | `cell_flow`: $\mathcal{L}_{\text{BCE}} + \mathcal{L}_{\text{Dice}} + \mathcal{L}_{\text{Flow}}$ \| `cell_j4`: $\mathcal{L}_{\text{CE}} + \mathcal{L}_{\text{Dice}} + 0.1\,\mathcal{L}_{\text{JReg}}$ |
| **Cell Class Head** | `cls_ce_dice` vs `cls_jreg` | `cls_ce_dice`: Weighted CE (`[0.5, 1.0, 1.0, 2.5, 2.0]`, $\epsilon_{\text{LS}}=0.05$) + BatchDice \| `cls_jreg`: CE + $0.1\,\mathcal{L}_{\text{JReg}}$ + BatchDice |

---

## Training & Inference Strategy

* **Optimizer:** Adam, constant `lr = 1e-4`, `weight_decay = 0.0`, `300` epochs.
* **Best Checkpoint Selection:** Saved at peak validation composite score:
  $$\text{val\_score} = \frac{1}{4}\big(\text{Dice}_{\text{GLaS}} + \text{Dice}_{\text{MoNuSeg}} + \text{Dice}_{\text{MoNuSAC}} + \text{mDice}_{\text{MoNuSAC-Cls}}\big)$$
* **Sliding-Window Test Stitching:** Reflect-padded sliding window with **50% overlap** (`512/256` for 512px GLaS; `256/128` for 256px GLaS & Cells), averaging overlapping predictions per pixel.

### How `flow_cut` Separates Touching Nuclei
`flow_cut` separates touching nuclei from the predicted foreground probability map and normalized 2D flow field $(\hat{F}_y, \hat{F}_x)$ in five steps:
1. **Threshold & Normalize:** Binarize foreground probabilities (`> 0.5`) and normalize flow vectors to unit length $(\hat{f}_y, \hat{f}_x)$ wherever $\|\mathbf{F}\|_2 > 0.02$.
2. **Directional Opposition Cut:** Scan all 4 neighbor pairs (horizontal, vertical, and both diagonals). Whenever two adjacent foreground pixels **point away from each other** along the axis connecting them (e.g., horizontally: $\hat{f}_{x,\text{left}} < -m_{\text{opp}}$ and $\hat{f}_{x,\text{right}} > +m_{\text{opp}}$), mark both pixels as a boundary **cut seam**.
3. **Dilate Seam & Extract Cores:** Dilate the cut seam with a $3\times3$ cross kernel (preventing 8-connected diagonal leakage across cuts), subtract it from the foreground mask, and run 8-connected components to isolate distinct **instance cores**.
4. **Flow-Directed Boundary Reclamation:** Project every unassigned seam/boundary pixel inward along its normalized flow vector for $s \in \{1, 2, 3\}$ steps ($\mathbf{p} + s \cdot \text{step} \cdot \hat{\mathbf{f}}$) to inherit the target core's ID; assign any remaining foreground seam pixels to the nearest core via Euclidean distance.
5. **Size Filtering:** Discard fragments below the minimum nuclear area threshold and renumber valid instances `1..K`.

---

## Evaluation Metrics & Exact Formulas

All datasets use the same 5-metric suite:

1. **Dice (F1):**
   $$\text{Dice}(P, G) = \frac{2|P \cap G|}{|P| + |G|}$$
2. **IoU (Jaccard):**
   $$\text{IoU}(P, G) = \frac{|P \cap G|}{|P \cup G|}$$
3. **Aggregated Jaccard Index (`AJI`):**
   Matches each GT instance $G_i$ to its highest-IoU prediction $P_{j^*(i)}$, with $U$ as unmatched predictions:
   $$\text{AJI} = \frac{\sum_{i=1}^{N} |G_i \cap P_{j^*(i)}|}{\sum_{i=1}^{N} |G_i \cup P_{j^*(i)}| + \sum_{k \in U} |P_k|}$$
4. **Panoptic Quality (`Binary_PQ` at $\text{IoU} > 0.5$):**
   $$\text{PQ} = \underbrace{\frac{|\text{TP}|}{|\text{TP}| + \frac{1}{2}|\text{FP}| + \frac{1}{2}|\text{FN}|}}_{\text{DQ}} \times \underbrace{\frac{1}{|\text{TP}|}\sum_{(g,p)\in\text{TP}} \text{IoU}(g, p)}_{\text{SQ}} = \frac{\sum_{(g,p)\in\text{TP}}\text{IoU}(g,p)}{|\text{TP}| + \frac{1}{2}|\text{FP}| + \frac{1}{2}|\text{FN}|}$$
5. **Multi-Class PQ (`Class_PQ` & `Challenge_Class_PQ`):**
   - **`Class_PQ`:** Sums $(\text{TP}_c, \text{FP}_c, \text{FN}_c, \sum \text{IoU}_c)$ over all 101 images per class, then averages across the 4 classes.
   - **`Challenge_Class_PQ`:** Computes per-patient $\text{PQ}_{p,c}$ (ignoring absent pairs, `0` for FP-only), then averages across patients and classes.
   - Reported in **`OFFICIAL` (Ambiguous-Excluded)** and **`RAW` (With Ambiguous)** modes.

---

## Benchmark Results Across Static-LR 3-Dataset Models

Ranked by **Mean PQ** across the 5 PQ metrics (`GLaS Binary_PQ`, `MoNuSeg Binary_PQ`, `TNBC Binary_PQ`, `MoNuSAC Official Binary_PQ`, `MoNuSAC Official Class_PQ`):

| Rank | Model | Params | Time | Setup (GLaS / BS / Ratio / LR) | Losses (Gland \| Cell \| Cls) | ep* | Val | GLaS D / PQ | MoNuSeg D / PQ | TNBC D / PQ | MoNuSAC D / BPQ / CPQ / ChPQ | Mac / Neu | MeanPQ |
| :-: | :--- | :-: | :-: | :--- | :--- | :-: | :-: | :---: | :---: | :---: | :---: | :---: | :-: |
| **1** | `mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive` | `13.16M` | `16h 54m` | `256ad / 16 / 2:1:1 / Static 1e-4` | `BCE+Dice` \| `BCE+Dice+Flow` \| `CE+JReg+BDice` | 287 | .737 | **.911 / .626** | .826 / .628 | **.789 / .601** | .852 / .701 / .619 / .572 | .433 / .671 | **.6349** |
| **2** | `mt_2enc_geom_glas_j4_topo_cell_flow_cls_ce_dice_static_lr` | `10.97M` | `15h 53m` | `512 / 10 / 1:2:2 / Static 1e-4` | `CE+Dice+JReg+Topo` \| `BCE+Dice+Flow` \| `WCE+BDice` | 263 | .761 | .907 / .606 | **.833 / .641** | .712 / .537 | .855 / **.707** / .623 / .591 | .424 / .666 | **.6230** |
| **3** | `mt_3enc_glas256_bin_cell_flow_cls_ce_dice_static_lr_adaptive` | `13.16M` | `16h 44m` | `256ad / 16 / 2:1:1 / Static 1e-4` | `BCE+Dice` \| `BCE+Dice+Flow` \| `WCE+BDice` | 257 | .743 | .910 / .603 | .828 / .628 | .731 / .549 | .848 / .699 / .627 / .589 | .457 / .669 | **.6212** |
| **4** | `mt_3enc_glas_j4_cell_flow_cls_ce_dice_static_lr` | `16.10M` | `21h 50m` | `512 / 10 / 1:2:2 / Static 1e-4` | `CE+Dice+JReg` \| `BCE+Dice+Flow` \| `WCE+BDice` | 245 | .762 | .903 / .596 | .833 / .638 | .711 / .525 | .845 / .705 / **.637 / .604** | **.510** / .644 | **.6200** |
| **5** | `mt_3enc_glas_j4_topo_cell_flow_cls_jreg_static_lr` | `16.10M` | `21h 59m` | `512 / 10 / 1:2:2 / Static 1e-4` | `CE+Dice+JReg+Topo` \| `BCE+Dice+Flow` \| `CE+JReg+BDice` | 268 | .766 | .909 / .621 | .823 / .619 | .698 / .522 | .850 / .697 / .633 / .597 | .494 / .658 | **.6182** |
| **6** | `mt_2enc_edge_glas_j4_topo_cell_flow_cls_jreg_static_lr` | `13.80M` | `22h 17m` | `512 / 10 / 1:2:2 / Static 1e-4` | `CE+Dice+JReg+Topo` \| `BCE+Dice+Flow` \| `CE+JReg+BDice` | 278 | .781 | .904 / .594 | .831 / .626 | .725 / .527 | .843 / .692 / .617 / .588 | .442 / .656 | **.6113** |
| **7** | `mt_2enc_geom_glas512_j4_topo_cell_flow_cls_ce_dice_static_lr_adaptive` | `10.97M` | `15h 58m` | `512ad / 10 / 1:2:2 / Static 1e-4` | `CE+Dice+JReg+Topo` \| `BCE+Dice+Flow` \| `WCE+BDice` | 169 | .764 | .896 / .552 | .833 / .636 | .753 / .549 | .860 / .705 / .614 / .574 | .439 / .618 | **.6113** |
| **8** | `mt_3enc_glas_j4_cell_flow_cls_jreg_static_lr` | `16.10M` | `21h 58m` | `512 / 10 / 1:2:2 / Static 1e-4` | `CE+Dice+JReg` \| `BCE+Dice+Flow` \| `CE+JReg+BDice` | 162 | .763 | .900 / .573 | .826 / .621 | .726 / .549 | **.861** / .692 / .608 / .584 | .381 / .676 | **.6087** |
| **9** | `mt_2enc_geom_glas_j4_topo_cell_flow_cls_jreg_static_lr` | `10.97M` | `16h 01m` | `512 / 10 / 1:2:2 / Static 1e-4` | `CE+Dice+JReg+Topo` \| `BCE+Dice+Flow` \| `CE+JReg+BDice` | 162 | .772 | .904 / .585 | .829 / .627 | .678 / .491 | .856 / .701 / .603 / .583 | .412 / .615 | **.6016** |
| **10** | `mt_3enc_glas256_bin_topo_cell_flow_cls_ce_dice_static_lr_adaptive` | `13.16M` | `16h 47m` | `256ad / 16 / 2:1:1 / Static 1e-4` | `BCE+Dice+Topo` \| `BCE+Dice+Flow` \| `WCE+BDice` | 145 | .744 | **.912** / .555 | .829 / .625 | .704 / .515 | .853 / .693 / .617 / .595 | .425 / .667 | **.6011** |
| **11** | `mt_3enc_glas_j4_topo_cell_j4_cls_ce_dice_static_lr` | `16.10M` | `21h 59m` | `512 / 10 / 1:2:2 / Static 1e-4` | `CE+Dice+JReg+Topo` \| `CE+Dice+JReg` \| `WCE+BDice` | 81 | .755 | .899 / .511 | .818 / .607 | .721 / .524 | .842 / .679 / .540 / .520 | .302 / .507 | **.5722** |

### Key Takeaways
- **Speed:** `3enc 256px` (`~16h 47m`) trains **`~5h` faster** than `3enc 512px` (`~21h 55m`) with higher accuracy (`0.6349` vs `0.6200`); `2enc_geom` saves `~6h`.
- **What Works:** Uniform `256×256` adaptive GLaS (`2:1:1`, `bs=16`, no-topo) ranks **#1 & #3** (TNBC `0.789 Dice / 0.601 PQ`, GLaS `0.626 PQ`); **`cell_flow`** drives strong nuclear PQ (`0.619–0.641` MoNuSeg, `0.603–0.637` MoNuSAC Class_PQ); **`2enc_geom`** matches `3enc` at 512px (`0.6230`).
- **What Doesn't:** **`cell_j4`** drops `Class_PQ` to `0.540` (`Macrophage 0.302`); **SDF Topology Loss on `256×256` GLaS** hurts cropped glands (`0.603 → 0.555` PQ); **Macrophage** (`0.38–0.51`) remains the main classification bottleneck.

---

## Per-Model, Per-Dataset Best & Worst Prediction Panels (16 Evaluated Models)

> Every panel is embedded directly below per model and per dataset (10 Best & 10 Worst for GLaS, TNBC, and MoNuSAC; Top 7 Best & Bottom 7 Worst covering all 14 images for MoNuSeg).

---

### 1. `mt_3enc_glas256_bin_cell_flow_cls_jreg_static_lr_adaptive` (Mean PQ: `0.6349`)
Summary PQ — GLaS: `0.6258` · MoNuSeg: `0.6280` · TNBC: `0.6011` · MoNuSAC Official Binary_PQ: `0.7005` · MoNuSAC Official Class_PQ: `0.6192`

#### GLaS (80 Test Images — Ranked by `Binary_PQ`)