# Patch Drawing & Usage Analysis (`multitask_v2`)

> **Scope:** Empirical audit of the ground-truth (GT) patch pools, per-class nuclei pixel distributions, and how **Strategy 1** (MoNuSAC circular shuffle queues across `patches_per_class = 80, 120, 160, 200`) and **Strategy 2** (3-dataset cyclic batch sampling across `batch_size` and `task_ratio = 2:1:1` vs. `1:2:2`) determine epoch size, wrap-arounds, and per-patch exposure over 300 epochs.

---

## 1. Ground-Truth Patch & Pixel Inventory (Training Splits)

### All Datasets
| Dataset Split | Patch Size | Total GT Patches | Valid Tissue Pixels (`loss_mask > 0.5`) | Foreground Pixels | Background Pixels | Foreground % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GLaS (`512px`)** | `512×512` | `264` | `68,799,488` | `35,032,056` | `33,767,432` | `50.92%` |
| **GLaS (`256px adaptive`)** | `256×256` | `792` | `51,904,512` | `26,614,081` | `25,290,431` | `51.28%` |
| **MoNuSeg (`256px adaptive`)** | `256×256` | `480` | `31,457,280` | `7,738,893` | `23,718,387` | `24.60%` |
| **MoNuSAC (`256px adaptive`)** | `256×256` | `1,746` | `112,668,929` | `20,114,004` | `92,554,925` | `17.85%` |

- **How `Foreground %` is calculated:** `(Foreground Pixels / Valid Tissue Pixels) × 100`.

### MoNuSAC Per-Class GT Breakdown (`1,746` Patches)
| Class | GT Patches Containing Class | % of Pool Memberships | Nuclei Pixels | % of Nuclei Pixels | % of All Valid Pixels |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Epithelial** (`1`) | `1,135` | `46.08%` | `11,770,115` | **`58.52%`** | `10.45%` |
| **Lymphocyte** (`2`) | `879` | `35.69%` | `5,669,441` | **`28.19%`** | `5.03%` |
| **Neutrophil** (`3`) | `238` | `9.66%` | `433,416` | **`2.15%`** | `0.38%` |
| **Macrophage** (`4`) | `211` | `8.57%` | `2,241,032` | **`11.14%`** | `1.99%` |
| **Background** (`0`) | — | — | `92,554,925` | — | `82.15%` |

- **How each percentage is calculated:**
  - **`% of Pool Memberships`:** `(GT Patches Containing Class / 2,463) × 100`, where `2,463 = 1,135 + 879 + 238 + 211` is the sum of class-pool memberships across all 4 classes.
  - **`% of Nuclei Pixels`:** `(Class Nuclei Pixels / 20,114,004) × 100` (fraction of foreground nuclear pixels).
  - **`% of All Valid Pixels`:** `(Class Pixels / 112,668,929) × 100` (fraction of all valid tissue pixels).

- **Multi-Class Co-Occurrence per Patch:**
  - `0` classes (background-only / no labeled foreground): **`40` patches** *(never placed into any of the 4 class pools, so `0` draws over 300 epochs)*
  - `1` class only: **`1,041` patches**
  - `2` classes: **`580` patches**
  - `3` classes: **`78` patches**
  - All `4` classes: **`7` patches**

### Example Full-Size Images (MoNuSAC Per-Class, GLaS, and MoNuSeg)

![MoNuSAC Full-Size Example Images per Class and All-4-Class Image](analysis_assets/example_full_monusac.png)

![GLaS and MoNuSeg Full-Size Example Images](analysis_assets/example_full_glas_monuseg.png)

---

## 2. Strategy 1: MoNuSAC Circular Shuffle Queues (`patches_per_class` Sweep)

Each epoch, `ClassBalancedMoNuSACDataset` draws `ppc` patches from each of the 4 class queues (`4 × ppc` total active patches/epoch) and interleaves them.

<table>
  <thead>
    <tr>
      <th rowspan="2"><code>ppc</code></th>
      <th rowspan="2">Active Pool / Epoch</th>
      <th rowspan="2">Unique in Epoch (%)</th>
      <th rowspan="2">FG GT Pool Seen / Epoch (%)</th>
      <th rowspan="2">Mean Draws / GT Patch / Epoch (%)</th>
      <th colspan="4">Epochs Until Queue Repeats (<code>pool / ppc</code>)</th>
      <th colspan="4">Effective Class Presence / Epoch (%)</th>
      <th colspan="4">Effective Nuclei Pixels / Epoch (%)</th>
    </tr>
    <tr>
      <th>Epi</th><th>Lym</th><th>Neu</th><th>Mac</th>
      <th>Epi</th><th>Lym</th><th>Neu</th><th>Mac</th>
      <th>Epi</th><th>Lym</th><th>Neu</th><th>Mac</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b>Raw GT</b></td><td>1,746</td><td>100.0%</td><td>100.0%</td><td>100.0%</td><td>—</td><td>—</td><td>—</td><td>—</td><td>46.1%</td><td>35.7%</td><td>9.7%</td><td>8.6%</td><td>58.5%</td><td>28.2%</td><td>2.2%</td><td>11.1%</td></tr>
    <tr><td><b>80</b></td><td>320</td><td>93.6%</td><td>17.5%</td><td>18.3%</td><td>14.19</td><td>10.99</td><td>2.98</td><td>2.64</td><td>28.8%</td><td>33.0%</td><td>19.6%</td><td>18.6%</td><td>40.5%</td><td>23.4%</td><td>5.5%</td><td>30.6%</td></tr>
    <tr><td><b>120</b> <i>(default)</i></td><td>480</td><td>89.8%</td><td>25.3%</td><td>27.5%</td><td>9.46</td><td>7.33</td><td>1.98</td><td>1.76</td><td>28.8%</td><td>33.0%</td><td>19.6%</td><td>18.6%</td><td>40.5%</td><td>23.4%</td><td>5.5%</td><td>30.6%</td></tr>
    <tr><td><b>160</b></td><td>640</td><td>86.0%</td><td>32.2%</td><td>36.7%</td><td>7.09</td><td>5.49</td><td>1.49</td><td>1.32</td><td>28.8%</td><td>33.0%</td><td>19.6%</td><td>18.6%</td><td>40.5%</td><td>23.4%</td><td>5.5%</td><td>30.6%</td></tr>
    <tr><td><b>200</b></td><td>800</td><td>81.9%</td><td>38.4%</td><td>45.8%</td><td>5.68</td><td>4.40</td><td>1.19</td><td>1.06</td><td>28.8%</td><td>33.0%</td><td>19.6%</td><td>18.6%</td><td>40.5%</td><td>23.4%</td><td>5.5%</td><td>30.6%</td></tr>
  </tbody>
</table>

- **How each percentage is calculated:**
  - **`Unique in Epoch (%)`:** `(Mean Unique GT Patches Drawn per Epoch / Active Pool Size) × 100` (lower than `100%` because multi-class patches can be drawn from more than one class queue in the same epoch).
  - **`FG GT Pool Seen / Epoch (%)`:** `(Mean Unique GT Patches Drawn per Epoch / 1,706) × 100`, where `1,706` is the number of MoNuSAC patches containing at least one foreground class.
  - **`Mean Draws / GT Patch / Epoch (%)`:** `(Active Pool Size / 1,746 Total GT Patches) × 100`.
  - **`Epochs Until Queue Repeats`:** `Class Pool Size / ppc` (`1,135 / ppc`, `879 / ppc`, `238 / ppc`, `211 / ppc`).
  - **`Effective Class Presence / Epoch (%)`:** Counts **patches** in the active epoch pool $S$ ($|S| = 4 \cdot \text{ppc}$) that contain class $c$, using $p_{i,c} \in \{0, 1\}$ (`1` if patch $i$ contains at least one valid pixel of class $c$, `0` otherwise):
    $$\text{Presence\%}(c) = \frac{\sum_{i \in S} p_{i,c}}{\sum_{k=1}^{4}\sum_{i \in S} p_{i,k}} \times 100$$
  - **`Effective Nuclei Pixels / Epoch (%)`:** Sums **valid pixels** $n_{i,c}$ belonging to nuclear class $c$ across all patches $i \in S$:
    $$\text{NucleiPix\%}(c) = \frac{\sum_{i \in S} n_{i,c}}{\sum_{k=1}^{4}\sum_{i \in S} n_{i,k}} \times 100$$

![MoNuSAC Class Patch Exposure and Nuclei Pixel % vs patches_per_class](analysis_assets/monusac_ppc_comparison.png)

### Key Findings for `patches_per_class` (`120` vs `160` vs `80` / `200`)
1. **Pixel & Class Percentages Are Invariant to `ppc`:** Changing `patches_per_class` from `80` → `120` → `160` → `200` scales **per-epoch GT coverage** (`17.5% → 25.3% → 32.2% → 38.4%`), while keeping the effective nuclei pixel mix virtually identical (`40.5%` Epithelial, `23.4%` Lymphocyte, `5.5%` Neutrophil, `30.6%` Macrophage).
   - Macrophage pixel share rises from **`11.1%` → `30.6%`**, and Neutrophil pixel share rises from **`2.2%` → `5.5%`**.
   - Lymphocyte patch presence (`33.0%`) exceeds `25.0%` because rare-class patches frequently co-contain Lymphocytes.
2. **When Queue Repetition Starts (`pool_size / ppc`):**
   - At **`ppc = 120`**, Macrophage (`211` patches) repeats after **`1.76` epochs**, Neutrophil (`238`) after **`1.98` epochs**, Lymphocyte (`879`) after **`7.33` epochs**, and Epithelial (`1,135`) after **`9.46` epochs**.
   - At **`ppc = 160`**, Macrophage repeats after **`1.32` epochs**, Neutrophil after **`1.49` epochs**, Lymphocyte after **`5.49` epochs**, and Epithelial after **`7.09` epochs**.
3. **Unvisited Background-Only Patches:** `40` of `1,746` (`2.3%`) MoNuSAC patches contain `0` foreground classes and are never queued; all `1,706` (`97.7%`) foreground-containing patches are sampled uniformly via the circular queues.

---

## 3. Strategy 2: How `batch_size`, `epoch size`, and `ppc` Influence Batch Drawing

`EqualTaskBatchSampler` sets epoch length to:
$$\text{batches/epoch} = \max_{d \in \{\text{GLaS, MoNuSeg, MoNuSAC}\}} \left\lceil \frac{L_d}{k_d} \right\rceil$$
where $k_d$ is the number of samples drawn from dataset $d$ per batch.

### A. Uniform `256×256` Regime (`task_ratio = 2:1:1`, `GLaS = 792`, `MoNuSeg = 480`)

<table>
  <thead>
    <tr>
      <th rowspan="2"><code>ppc</code> (SAC Pool)</th>
      <th rowspan="2">Batch Size</th>
      <th colspan="3">Samples / Batch</th>
      <th rowspan="2">Batches / Epoch</th>
      <th rowspan="2">Patches / Epoch</th>
      <th colspan="3">Draws / Epoch</th>
      <th colspan="3">Pool Drawn / Epoch (%)</th>
      <th rowspan="2">Bottleneck Dataset</th>
    </tr>
    <tr>
      <th>GLaS</th><th>Seg</th><th>SAC</th>
      <th>GLaS</th><th>Seg</th><th>SAC</th>
      <th>GLaS</th><th>Seg</th><th>SAC</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b>120</b> (480)</td><td>4</td><td>2</td><td>1</td><td>1</td><td>480</td><td>1,920</td><td>960</td><td>480</td><td>480</td><td>121.2%</td><td>100.0%</td><td>100.0%</td><td>MoNuSeg &amp; MoNuSAC</td></tr>
    <tr><td><b>120</b> (480)</td><td>8</td><td>4</td><td>2</td><td>2</td><td>240</td><td>1,920</td><td>960</td><td>480</td><td>480</td><td>121.2%</td><td>100.0%</td><td>100.0%</td><td>MoNuSeg &amp; MoNuSAC</td></tr>
    <tr><td><b>120</b> (480)</td><td>12</td><td>6</td><td>3</td><td>3</td><td>160</td><td>1,920</td><td>960</td><td>480</td><td>480</td><td>121.2%</td><td>100.0%</td><td>100.0%</td><td>MoNuSeg &amp; MoNuSAC</td></tr>
    <tr><td><b>120</b> (480)</td><td><b>16</b> <i>(used)</i></td><td>8</td><td>4</td><td>4</td><td><b>120</b></td><td><b>1,920</b></td><td>960</td><td>480</td><td>480</td><td><b>121.2%</b></td><td><b>100.0%</b></td><td><b>100.0%</b></td><td>MoNuSeg &amp; MoNuSAC</td></tr>
    <tr><td><b>120</b> (480)</td><td>20</td><td>10</td><td>5</td><td>5</td><td>96</td><td>1,920</td><td>960</td><td>480</td><td>480</td><td>121.2%</td><td>100.0%</td><td>100.0%</td><td>MoNuSeg &amp; MoNuSAC</td></tr>
    <tr><td><b>120</b> (480)</td><td>24</td><td>12</td><td>6</td><td>6</td><td>80</td><td>1,920</td><td>960</td><td>480</td><td>480</td><td>121.2%</td><td>100.0%</td><td>100.0%</td><td>MoNuSeg &amp; MoNuSAC</td></tr>
    <tr><td><b>120</b> (480)</td><td>32</td><td>16</td><td>8</td><td>8</td><td>60</td><td>1,920</td><td>960</td><td>480</td><td>480</td><td>121.2%</td><td>100.0%</td><td>100.0%</td><td>MoNuSeg &amp; MoNuSAC</td></tr>
    <tr><td><b>160</b> (640)</td><td>4</td><td>2</td><td>1</td><td>1</td><td>640</td><td>2,560</td><td>1,280</td><td>640</td><td>640</td><td>161.6%</td><td>133.3%</td><td>100.0%</td><td><b>MoNuSAC</b></td></tr>
    <tr><td><b>160</b> (640)</td><td>8</td><td>4</td><td>2</td><td>2</td><td>320</td><td>2,560</td><td>1,280</td><td>640</td><td>640</td><td>161.6%</td><td>133.3%</td><td>100.0%</td><td><b>MoNuSAC</b></td></tr>
    <tr><td><b>160</b> (640)</td><td>12</td><td>6</td><td>3</td><td>3</td><td>214</td><td>2,568</td><td>1,284</td><td>642</td><td>642</td><td>162.1%</td><td>133.8%</td><td>100.3%</td><td><b>MoNuSAC</b></td></tr>
    <tr><td><b>160</b> (640)</td><td><b>16</b></td><td>8</td><td>4</td><td>4</td><td><b>160</b></td><td><b>2,560</b></td><td>1,280</td><td>640</td><td>640</td><td><b>161.6%</b></td><td><b>133.3%</b></td><td><b>100.0%</b></td><td><b>MoNuSAC</b></td></tr>
    <tr><td><b>160</b> (640)</td><td>20</td><td>10</td><td>5</td><td>5</td><td>128</td><td>2,560</td><td>1,280</td><td>640</td><td>640</td><td>161.6%</td><td>133.3%</td><td>100.0%</td><td><b>MoNuSAC</b></td></tr>
    <tr><td><b>160</b> (640)</td><td>24</td><td>12</td><td>6</td><td>6</td><td>107</td><td>2,568</td><td>1,284</td><td>642</td><td>642</td><td>162.1%</td><td>133.8%</td><td>100.3%</td><td><b>MoNuSAC</b></td></tr>
    <tr><td><b>160</b> (640)</td><td>32</td><td>16</td><td>8</td><td>8</td><td>80</td><td>2,560</td><td>1,280</td><td>640</td><td>640</td><td>161.6%</td><td>133.3%</td><td>100.0%</td><td><b>MoNuSAC</b></td></tr>
  </tbody>
</table>

### B. Mixed-Resolution `512px / 256px` Regime (`task_ratio = 1:2:2`, `GLaS = 264`, `MoNuSeg = 480`)

<table>
  <thead>
    <tr>
      <th rowspan="2"><code>ppc</code> (SAC Pool)</th>
      <th rowspan="2">Batch Size</th>
      <th colspan="3">Samples / Batch</th>
      <th rowspan="2">Batches / Epoch</th>
      <th rowspan="2">Patches / Epoch</th>
      <th colspan="3">Draws / Epoch</th>
      <th colspan="3">Pool Drawn / Epoch (%)</th>
      <th rowspan="2">Bottleneck Dataset</th>
    </tr>
    <tr>
      <th>GLaS</th><th>Seg</th><th>SAC</th>
      <th>GLaS</th><th>Seg</th><th>SAC</th>
      <th>GLaS</th><th>Seg</th><th>SAC</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><b>120</b> (480)</td><td>5</td><td>1</td><td>2</td><td>2</td><td>264</td><td>1,320</td><td>264</td><td>528</td><td>528</td><td>100.0%</td><td>110.0%</td><td>110.0%</td><td><b>GLaS</b> (264)</td></tr>
    <tr><td><b>120</b> (480)</td><td><b>10</b> <i>(used)</i></td><td>2</td><td>4</td><td>4</td><td><b>132</b></td><td><b>1,320</b></td><td>264</td><td>528</td><td>528</td><td><b>100.0%</b></td><td><b>110.0%</b></td><td><b>110.0%</b></td><td><b>GLaS</b> (264)</td></tr>
    <tr><td><b>120</b> (480)</td><td>15</td><td>3</td><td>6</td><td>6</td><td>88</td><td>1,320</td><td>264</td><td>528</td><td>528</td><td>100.0%</td><td>110.0%</td><td>110.0%</td><td><b>GLaS</b> (264)</td></tr>
    <tr><td><b>120</b> (480)</td><td>20</td><td>4</td><td>8</td><td>8</td><td>66</td><td>1,320</td><td>264</td><td>528</td><td>528</td><td>100.0%</td><td>110.0%</td><td>110.0%</td><td><b>GLaS</b> (264)</td></tr>
    <tr><td><b>120</b> (480)</td><td>25</td><td>5</td><td>10</td><td>10</td><td>53</td><td>1,325</td><td>265</td><td>530</td><td>530</td><td>100.4%</td><td>110.4%</td><td>110.4%</td><td><b>GLaS</b> (264)</td></tr>
    <tr><td><b>120</b> (480)</td><td>30</td><td>6</td><td>12</td><td>12</td><td>44</td><td>1,320</td><td>264</td><td>528</td><td>528</td><td>100.0%</td><td>110.0%</td><td>110.0%</td><td><b>GLaS</b> (264)</td></tr>
    <tr><td><b>160</b> (640)</td><td>5</td><td>1</td><td>2</td><td>2</td><td>320</td><td>1,600</td><td>320</td><td>640</td><td>640</td><td>121.2%</td><td>133.3%</td><td>100.0%</td><td><b>MoNuSAC</b> (640)</td></tr>
    <tr><td><b>160</b> (640)</td><td><b>10</b></td><td>2</td><td>4</td><td>4</td><td><b>160</b></td><td><b>1,600</b></td><td>320</td><td>640</td><td>640</td><td><b>121.2%</b></td><td><b>133.3%</b></td><td><b>100.0%</b></td><td><b>MoNuSAC</b> (640)</td></tr>
    <tr><td><b>160</b> (640)</td><td>15</td><td>3</td><td>6</td><td>6</td><td>107</td><td>1,605</td><td>321</td><td>642</td><td>642</td><td>121.6%</td><td>133.8%</td><td>100.3%</td><td><b>MoNuSAC</b> (640)</td></tr>
    <tr><td><b>160</b> (640)</td><td>20</td><td>4</td><td>8</td><td>8</td><td>80</td><td>1,600</td><td>320</td><td>640</td><td>640</td><td>121.2%</td><td>133.3%</td><td>100.0%</td><td><b>MoNuSAC</b> (640)</td></tr>
    <tr><td><b>160</b> (640)</td><td>25</td><td>5</td><td>10</td><td>10</td><td>64</td><td>1,600</td><td>320</td><td>640</td><td>640</td><td>121.2%</td><td>133.3%</td><td>100.0%</td><td><b>MoNuSAC</b> (640)</td></tr>
    <tr><td><b>160</b> (640)</td><td>30</td><td>6</td><td>12</td><td>12</td><td>54</td><td>1,620</td><td>324</td><td>648</td><td>648</td><td>122.7%</td><td>135.0%</td><td>101.3%</td><td><b>MoNuSAC</b> (640)</td></tr>
  </tbody>
</table>

- **How each percentage is calculated (Tables 3A & 3B):**
  - **`Draws / Epoch`:** `Batches per Epoch × Samples per Batch` (`k_d`).
  - **`Pool Drawn / Epoch (%)`:** `(Draws per Epoch / Dataset Pool Size) × 100` (e.g., `960 / 792 = 121.2%` means `1` full pass plus `21.2%` wrapped around).

![Batch Size and Epoch Size Coverage across 2:1:1 and 1:2:2](analysis_assets/batch_size_epoch_coverage.png)

---

## 4. Key Takeaways: How `ppc`, `batch_size`, and Epoch Size Interact

1. **`batch_size` Controls Steps per Epoch, Not Dataset Percentages:**
   - Doubling `batch_size` (`8 → 16 → 32` in `2:1:1`, or `10 → 20` in `1:2:2`) halves the number of gradient updates per epoch (`240 → 120 → 60`, or `132 → 66`) while keeping per-epoch pool coverage nearly identical (`121.2% / 100.0% / 100.0%` or `100.0% / 110.0% / 110.0%`), aside from small ceiling-rounding extras (`+0.3%` to `+1.7%`).
2. **`patches_per_class` (`120` vs `160`) Shifts Which Dataset Sets the Epoch Length:**
   - At **`ppc = 120`** (`480` MoNuSAC patches):
     - In `2:1:1` (`bs=16`), MoNuSeg (`480/4 = 120`) and MoNuSAC (`480/4 = 120`) set the epoch to `120` batches (`100.0%` coverage each), drawing **`121.2%`** of GLaS (`960` draws vs `792`).
     - In `1:2:2` (`bs=10`), GLaS (`264/2 = 132`) sets the epoch to `132` batches (`100.0%` coverage), drawing **`110.0%`** of MoNuSeg and MoNuSAC (`528` draws vs `480`).
   - At **`ppc = 160`** (`640` MoNuSAC patches), **MoNuSAC becomes the bottleneck in BOTH regimes**:
     - Epoch size expands by **`+33.3%`** in `2:1:1` (`1,920 → 2,560` patches/epoch, drawing `161.6%` of GLaS and `133.3%` of MoNuSeg).
     - Epoch size expands by **`+21.2%`** in `1:2:2` (`1,320 → 1,600` patches/epoch, drawing `121.2%` of GLaS and `133.3%` of MoNuSeg).
3. **Per-Epoch Exposure Summary (`2:1:1`, `bs=16`):**
   - Moving `ppc` from `120 → 160` increases per-epoch dataset draws from **`121.2% → 161.6%`** (GLaS), **`100.0% → 133.3%`** (MoNuSeg), and **`27.5% → 36.7%`** of all MoNuSAC foreground GT patches, while keeping MoNuSAC per-class nuclei pixel percentages fixed (`40.5% / 23.4% / 5.5% / 30.6%`).



flowchart TD A["Start Batch Aggregation (Batch size n)"] --&gt; B{"Select Super Task"} B -- "p = 0.7" --&gt; C["Segmentation Super Task<br />(448 × 448 patches)<br />Nuclei | Gland | Lumen"] B -- "p = 0.3" --&gt; D["Classification Super Task<br />(144 × 144 patches)<br />Tissue Type"] C --&gt; E["Repeat n times (for each sample in batch)"] D --&gt; E E --&gt; F["1\. Pick task dataset D\_t<br />with probability p\_t = 1/T"] F --&gt; G["2\. Draw 1 random patch ρ from D\_t"] G --&gt; H{"Batch has n patches?"} H -- "No" --&gt; E H -- "Yes" --&gt; I["Mixed Batch Ready<br />(contains patches from multiple tasks)"] I --&gt; J["Shared Encoder Φ<br />(Always updated)"] J --&gt; K["Task-Specific Decoders Ψ\_t<br />(Updated only if task t is in batch)"] K --&gt; L["Masked Cross-Entropy Loss<br />(Zero mask applied to non-task samples)"]