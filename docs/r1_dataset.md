# R1 — Dataset, Preprocessing, and Discretization

## Learning Human Activity Regimes from Unlabeled Smartphone Inertial Streams

### 1. Dataset Source and Experimental Context

For Project 2, we use the public **Human Activity Recognition Using Smartphones (UCI HAR)** dataset from the UCI Machine Learning Repository:

- **Source:** https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones
- **DOI:** `10.24432/C54S4K`
- **Creators:** Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra, and Jorge L. Reyes-Ortiz (*Smartlab, Università degli Studi di Genova & Universitat Politècnica de Catalunya*).

In the experiment, **30 volunteers** (aged 19–48) wore a Samsung Galaxy S II smartphone mounted on the waist while performing daily physical routines (*Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying*). The embedded 3-axial accelerometer and gyroscope recorded linear acceleration and angular velocity at a constant rate of **50 Hz**.

Why this dataset is a strong fit for unsupervised Hidden Markov Model (HMM) learning:
1. **Temporal persistence (Markovian structure):** Human physical states persist across many consecutive seconds rather than switching randomly at every instant, creating naturally structured state transitions.
2. **Continuous-to-discrete physical observability:** Raw accelerometer streams are continuous and noisy, requiring principled discretization into finite observation symbols ($M = 6$).
3. **Post-training verifiability:** Although true activity labels exist in the archive, **all labels are stripped prior to preprocessing and Baum–Welch training**, and quarantined solely for post-training interpretation (`R6`) and Viterbi decoding evaluation (`R8`).

---

### 2. Dataset Size and Sequence Structure

Raw 50 Hz sensor streams are segmented into fixed-width sliding windows of **2.56 seconds** (`128` readings per window) with **50% overlap** (`1.28 s` step stride). Each volunteer appears as a single chronological contiguous block of windows:

| Split | Volunteers (Sequences) | Total Windows | Min Sequence Length | Max Sequence Length | Mean Sequence Length |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Train** | `21` | `7,352` | `281` steps | `409` steps | `350.1` steps |
| **Test** | `9` | `2,947` | `288` steps | `381` steps | `327.4` steps |
| **Total** | **`30`** | **`10,299`** | `281` steps | `409` steps | `343.3` steps |

**Sequence boundary preservation:** Rather than concatenating all `7,352` training windows into one artificial chain (which would introduce 20 fake cross-person transitions), we preserve the **21 independent volunteer sequences** $O^{(1)}, O^{(2)}, \dots, O^{(21)}$ in `data/processed/train_sequences.csv` (and the 9 held-out volunteer sequences in `data/processed/test_sequences.csv` for `R8`).

---

### 3. Strict Unsupervised Label Isolation

In compliance with the Project 2 specification:
> *"Work on a training dataset that contains only observation sequences, with no hidden-state labels... If a dataset includes true hidden labels, remove them during training. The labels may be used only afterwards to evaluate the learned model."*

- `data/processed/train_sequences.csv` and `data/processed/test_sequences.csv` contain **zero activity labels** (`subject_id`, `seq_length`, `symbol_ids` only).
- Discretization thresholds are estimated **strictly from unlabeled training inertial signals** (`train` split only) and applied unchanged to `test`.
- Ground-truth labels (`y_train.txt`, `y_test.txt`) are isolated inside `data/processed/eval_only/` with a warning `README.md` so they are never touched until post-training evaluation (`R6` / `R8`).

---

### 4. Continuous Feature Extraction & Unsupervised 2D Discretization

#### 4.1 Physical Quantities Extracted per Window (Pure NumPy)

Using the raw `128`-sample inertial signals (measured in units of standard gravity $g \approx 9.81\text{ m/s}^2$, where a `0.3 Hz` low-pass Butterworth filter separates total acceleration $\mathbf{a}^{\text{total}}$ into dynamic body acceleration $\mathbf{b}$ and gravitational acceleration $\mathbf{g} = \mathbf{a}^{\text{total}} - \mathbf{b}$), we compute two physically complementary summary quantities for every window $t$:

1. **Dynamic Motion Intensity ($m_t$, in $g$):** Root-mean-square (RMS) magnitude of 3D dynamic body acceleration across the 128 samples:
   $$m_t = \sqrt{\frac{1}{128}\sum_{s=1}^{128}\left(b_{x,t,s}^2 + b_{y,t,s}^2 + b_{z,t,s}^2\right)}$$
   Stationary postures hover near $0.01\text{–}0.05\,g$, whereas walking and stair navigation produce $0.25\text{–}0.60\,g$.

2. **Vertical Posture Alignment ($g_{x,t}$, in $g$):** Window mean of the X-axis gravitational acceleration component:
   $$g_{x,t} = \frac{1}{128}\sum_{s=1}^{128}\left(a^{\text{total}}_{x,t,s} - b_{x,t,s}\right)$$
   Because the smartphone is worn vertically on the waist, an **upright torso** aligns the phone's X-axis with gravity ($g_{x,t} \approx +1.0\,g$), whereas a **horizontal (laying) torso** rotates the X-axis perpendicular to gravity ($g_{x,t} \approx 0.0\,g$).

Why a 2D physical summary outperforms 1D energy binning: a 1D motion-energy feature alone cannot distinguish *Laying* from *Standing/Sitting* because both have near-zero dynamic acceleration. Pairing **Motion Intensity** with **Posture Alignment** preserves physical observability while keeping the symbol alphabet compact ($M = 6$).

#### 4.2 Unsupervised Thresholding via Sequential 1D Otsu Variance Maximization

Because roughly 55% of all windows are stationary ($m_t < 0.19\,g$) and 45% involve active locomotion ($m_t \ge 0.19\,g$), naive equal-frequency tertiles (33% / 67%) would slice directly through low-amplitude stationary sensor noise (`~0.015 g`) and mix stationary windows with walking windows.

Instead, we determine all cutoffs **from scratch in NumPy** using **sequential 1D Otsu between-class variance maximization** on the unlabeled training empirical histogram (`256` bins):
$$\tau^* = \arg\max_{\tau} \; \omega_0(\tau)\,\omega_1(\tau)\,\bigl(\mu_0(\tau) - \mu_1(\tau)\bigr)^2$$

1. **Posture Tilt Cutoff ($\tau_{\text{tilt}}$):** Otsu's method on unlabeled training $g_{x,t}$ locates the exact bimodal valley between horizontal and upright postures at **$\tau_{\text{tilt}} = 0.5253\,g$** ($g_{x,t} < 0.5253\,g \implies \text{Horizontal}$; $g_{x,t} \ge 0.5253\,g \implies \text{Upright}$).
2. **Low vs. Active Motion Cutoff ($\tau_{\text{low}}$):** Otsu's method on unlabeled training $m_t$ locates the bimodal valley between stationary and moving windows at **$\tau_{\text{low}} = 0.1938\,g$**.
3. **Medium vs. High Motion Cutoff ($\tau_{\text{high}}$):** Applying Otsu's method to the active tail ($m_t \ge \tau_{\text{low}}$) splits moderate locomotion from high-impact locomotion at **$\tau_{\text{high}} = 0.3834\,g$**.

#### 4.3 Finite Observation Alphabet ($M = 6$ Symbols)

Each window's `(posture_bin, motion_bin)` pair maps deterministically to `symbol_id = posture_bin * 3 + motion_bin`, grouping the three upright symbols (`O0–O2`) followed by the three horizontal symbols (`O3–O5`):

| Symbol ID | Code | Name | Motion Rule ($m_t$) | Posture Rule ($g_{x,t}$) | Train Count (%) | Test Count (%) | Physical Meaning |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: | :--- |
| `0` | `O0` | `Low_Upright` | $< 0.1938\,g$ | $\ge 0.5253\,g$ | `2,625` (`35.70%`) | `1,012` (`34.34%`) | Stationary with vertical torso |
| `1` | `O1` | `Medium_Upright` | $[0.1938, 0.3834)\,g$ | $\ge 0.5253\,g$ | `2,087` (`28.39%`) | `1,076` (`36.51%`) | Moderate steady upright locomotion |
| `2` | `O2` | `High_Upright` | $\ge 0.3834\,g$ | $\ge 0.5253\,g$ | `1,218` (`16.57%`) | `322` (`10.93%`) | High-impact / vigorous upright locomotion |
| `3` | `O3` | `Low_Horizontal` | $< 0.1938\,g$ | $< 0.5253\,g$ | `1,375` (`18.70%`) | `531` (`18.02%`) | Stationary / resting horizontally |
| `4` | `O4` | `Medium_Horizontal` | $[0.1938, 0.3834)\,g$ | $< 0.5253\,g$ | `32` (`0.44%`) | `6` (`0.20%`) | Shifting posture / rolling while horizontal |
| `5` | `O5` | `High_Horizontal` | $\ge 0.3834\,g$ | $< 0.5253\,g$ | `15` (`0.20%`) | `0` (`0.00%`) | Abrupt movement / transition while horizontal |

Every symbol has strictly positive support in the training set (`min count = 15`), preventing zero-count columns during Baum–Welch emission re-estimation.

---

### 5. Exploratory Diagnostic Visualizations

Generated automatically by `python src/r1_dataset.py` into `outputs/r1/`:

1. **`outputs/r1/r1_feature_space_discretization.png`** — 2D scatter plot of `(motion_rms_g, gravity_x_g)` across all `7,352` unlabeled training windows alongside the marginal bimodal histogram and Otsu decision boundaries.
2. **`outputs/r1/r1_symbol_distribution.png`** — Comparison of discrete symbol proportions (`O0`–`O5`) between the 21-subject training split and 9-subject test split, showing consistent cross-subject generalization.
3. **`outputs/r1/r1_sample_subject_timeline.png`** — Chronological trajectory of Subject 1 (`347` windows), illustrating persistent stretches of `O0` (upright stillness), `O3` (horizontal rest), and `O1`/`O2` (upright locomotion).

---

### 6. Quick Handoff Guide for `R2`–`R8` Teammates

#### Loading the Unlabeled Training & Test Sequences (`R3`–`R5`, `R7`, `R8`)

```python
import csv
from pathlib import Path
import numpy as np

sequences = []
with Path("data/processed/train_sequences.csv").open("r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        sequences.append(np.array([int(x) for x in row["symbol_ids"].split()], dtype=np.int64))
# sequences is a list of 21 integer NumPy arrays with values in {0, 1, 2, 3, 4, 5} (M = 6)
```

#### Important Implementation Tips for Downstream Requirements
- **Model Design (`R2`):** Although UCI HAR originally has 6 activity labels, our 2D symbols (`O0`–`O5`) separate **4 physical regimes** cleanly (*Upright Stationary* [sitting/standing], *Horizontal Resting* [laying], *Moderate Locomotion* [walking/steady stairs], and *High-Impact Locomotion* [downstairs/vigorous]). Choosing `N = 4` (or `N = 3` if grouping all locomotion together) is recommended over `N = 6`, since sitting and standing both emit `O0 (Low_Upright)`.
- **Numerical Scaling (`R4`):** Because each subject sequence is `281`–`409` time steps long, unscaled forward/backward probabilities $\alpha_t(i)$ will underflow 64-bit floats (`0.0`) after ~50 steps. Use **Rabiner's scaling factors** $c_t = \sum_{i=1}^{N}\tilde{\alpha}_t(i)$ (where $\log P(O \mid \lambda) = \sum_{t=1}^{T}\log c_t$) or log-space `logsumexp` implemented in NumPy.
- **Multi-Sequence Baum–Welch (`R4`):** Accumulate expected initial counts $\gamma_1^{(k)}(i)$, transition counts $\sum_t \xi_t^{(k)}(i, j)$, and emission counts $\sum_{t: O_t^{(k)}=m}\gamma_t^{(k)}(i)$ across all $K = 21$ training sequences before normalizing `pi`, `P`, and `E` at each EM step.
- **Rare Horizontal-Motion Symbols (`R4`, `R8`):** Because `O4` (`0.44%` train, `0.20%` test) and `O5` (`0.20%` train, `0%` test) are rare, use a small epsilon floor or safe `log` guard against zero-probability emissions during Baum–Welch updates and Viterbi decoding.
- **Post-Training Evaluation (`R6`, `R8`):** Only *after* Baum–Welch has converged, inspect `data/processed/eval_only/train_ground_truth.csv` and `test_ground_truth.csv` to compare learned states and Viterbi-decoded paths against the true physical activities.
