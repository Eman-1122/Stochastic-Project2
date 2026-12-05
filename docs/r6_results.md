# R6 — Results & Hidden State Interpretation

[src/r6_results.py](../src/r6_results.py) interprets the learned HMM parameters $(P, E, \pi)$ from [R4](r4_baum_welch.md) and evaluates the hidden states against the held-aside UCI HAR activity labels in `data/processed/eval_only/`. All mathematical computations use only NumPy.

```bash
python src/r6_results.py
```

---

## 1. Learned Model Overview (`informed_asymmetric`)

Among the three [R3](r3_initialization.md) initializations trained in R4, `informed_asymmetric` and `weak_sticky_random_seed123` both converge to the same best log-likelihood (`-1,784.57` on train, `-668.00` on test). `informed_asymmetric` preserves the [R2](r2_model_design.md) state ordering directly, whereas `weak_sticky_random_seed123` reaches the identical solution up to a state-label permutation (`S0 <-> S1`, `S2 <-> S3`). Detailed multi-initialization comparison is left to **R7**.

---

## 2. Emission Matrix $E$ and Dominant Symbols

| State | Dominant Symbol(s) | $E_{i, \text{dom}}$ | Secondary Emissions | Interpretation |
| :---: | :--- | :---: | :--- | :--- |
| `S0` | `O0` (`Low_Upright`) | `0.9912` | `O1` (`0.0088`) | **Upright stillness** — minimal dynamic motion with vertical torso |
| `S1` | `O3` (`Low_Horizontal`) | `0.9669` | `O4` (`0.0225`), `O5` (`0.0105`) | **Horizontal rest** — lying posture with occasional posture shifts |
| `S2` | `O1` (`Medium_Upright`) | `0.9927` | `O2` (`0.0058`), `O0` (`0.0015`) | **Moderate upright movement** — steady locomotion |
| `S3` | `O2` (`High_Upright`) | `0.9640` | `O1` (`0.0360`) | **Vigorous upright movement** — high-impact / brisk locomotion |

Each state has a sharp, nearly unimodal emission distribution, matching the four-state design hypothesized in R2.

---

## 3. Transition Matrix $P$, Dwell Times, and Stationary Distribution

All four states are strongly persistent ($P_{ii} > 0.93$). Each sensor window advances by `1.28 s` (`2.56 s` window with 50% overlap), giving expected dwell times $\mathbb{E}[D_i] = 1 / (1 - P_{ii})$:

| State | $P_{ii}$ (Self-Transition) | Expected Dwell (windows) | Expected Dwell (sec) | Stationary $\pi_\infty$ | Main Outgoing Transitions |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `S0` | `0.9834` | `60.12` | `77.0 s` | `24.75%` | `S0 -> S1` (`0.0166`) |
| `S1` | `0.9691` | `32.32` | `41.4 s` | `13.31%` | `S1 -> S2` (`0.0274`), `S1 -> S3` (`0.0022`), `S1 -> S0` (`0.0014`) |
| `S2` | `0.9503` | `20.13` | `25.8 s` | `37.41%` | `S2 -> S3` (`0.0409`), `S2 -> S0` (`0.0088`) |
| `S3` | `0.9365` | `15.74` | `20.1 s` | `24.53%` | `S3 -> S2` (`0.0609`), `S3 -> S0` (`0.0026`) |

- **Initial distribution $\pi$:** $\pi_0 = 1.0$, reflecting that every volunteer's recording protocol begins with upright stillness (`STANDING` emitting `O0`).
- **Transition structure:** Transitions follow the physical recording order (`S0 -> S1 -> S2 <-> S3 -> S0`). Direct jumps between upright stillness (`S0`) and vigorous movement (`S3`) are near zero, and locomotion states (`S2`, `S3`) do not transition directly into horizontal rest (`S1`) without passing through upright stillness (`S0`).

---

## 4. Post-Training Ground-Truth Evaluation (`eval_only/`)

After training, we decode the per-window MAP hidden state $\hat{s}_t = \arg\max_i \gamma_t(i)$ using `forward_scaled`, `backward_scaled`, and `compute_gamma_xi` from [src/r4_baum_welch.py](../src/r4_baum_welch.py) (full Viterbi path decoding is left to **R8**) and cross-tabulate against the true UCI HAR activity labels.

### 4.1 Training Set (21 subjects, 7,352 windows)

| True Activity | `S0` | `S1` | `S2` | `S3` | Total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `STANDING` | `1,374` | `0` | `0` | `0` | `1,374` |
| `SITTING` | `1,271` | `15` | `0` | `0` | `1,286` |
| `LAYING` | `0` | `1,407` | `0` | `0` | `1,407` |
| `WALKING` | `0` | `0` | `1,112` | `114` | `1,226` |
| `WALKING_UPSTAIRS` | `0` | `0` | `762` | `311` | `1,073` |
| `WALKING_DOWNSTAIRS` | `0` | `0` | `174` | `812` | `986` |
| **State Total** | **`2,645`** | **`1,422`** | **`2,048`** | **`1,237`** | **`7,352`** |

### 4.2 Held-Out Test Set (9 subjects, 2,947 windows)

| True Activity | `S0` | `S1` | `S2` | `S3` | Total |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `STANDING` | `530` | `0` | `2` | `0` | `532` |
| `SITTING` | `491` | `0` | `0` | `0` | `491` |
| `LAYING` | `0` | `537` | `0` | `0` | `537` |
| `WALKING` | `0` | `0` | `465` | `31` | `496` |
| `WALKING_UPSTAIRS` | `0` | `0` | `438` | `33` | `471` |
| `WALKING_DOWNSTAIRS` | `0` | `0` | `171` | `249` | `420` |
| **State Total** | **`1,021`** | **`537`** | **`1,076`** | **`313`** | **`2,947`** |

### 4.3 Physical Interpretation

1. **`S0` (`Upright Stillness`) = `STANDING` + `SITTING`:**
   - Captures `100%` of `STANDING` and `98.8%` of `SITTING` on train (`99.6%` and `100%` on test), with `100%` static-upright purity.
   - `STANDING` and `SITTING` merge into one state because both keep the torso upright (`O0`) with near-zero dynamic acceleration, making them indistinguishable from the 2D discretized features alone.
2. **`S1` (`Horizontal Rest`) = `LAYING`:**
   - Captures `100%` of `LAYING` on both train (`1,407 / 1,407`) and test (`537 / 537`), with `98.9%` purity on train and `100%` on test. Only 15 `SITTING` windows with tilted posture map to `S1` on train.
3. **`S2` (`Moderate Upright`) = `WALKING` + most `WALKING_UPSTAIRS`:**
   - Captures `90.7%` of `WALKING` and `71.0%` of `WALKING_UPSTAIRS` on train (`93.8%` and `93.0%` on test).
4. **`S3` (`Vigorous Upright`) = `WALKING_DOWNSTAIRS` + high-intensity steps:**
   - Captures `82.4%` of `WALKING_DOWNSTAIRS` on train (`59.3%` on test), alongside brisk segments of `WALKING_UPSTAIRS` and `WALKING`. Descending stairs produces sharper heel-strike dynamic acceleration (`O2`), separating it from level and upstairs walking.

---

## 5. Code Reference (`src/r6_results.py`)

- `stationary_distribution(P, tol=1e-12, max_iter=10000)`: Computes the long-run stationary distribution $\pi_\infty$ of $P$ via NumPy power iteration.
- `expected_dwell_times(P)`: Returns expected state dwell times $1 / (1 - P_{ii})$ in windows and seconds (`1.28 s` per step).
- `emission_entropy(E)`: Computes Shannon entropy (in bits) for each state's emission distribution.
- `load_sequences_by_subject(path)` / `load_ground_truth(path)`: Loads per-subject symbol sequences and `eval_only` activity labels.
- `decode_map_states(sequences_by_subject, P, E, pi)`: Computes posterior marginals $\gamma_t$ via R4's scaled forward-backward pass and returns $\arg\max_i \gamma_t(i)$.
- `build_confusion_matrix(gt_by_subject, decoded_by_subject, activities, n_states)`: Builds the `6 x 4` activity-by-state count matrix.
- `build_state_summary(P, E, train_conf, activities)`: Collects per-state emission, transition, dwell, stationary, and ground-truth purity metrics.
- `save_csv_outputs(...)` / `make_plots(...)`: Writes CSV tables (`r6_state_summary.csv`, `r6_train_confusion.csv`, `r6_test_confusion.csv`) and heatmaps (`r6_transition_emission_heatmaps.png`, `r6_state_activity_alignment.png`) to `outputs/r6/`.
