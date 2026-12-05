# R3 — HMM Parameter Initialization

## Asymmetric Initializations for $P$, $E$, and $\pi$

### 1. Model Dimensions & Parameter Conventions

Following [R1](r1_dataset.md) and [R2](r2_model_design.md), the discrete HMM uses **$N = 4$ hidden states** and **$M = 6$ observation symbols** (`O0`–`O5` from [symbol_codebook.csv](../data/processed/symbol_codebook.csv)):

| Parameter | Shape | Meaning | Stochasticity Constraint |
| :--- | :---: | :--- | :--- |
| Transition matrix $P$ | `4 × 4` | $P_{ij} = P(S_{t+1} = j \mid S_t = i)$ | $P_{ij} \ge 0$, $\sum_{j=0}^{3} P_{ij} = 1.0\;\forall i$ |
| Emission matrix $E$ | `4 × 6` | $E_{im} = P(O_t = m \mid S_t = i)$ | $E_{im} \ge 0$, $\sum_{m=0}^{5} E_{im} = 1.0\;\forall i$ |
| Initial distribution $\pi$ | `4` | $\pi_i = P(S_1 = i)$ | $\pi_i \ge 0$, $\sum_{i=0}^{3} \pi_i = 1.0$ |

State indices `0–3` follow the R2 handoff order:
- `0` (`S0_Upright_Stillness`): Upright stillness (sitting/standing)
- `1` (`S1_Horizontal_Rest`): Horizontal rest (laying)
- `2` (`S2_Moderate_Upright`): Moderate upright movement (walking)
- `3` (`S3_Vigorous_Upright`): Vigorous upright movement (brisk/high-impact steps)

---

### 2. Why Asymmetric, Strictly Positive Initializations Matter

In Baum–Welch (EM for HMMs), initializing $P$ or $E$ with identical uniform rows (e.g., all entries equal to $1/N$ or $1/M$) creates a **symmetry trap**: every hidden state receives identical posterior responsibilities $\gamma_t(i)$, so the EM updates preserve identical rows across iterations and fail to specialize states. Similarly, hard `0.0` entries are fixed points of multiplicative EM updates and can never recover from a zero initialization.

To guarantee symmetry breaking and support downstream comparison in **R7**, [src/r3_initialization.py](../src/r3_initialization.py) provides **three distinct, asymmetric, strictly positive initializations**:

1. **`informed_asymmetric`** (`init_informed_asymmetric()`):
   - **Transition matrix $P$:** Sticky-state diagonal (`0.72`–`0.82`, distinct per state) reflecting temporal persistence in human activity windows, with asymmetric off-diagonal transitions (e.g., upright movement states transition more readily to each other or to upright stillness than directly to horizontal rest).
   - **Emission matrix $E$:** Anchored to the R2 physical hypotheses (`S0 → O0`, `S1 → O3`, `S2 → O1`, `S3 → O2`) with small strictly positive mass (`≥ 0.01`) on secondary and rare horizontal-motion symbols (`O4`, `O5`).
   - **Initial distribution $\pi$:** `[0.40, 0.25, 0.20, 0.15]`.

2. **`dirichlet_random_seed42`** (`init_dirichlet_random(seed=42)`):
   - **Uninformed random baseline:** Samples every row of $P$, $E$, and $\pi$ independently from $\text{Dirichlet}(\mathbf{1})$ using `numpy.random.default_rng(42)`.
   - Introduces zero domain bias while ensuring all rows are asymmetric and strictly positive (`min > 0.014`).

3. **`weak_sticky_random_seed123`** (`init_weak_sticky_random(seed=123)`):
   - **Weakly diagonal-biased random baseline:** Samples $P$ rows from $\text{Dirichlet}(\boldsymbol{\alpha}_i)$ with mild per-state diagonal concentration ($\alpha_{ii} = 3.0 + 0.4i$, $\alpha_{ij}=1.0$ for $i \ne j$), $E$ rows from $\text{Dirichlet}(1.5 \cdot \mathbf{1}_6)$, and $\pi$ from $\text{Dirichlet}([2.0, 1.5, 1.2, 1.0])$.
   - Useful in **R7** as an intermediate regime between uninformed random and domain-informed initializations.

---

### 3. Validation & Verification

`validate_hmm_params(P, E, pi)` in [src/r3_initialization.py](../src/r3_initialization.py) asserts:
- Exact shapes: `P` is `(4, 4)`, `E` is `(4, 6)`, and `pi` is `(4,)`.
- All entries are finite and non-negative (`>= 0.0`).
- Every row of `P`, every row of `E`, and `pi` sums to `1.0` within `1e-9`.

Running the standalone script also verifies that no initialization has identical rows in `P` or `E`, and that all initializations are pairwise distinct:

```bash
py src/r3_initialization.py
```

---

### 4. Handoff to R4 & R7

Downstream Baum–Welch (`R4`) and initialization comparison (`R7`) modules can import the initializations and validator directly:

```python
from src.r3_initialization import get_initializations, validate_hmm_params

inits = get_initializations()
P, E, pi = inits["informed_asymmetric"]
```
