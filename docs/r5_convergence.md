# R5 — Convergence Analysis and Log-Likelihood Curves

[src/r5_convergence.py](../src/r5_convergence.py) analyzes the Baum–Welch convergence behavior of the three [R3](r3_initialization.md) initializations trained in [R4](r4_baum_welch.md), verifies EM monotonicity, evaluates sensitivity to the stopping tolerance, and generates the convergence plots in `outputs/r5/`.

```bash
python src/r5_convergence.py
```

---

## 1. Stopping Criterion

Each Baum–Welch run in [src/r4_baum_welch.py](../src/r4_baum_welch.py) computes the total training log-likelihood across all $K = 21$ independent volunteer sequences (`7,352` windows) after each parameter update $\lambda_k = (P_k, E_k, \pi_k)$:

$$\log L(\lambda_k) = \sum_{s=1}^{21} \log P\!\left(O^{(s)} \mid \lambda_k\right)$$

Training stops as soon as either condition holds:

1. **Absolute log-likelihood tolerance:**
   $$\Delta L_k = \log L(\lambda_k) - \log L(\lambda_{k-1}) < \varepsilon = 10^{-6}$$
2. **Iteration cap:** $k = 500$ updates (`max_iter = 500`).

The stopping check is evaluated after the final allowed update as well, so a run that reaches $\Delta L_k < 10^{-6}$ exactly on step 500 is still flagged as converged.

---

## 2. Convergence Summary Across Runs

All three runs satisfy the EM monotonicity guarantee ($\Delta L_k \ge 0$ at every iteration):

| Initialization | Iterations ($k$) | Converged | Monotone | Initial $\log L(\lambda_0)$ | Final $\log L(\lambda_k)$ | Total Gain | Final $\Delta L_k$ | 99% Gain Iter |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `informed_asymmetric` | `18` | Yes | Yes | `-4,976.07` | **`-1,784.57`** | `+3,191.50` | `5.48e-07` | `2` |
| `weak_sticky_random_seed123` | `211` | Yes | Yes | `-12,699.00` | **`-1,784.57`** | `+10,914.43` | `4.12e-07` | `193` |
| `dirichlet_random_seed42` | `500` | No (cap) | Yes | `-13,103.50` | `-3,592.95` | `+9,510.55` | `1.40e-04` | `7` |

Key convergence observations:

- **Fast direct convergence (`informed_asymmetric`):** Starts closest to the physical structure of the data (`-4,976.07`), achieves 99% of its total likelihood gain within just **2 iterations**, and meets $\Delta L_k < 10^{-6}$ at **iteration 18** (`final_delta = 5.48e-07`).
- **Saddle-plateau escapes (`weak_sticky_random_seed123`):** Rises sharply in the first 5 iterations to a plateau around `-3,959`, creeps slowly for ~115 iterations, then escapes upward in sharp bursts (peaking at `+702.9` at iter 132 and `+323.2` at iter 193) before converging cleanly at **iteration 211** (`final_delta = 4.12e-07`) to the exact same log-likelihood (`-1,784.571039`) as `informed_asymmetric`.
- **Stalled local plateau (`dirichlet_random_seed42`):** Climbs rapidly during the first 10 iterations to `-3,595.38`, then flattens out in a suboptimal basin (`-3,592.95`), still improving by only `1.40e-04` per step when it hits the `max_iter = 500` cap. Detailed comparison of the learned parameter matrices across initializations is left to **R7**.

---

## 3. Log-Likelihood vs. Iteration Plots

### 3.1 Training Log-Likelihood Trajectory

![Baum-Welch Log-Likelihood Convergence](../outputs/r5/r5_loglik_convergence.png)

- **Left panel (`k = 0..500`):** Shows the full training trajectory of all three runs, including the multi-step plateau escapes of `weak_sticky_random_seed123` and the cap reached by `dirichlet_random_seed42`.
- **Right panel (`k = 0..25`):** Zooms into the early iterations where `informed_asymmetric` converges rapidly to `-1,784.57`.

### 3.2 Per-Iteration Gain $\Delta L_k$ (Log Scale)

![Per-Iteration Log-Likelihood Gain](../outputs/r5/r5_step_gain_convergence.png)

Plotting $\Delta L_k$ on a log scale makes the stopping criterion $\varepsilon = 10^{-6}$ (red dashed line) directly visible: both converged runs cross cleanly below $10^{-6}$ with steep linear log-rate decay near the optimum, whereas `dirichlet_random_seed42` decays slowly above $10^{-4}$.

---

## 4. Why Choosing $\varepsilon = 10^{-6}$ Matters (Tolerance Sensitivity)

Evaluating looser tolerances on `weak_sticky_random_seed123` (saved in [r5_tolerance_sensitivity.csv](../outputs/r5/r5_tolerance_sensitivity.csv)) demonstrates why a tight threshold is essential in Baum–Welch:

| Tolerance ($\varepsilon$) | Stop Iteration | $\log L$ at Stop | Outcome on `weak_sticky_random_seed123` |
| :---: | :---: | ---: | :--- |
| `1e-1` | `19` | `-3,958.58` | Premature stop on Plateau 1 (`2,174` log-units lost) |
| `1e-2` | `168` | `-2,234.87` | Premature stop on Plateau 2 (`450` log-units lost) |
| `1e-3` | `204` | `-1,784.5713` | Escapes both plateaus; reaches optimal basin |
| `1e-4` | `206` | `-1,784.5711` | Escapes both plateaus; matches to 4 decimal places |
| `1e-6` | `211` | `-1,784.5710` | **Chosen criterion** — fully converged to 6 decimal places |

With a loose tolerance (`0.1` or `0.01`), EM stops prematurely during flat saddle plateaus long before reaching the best likelihood. Setting $\varepsilon = 10^{-6}$ avoids premature termination while adding only 7 extra iterations once the model enters the final basin.

---

## 5. Generated Files (`outputs/r5/`)

| File | Description |
| :--- | :--- |
| `r5_loglik_convergence.png` | Full (`0..500`) and early-zoom (`0..25`) log-likelihood vs. iteration plots |
| `r5_step_gain_convergence.png` | Log-scale per-iteration gain $\Delta L_k$ against the `tol = 1e-6` threshold |
| `r5_convergence_summary.csv` | Numerical convergence table (iterations, gains, monotonicity, 99% gain step) |
| `r5_tolerance_sensitivity.csv` | Simulated stopping iteration and log-likelihood across `tol ∈ {1e-1 .. 1e-6}` |
