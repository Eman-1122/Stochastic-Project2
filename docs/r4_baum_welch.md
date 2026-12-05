# R4 — Baum–Welch Algorithm (implemented from scratch)

[src/r4_baum_welch.py](../src/r4_baum_welch.py) implements the full Baum–Welch (EM) learning algorithm for the discrete HMM from [R2](r2_model_design.md) ($N = 4$ hidden states, $M = 6$ symbols). It uses only NumPy. `hmmlearn` appears only in the test file, as an independent reference check, which the project allows.

```bash
python src/r4_baum_welch.py           # train from all three R3 initializations, write outputs/r4/
python tests/test_r4_baum_welch.py    # verification suite (8 checks)
```

---

## 1. Forward probabilities (scaled)

Sequences are 281–409 steps long, so unscaled $\alpha_t(i)$ underflows to `0.0`. We use Rabiner's scaling. At each step we normalise $\alpha$ and keep the normaliser $c_t$:

$$\tilde\alpha_1(i) = \pi_i\,E_i(o_1), \qquad \tilde\alpha_t(j) = \Big[\sum_i \hat\alpha_{t-1}(i)\,P_{ij}\Big]E_j(o_t)$$

$$c_t = \sum_j \tilde\alpha_t(j), \qquad \hat\alpha_t(j) = \tilde\alpha_t(j)/c_t, \qquad \log P(O\mid\lambda) = \sum_{t=1}^{T} \log c_t$$

Function: `forward_scaled(obs, P, E, pi) -> (alpha_hat, c)`.

## 2. Backward probabilities (scaled with the same $c_t$)

$$\hat\beta_T(i) = 1, \qquad \hat\beta_t(i) = \frac{1}{c_{t+1}}\sum_j P_{ij}\,E_j(o_{t+1})\,\hat\beta_{t+1}(j)$$

Function: `backward_scaled(obs, P, E, c) -> beta_hat`.

## 3. $\gamma$ and $\xi$

With this scaling the posteriors need no extra normalisation:

$$\gamma_t(i) = P(S_t=i\mid O,\lambda) = \hat\alpha_t(i)\,\hat\beta_t(i)$$

$$\xi_t(i,j) = P(S_t=i, S_{t+1}=j\mid O,\lambda) = \frac{\hat\alpha_t(i)\,P_{ij}\,E_j(o_{t+1})\,\hat\beta_{t+1}(j)}{c_{t+1}}$$

Function: `compute_gamma_xi(...) -> gamma (T×N), xi ((T−1)×N×N)` (vectorised, no Python loop over $i,j$).

## 4. Re-estimation formulas (K = 21 independent sequences)

Each volunteer is a separate sequence that starts from $\pi$ (see [R1](r1_dataset.md)). Expected counts are summed over all sequences before normalising:

$$\pi_i = \frac{1}{K}\sum_{k=1}^{K}\gamma^{(k)}_1(i)$$

$$P_{ij} = \frac{\sum_k\sum_{t=1}^{T_k-1}\xi^{(k)}_t(i,j)}{\sum_k\sum_{t=1}^{T_k-1}\gamma^{(k)}_t(i)}$$

$$E_{im} = \frac{\sum_k\sum_{t:\,o^{(k)}_t=m}\gamma^{(k)}_t(i)}{\sum_k\sum_{t=1}^{T_k}\gamma^{(k)}_t(i)}$$

Function: `baum_welch_step(sequences, P, E, pi) -> (P_new, E_new, pi_new, logL_of_input_params)`.

## 5. Iteration loop

`baum_welch(sequences, P0, E0, pi0, tol=1e-6, max_iter=500)` repeats the E-step and M-step. It returns a `BaumWelchResult` with `P`, `E`, `pi`, `log_likelihoods` and `n_iter`, plus `converged` and `stopping_rule`.

- **Stopping rule:** stop when $\log L(\lambda_k) - \log L(\lambda_{k-1}) < 10^{-6}$, or after 500 updates.
- `log_likelihoods[k]` is the training log-likelihood after $k$ updates. Index 0 is the initialisation. R5 can plot this list directly.
- **Safety check:** EM must never decrease the likelihood, so the loop raises an error if a decrease larger than round-off appears.
- **Converging at the cap:** the stopping test is also applied after the last allowed update, so a run that converges exactly at `max_iter` is reported as `converged=True`.
- **Zero-denominator guard:** if a state gets no expected visits, its denominator in the re-estimation formulas is 0. That state keeps its previous row of $P$/$E$ instead of turning into `NaN`. This does not happen on our data; it is a defensive check.

---

## 6. Results on the training data (handoff to R5–R8)

| R3 initialization | Updates | Converged | Initial train log L | Final train log L | Held-out test log L |
| :--- | :---: | :---: | ---: | ---: | ---: |
| `informed_asymmetric` | 18 | Yes | −4,976.07 | **−1,784.57** | −668.00 |
| `dirichlet_random_seed42` | 500 | No (cap) | −13,103.50 | −3,592.95 | −1,224.00 |
| `weak_sticky_random_seed123` | 211 | Yes | −12,699.00 | **−1,784.57** | −668.00 |

Observations for R6/R7. These are reported here and left for those tasks to interpret.

- `informed_asymmetric` and `weak_sticky_random_seed123` reach **the same maximum** (identical log L to 6 decimals). Their states are only **relabelled**: for example, "O3 / horizontal rest" is state 1 in the first run and state 0 in the second. This is the label-permutation effect predicted in R2.
- `dirichlet_random_seed42` gets stuck in a **worse local maximum**, about 1,808 log-units lower. Two of its states share symbol `O1` and switch back and forth with each other, while one state mixes `O2` with `O3`. The likelihood is still rising, but only by about $10^{-4}$ per iteration at the cap. A test run of 3,000 iterations gained just 0.05 more, so the cap does not change the conclusion.
- Some learned entries are effectively 0 (for example, $E$ of `O4`/`O5` in upright states). These are genuine EM estimates, not errors. Test sequences contain no symbol that every state assigns zero probability, so the held-out likelihood stays finite.

Files written to `outputs/r4/`:

| File | Content |
| :--- | :--- |
| `r4_params_<init>.json` | learned `P`, `E`, `pi`, number of iterations, convergence flag, stopping rule |
| `r4_loglik_history_<init>.csv` | `iteration, log_likelihood` for each run (input for the R5 plot) |
| `r4_summary.csv` | table above |

Loading learned parameters in R6/R7/R8:

```python
from src.r4_baum_welch import load_result, load_sequences, sequence_log_likelihood
P, E, pi = load_result("informed_asymmetric")
```

---

## 7. Verification (debugging)

`tests/test_r4_baum_welch.py` checks the implementation against independent methods. All 8 checks pass:

1. **Forward vs brute force:** $\log P(O\mid\lambda)$ equals the log of the sum over every hidden path (20 random models, $T \le 6$), within $10^{-10}$.
2. **Scaled vs log-space:** on the real 347-step sequence of subject 1, the scaled forward pass matches an independent `logsumexp` forward pass for all three R3 initializations.
3. **Posterior consistency:** each row of $\gamma$ sums to 1, each $\xi_t$ sums to 1, $\sum_j \xi_t(i,j)=\gamma_t(i)$ and $\sum_i \xi_t(i,j)=\gamma_{t+1}(j)$, and $\gamma,\xi$ match brute-force enumeration.
4. **EM step vs textbook:** one re-estimation step over 4 sequences matches a naive unscaled loop implementation within $10^{-12}$.
5. **Monotonicity:** on the real training data the log-likelihood never decreases, for every initialization. All learned matrices pass `validate_hmm_params`.
6. **Reference library:** after 25 iterations from the same start, `P`, `E`, `pi` and log L match `hmmlearn.CategoricalHMM` within $10^{-8}$. This uses hmmlearn for comparison only and is skipped if it is not installed.
7. **Zero-denominator guard:** with an unreachable state, one EM step returns finite, valid matrices and keeps that state's rows (the previous version produced `NaN`).
8. **Converged at `max_iter`:** setting `max_iter` to the exact convergence iteration gives `converged=True` and the same parameters as the uncapped run.
