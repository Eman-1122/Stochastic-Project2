"""R4: Baum-Welch (EM) for a discrete HMM in pure NumPy. Formulas and notation: docs/r4_baum_welch.md."""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.r3_initialization import (  # noqa: E402
    N_STATES,
    STATE_NAMES,
    SYMBOL_CODES,
    get_initializations,
    validate_hmm_params,
)

TRAIN_CSV = ROOT / "data" / "processed" / "train_sequences.csv"
TEST_CSV = ROOT / "data" / "processed" / "test_sequences.csv"
OUT_DIR = ROOT / "outputs" / "r4"

DEFAULT_TOL = 1e-6
DEFAULT_MAX_ITER = 500


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_sequences(path: Path = TRAIN_CSV) -> list[np.ndarray]:
    """Load the unlabeled symbol sequences written by R1 (one row per subject)."""
    sequences: list[np.ndarray] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seq = np.array([int(x) for x in row["symbol_ids"].split()], dtype=np.int64)
            assert len(seq) == int(row["seq_length"]), f"Length mismatch for subject {row['subject_id']}"
            sequences.append(seq)
    return sequences


def _check_obs(obs: np.ndarray, m_symbols: int) -> np.ndarray:
    obs = np.asarray(obs, dtype=np.int64)
    if obs.ndim != 1 or obs.size == 0:
        raise ValueError("Observation sequence must be a non-empty 1-D integer array.")
    if obs.min() < 0 or obs.max() >= m_symbols:
        raise ValueError(f"Observation symbols must lie in [0, {m_symbols - 1}].")
    return obs


# ---------------------------------------------------------------------------
# Forward / backward (scaled)
# ---------------------------------------------------------------------------
def forward_scaled(obs: np.ndarray, P: np.ndarray, E: np.ndarray, pi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scaled forward pass -> (alpha_hat (T, N), scaling factors c (T,)); log P(O) = sum(log c)."""
    obs = _check_obs(obs, E.shape[1])
    T, N = len(obs), P.shape[0]
    alpha_hat = np.empty((T, N), dtype=np.float64)
    c = np.empty(T, dtype=np.float64)

    a = pi * E[:, obs[0]]
    for t in range(T):
        if t > 0:
            a = (alpha_hat[t - 1] @ P) * E[:, obs[t]]
        c[t] = a.sum()
        if not c[t] > 0.0:
            raise FloatingPointError(
                f"Observation sequence has zero probability under the model at t={t} "
                f"(symbol {obs[t]}). An emission probability has collapsed to 0."
            )
        alpha_hat[t] = a / c[t]
    return alpha_hat, c


def backward_scaled(obs: np.ndarray, P: np.ndarray, E: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Scaled backward pass using the forward scaling factors c -> beta_hat (T, N)."""
    obs = _check_obs(obs, E.shape[1])
    T, N = len(obs), P.shape[0]
    beta_hat = np.empty((T, N), dtype=np.float64)
    beta_hat[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta_hat[t] = P @ (E[:, obs[t + 1]] * beta_hat[t + 1]) / c[t + 1]
    return beta_hat


def compute_gamma_xi(
    obs: np.ndarray,
    P: np.ndarray,
    E: np.ndarray,
    alpha_hat: np.ndarray,
    beta_hat: np.ndarray,
    c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Posteriors gamma (T, N) and xi (T-1, N, N)."""
    obs = np.asarray(obs, dtype=np.int64)
    gamma = alpha_hat * beta_hat
    # Guard against round-off; each row is mathematically exactly 1.
    gamma /= gamma.sum(axis=1, keepdims=True)

    # b[t, j] = E_j(o_{t+1}) * beta_hat_{t+1}(j) / c_{t+1}   for t = 0..T-2
    b = E[:, obs[1:]].T * beta_hat[1:] / c[1:, None]
    xi = alpha_hat[:-1, :, None] * P[None, :, :] * b[:, None, :]
    return gamma, xi


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------
def sequence_log_likelihood(obs: np.ndarray, P: np.ndarray, E: np.ndarray, pi: np.ndarray) -> float:
    """log P(O | lambda) via the scaled forward algorithm."""
    _, c = forward_scaled(obs, P, E, pi)
    return float(np.sum(np.log(c)))


def total_log_likelihood(sequences: list[np.ndarray], P: np.ndarray, E: np.ndarray, pi: np.ndarray) -> float:
    """Sum of log-likelihoods of independent sequences."""
    return float(sum(sequence_log_likelihood(o, P, E, pi) for o in sequences))


# ---------------------------------------------------------------------------
# Baum-Welch
# ---------------------------------------------------------------------------
def _safe_normalize(num: np.ndarray, den: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Row-wise num / den; rows with den == 0 are copied from fallback."""
    out = np.array(fallback, dtype=np.float64, copy=True)
    ok = den > 0.0
    out[ok] = num[ok] / den[ok, None]
    return out


def baum_welch_step(
    sequences: list[np.ndarray], P: np.ndarray, E: np.ndarray, pi: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """One EM iteration over all sequences -> (P_new, E_new, pi_new, log L of the input params)."""
    N, M = E.shape
    pi_num = np.zeros(N)
    trans_num = np.zeros((N, N))
    trans_den = np.zeros(N)
    emit_num = np.zeros((N, M))
    emit_den = np.zeros(N)
    loglik = 0.0

    for obs in sequences:
        obs = _check_obs(obs, M)
        alpha_hat, c = forward_scaled(obs, P, E, pi)
        beta_hat = backward_scaled(obs, P, E, c)
        gamma, xi = compute_gamma_xi(obs, P, E, alpha_hat, beta_hat, c)
        loglik += float(np.sum(np.log(c)))

        # E-step: accumulate expected counts
        pi_num += gamma[0]
        trans_num += xi.sum(axis=0)
        trans_den += gamma[:-1].sum(axis=0)
        np.add.at(emit_num.T, obs, gamma)  # emit_num[:, o_t] += gamma_t
        emit_den += gamma.sum(axis=0)

    # M-step: normalise expected counts. A state with no expected visits (zero
    # denominator) keeps its previous row instead of producing NaN.
    new_pi = pi_num / len(sequences)
    new_P = _safe_normalize(trans_num, trans_den, P)
    new_E = _safe_normalize(emit_num, emit_den, E)

    # Remove floating round-off so rows are stochastic to machine precision
    new_pi /= new_pi.sum()
    new_P /= new_P.sum(axis=1, keepdims=True)
    new_E /= new_E.sum(axis=1, keepdims=True)
    return new_P, new_E, new_pi, loglik


@dataclass
class BaumWelchResult:
    P: np.ndarray
    E: np.ndarray
    pi: np.ndarray
    log_likelihoods: list[float] = field(default_factory=list)  # log L(lambda_k), k = 0..n_iter
    n_iter: int = 0
    converged: bool = False
    stopping_rule: str = ""

    @property
    def final_log_likelihood(self) -> float:
        return self.log_likelihoods[-1]


def baum_welch(
    sequences: list[np.ndarray],
    P0: np.ndarray,
    E0: np.ndarray,
    pi0: np.ndarray,
    tol: float = DEFAULT_TOL,
    max_iter: int = DEFAULT_MAX_ITER,
    verbose: bool = False,
) -> BaumWelchResult:
    """Iterate EM until log L(k) - log L(k-1) < tol or max_iter updates.

    log_likelihoods[k] is the training log-likelihood after k updates (index 0 = initialization).
    """
    validate_hmm_params(P0, E0, pi0, n_states=P0.shape[0], m_symbols=E0.shape[1])
    P, E, pi = (np.array(x, dtype=np.float64, copy=True) for x in (P0, E0, pi0))
    history: list[float] = []
    converged = False

    for it in range(1, max_iter + 1):
        new_P, new_E, new_pi, ll_current = baum_welch_step(sequences, P, E, pi)
        history.append(ll_current)  # log L of the parameters *before* this update
        if len(history) >= 2:
            delta = history[-1] - history[-2]
            if delta < -1e-8 * max(1.0, abs(history[-2])):
                raise RuntimeError(f"Log-likelihood decreased at iteration {it - 1}: delta={delta:.3e}")
            if verbose:
                print(f"  iter {it - 1:4d}  logL = {history[-1]:.6f}  delta = {delta:.3e}")
            if delta < tol:
                converged = True  # keep current params; the update just computed is not needed
                break
        P, E, pi = new_P, new_E, new_pi
    else:
        # Exhausted max_iter: record log L of the final parameters and apply the
        # same stopping test, so a run that converges exactly at max_iter is flagged.
        history.append(total_log_likelihood(sequences, P, E, pi))
        if len(history) >= 2:
            delta = history[-1] - history[-2]
            if delta < -1e-8 * max(1.0, abs(history[-2])):
                raise RuntimeError(f"Log-likelihood decreased at iteration {max_iter}: delta={delta:.3e}")
            converged = delta < tol

    validate_hmm_params(P, E, pi, n_states=P.shape[0], m_symbols=E.shape[1])
    return BaumWelchResult(
        P=P,
        E=E,
        pi=pi,
        log_likelihoods=history,
        n_iter=len(history) - 1,
        converged=converged,
        stopping_rule=f"stop when log L(k) - log L(k-1) < {tol:g} or k = {max_iter}",
    )


# ---------------------------------------------------------------------------
# Output helpers (handoff for R5 / R6 / R7 / R8)
# ---------------------------------------------------------------------------
def save_result(name: str, result: BaumWelchResult, out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "initialization": name,
        "n_states": int(result.P.shape[0]),
        "n_symbols": int(result.E.shape[1]),
        "state_names_from_R2_init_order": STATE_NAMES,
        "symbol_codes": SYMBOL_CODES,
        "converged": result.converged,
        "n_iter": result.n_iter,
        "stopping_rule": result.stopping_rule,
        "final_log_likelihood": result.final_log_likelihood,
        "P": result.P.tolist(),
        "E": result.E.tolist(),
        "pi": result.pi.tolist(),
    }
    with (out_dir / f"r4_params_{name}.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    with (out_dir / f"r4_loglik_history_{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["iteration", "log_likelihood"])
        for k, ll in enumerate(result.log_likelihoods):
            w.writerow([k, f"{ll:.10f}"])


def load_result(name: str, out_dir: Path = OUT_DIR) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load learned (P, E, pi) saved by save_result()."""
    with (out_dir / f"r4_params_{name}.json").open("r", encoding="utf-8") as f:
        d = json.load(f)
    return np.array(d["P"]), np.array(d["E"]), np.array(d["pi"])


def _fmt(matrix: np.ndarray, rows: list[str], cols: list[str]) -> str:
    lines = [" " * 24 + "".join(f"{c:>9}" for c in cols)]
    for r, row in zip(rows, np.atleast_2d(matrix)):
        lines.append(f"{r:<24}" + "".join(f"{v:9.4f}" for v in row))
    return "\n".join(lines)


def main() -> None:
    train = load_sequences(TRAIN_CSV)
    test = load_sequences(TEST_CSV)
    print(f"Loaded {len(train)} training sequences ({sum(map(len, train))} windows), "
          f"{len(test)} test sequences ({sum(map(len, test))} windows).")

    states = [f"S{i}" for i in range(N_STATES)]
    summary_rows = []
    for name, (P0, E0, pi0) in get_initializations().items():
        res = baum_welch(train, P0, E0, pi0)
        save_result(name, res)
        test_ll = total_log_likelihood(test, res.P, res.E, res.pi)
        summary_rows.append([name, res.n_iter, res.converged, res.log_likelihoods[0],
                             res.final_log_likelihood, test_ll])

        print("=" * 78)
        print(f"Initialization: {name}")
        print(f"  {res.stopping_rule}")
        print(f"  converged={res.converged} after {res.n_iter} iterations")
        print(f"  train logL: initial = {res.log_likelihoods[0]:.4f} -> final = {res.final_log_likelihood:.4f}")
        print(f"  test  logL (held-out, 9 subjects) = {test_ll:.4f}")
        print("\n  pi:", np.array2string(res.pi, precision=4, suppress_small=True))
        print("\n  P (4 x 4):\n" + _fmt(res.P, states, states))
        print("\n  E (4 x 6):\n" + _fmt(res.E, states, SYMBOL_CODES))

    with (OUT_DIR / "r4_summary.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["initialization", "n_iter", "converged", "initial_train_loglik",
                    "final_train_loglik", "test_loglik"])
        for row in summary_rows:
            w.writerow([row[0], row[1], row[2], f"{row[3]:.6f}", f"{row[4]:.6f}", f"{row[5]:.6f}"])
    print("=" * 78)
    print(f"Saved learned parameters and log-likelihood histories to {OUT_DIR.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
