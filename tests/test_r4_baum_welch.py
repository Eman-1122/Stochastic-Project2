"""Verification tests for R4 (Baum-Welch).

Run:  python tests/test_r4_baum_welch.py      (plain asserts, no pytest needed)
  or  python -m pytest tests/ -q

Checks
------
1. Scaled forward likelihood == brute-force sum over all hidden paths (short sequences).
2. Scaled forward likelihood == independent log-space (logsumexp) forward on a real 347-step sequence.
3. gamma rows sum to 1, xi sums to 1 per t, and sum_j xi_t(i, j) == gamma_t(i).
4. gamma / xi == brute-force posteriors computed by path enumeration.
5. One EM step == a naive textbook (unscaled) Baum-Welch step over several short sequences.
6. Log-likelihood is non-decreasing on the real training data for every R3 initialization.
7. Learned parameters are valid stochastic matrices.
8. (optional) Agreement with hmmlearn.CategoricalHMM used ONLY as a reference, as R4 allows.
9. A state with zero expected visits keeps its previous P/E rows (no NaN).
10. A run that converges exactly at max_iter is flagged as converged.
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.r3_initialization import get_initializations, validate_hmm_params  # noqa: E402
from src.r4_baum_welch import (  # noqa: E402
    backward_scaled,
    baum_welch,
    baum_welch_step,
    compute_gamma_xi,
    forward_scaled,
    load_sequences,
    sequence_log_likelihood,
)

RNG = np.random.default_rng(2026)


def _random_model(n=3, m=4, rng=RNG):
    return rng.dirichlet(np.ones(n), size=n), rng.dirichlet(np.ones(m), size=n), rng.dirichlet(np.ones(n))


def _brute_force(obs, P, E, pi):
    """Joint P(O, path) for every path -> likelihood, gamma, xi by enumeration."""
    T, N = len(obs), len(pi)
    like = 0.0
    gamma = np.zeros((T, N))
    xi = np.zeros((T - 1, N, N))
    for path in itertools.product(range(N), repeat=T):
        p = pi[path[0]] * E[path[0], obs[0]]
        for t in range(1, T):
            p *= P[path[t - 1], path[t]] * E[path[t], obs[t]]
        like += p
        for t in range(T):
            gamma[t, path[t]] += p
        for t in range(T - 1):
            xi[t, path[t], path[t + 1]] += p
    return like, gamma / like, xi / like


def _logsumexp(x, axis=None):
    mx = np.max(x, axis=axis, keepdims=True)
    out = mx + np.log(np.sum(np.exp(x - mx), axis=axis, keepdims=True))
    return np.squeeze(out, axis=axis) if axis is not None else out.item()


def _log_forward(obs, P, E, pi):
    with np.errstate(divide="ignore"):
        lP, lE, lpi = np.log(P), np.log(E), np.log(pi)
    la = lpi + lE[:, obs[0]]
    for o in obs[1:]:
        la = _logsumexp(la[:, None] + lP, axis=0) + lE[:, o]
    return _logsumexp(la)


def _naive_step(seqs, P, E, pi):
    """Textbook unscaled Baum-Welch step (only safe for short sequences)."""
    N, M = E.shape
    A_num, A_den = np.zeros((N, N)), np.zeros(N)
    B_num, B_den = np.zeros((N, M)), np.zeros(N)
    pi_acc = np.zeros(N)
    for o in seqs:
        T = len(o)
        a = np.zeros((T, N))
        b = np.zeros((T, N))
        a[0] = pi * E[:, o[0]]
        for t in range(1, T):
            for j in range(N):
                a[t, j] = sum(a[t - 1, i] * P[i, j] for i in range(N)) * E[j, o[t]]
        b[T - 1] = 1.0
        for t in range(T - 2, -1, -1):
            for i in range(N):
                b[t, i] = sum(P[i, j] * E[j, o[t + 1]] * b[t + 1, j] for j in range(N))
        like = a[T - 1].sum()
        g = a * b / like
        for t in range(T - 1):
            for i in range(N):
                for j in range(N):
                    A_num[i, j] += a[t, i] * P[i, j] * E[j, o[t + 1]] * b[t + 1, j] / like
        A_den += g[:-1].sum(0)
        for t in range(T):
            B_num[:, o[t]] += g[t]
        B_den += g.sum(0)
        pi_acc += g[0]
    return A_num / A_den[:, None], B_num / B_den[:, None], pi_acc / len(seqs)


# ---------------------------------------------------------------------------
def test_forward_matches_brute_force():
    for _ in range(20):
        P, E, pi = _random_model()
        obs = RNG.integers(0, 4, size=RNG.integers(1, 7))
        like, _, _ = _brute_force(obs, P, E, pi)
        assert np.isclose(sequence_log_likelihood(obs, P, E, pi), np.log(like), rtol=0, atol=1e-10)


def test_forward_matches_log_space_on_real_data():
    seq = load_sequences()[0]  # subject 1, 347 steps
    for name, (P, E, pi) in get_initializations().items():
        ll_scaled = sequence_log_likelihood(seq, P, E, pi)
        ll_log = _log_forward(seq, P, E, pi)
        assert np.isfinite(ll_scaled), name
        assert np.isclose(ll_scaled, ll_log, rtol=1e-12, atol=1e-8), (name, ll_scaled, ll_log)


def test_posteriors_consistent_and_match_brute_force():
    for _ in range(10):
        P, E, pi = _random_model()
        obs = RNG.integers(0, 4, size=6)
        a, c = forward_scaled(obs, P, E, pi)
        b = backward_scaled(obs, P, E, c)
        g, x = compute_gamma_xi(obs, P, E, a, b, c)
        assert np.allclose(g.sum(1), 1.0, atol=1e-12)
        assert np.allclose(x.sum((1, 2)), 1.0, atol=1e-12)
        assert np.allclose(x.sum(2), g[:-1], atol=1e-12)
        assert np.allclose(x.sum(1), g[1:], atol=1e-12)
        _, g_bf, x_bf = _brute_force(obs, P, E, pi)
        assert np.allclose(g, g_bf, atol=1e-12)
        assert np.allclose(x, x_bf, atol=1e-12)


def test_em_step_matches_naive_textbook():
    for _ in range(5):
        P, E, pi = _random_model(n=4, m=6)
        seqs = [RNG.integers(0, 6, size=RNG.integers(2, 12)) for _ in range(4)]
        P1, E1, pi1, _ = baum_welch_step(seqs, P, E, pi)
        P2, E2, pi2 = _naive_step(seqs, P, E, pi)
        assert np.allclose(P1, P2, atol=1e-12)
        assert np.allclose(E1, E2, atol=1e-12)
        assert np.allclose(pi1, pi2, atol=1e-12)


def test_monotone_and_valid_on_real_data():
    train = load_sequences()
    for name, (P0, E0, pi0) in get_initializations().items():
        res = baum_welch(train, P0, E0, pi0, max_iter=60)
        h = np.array(res.log_likelihoods)
        assert np.all(np.diff(h) >= -1e-8), f"{name}: log-likelihood decreased"
        assert h[-1] > h[0], name
        validate_hmm_params(res.P, res.E, res.pi)


def test_against_hmmlearn_reference():
    try:
        from hmmlearn.hmm import CategoricalHMM
    except ImportError:
        print("  (hmmlearn not installed - reference comparison skipped)")
        return
    train = load_sequences()
    P0, E0, pi0 = get_initializations()["informed_asymmetric"]
    n_iter = 25
    ours = baum_welch(train, P0, E0, pi0, tol=-np.inf, max_iter=n_iter)  # force exactly n_iter updates

    X = np.concatenate(train).reshape(-1, 1)
    lengths = [len(s) for s in train]
    ref = CategoricalHMM(n_components=4, n_features=6, n_iter=n_iter, tol=-np.inf, init_params="", params="ste",
                         implementation="scaling")
    ref.startprob_, ref.transmat_, ref.emissionprob_ = pi0.copy(), P0.copy(), E0.copy()
    ref.fit(X, lengths)

    assert np.allclose(ours.P, ref.transmat_, atol=1e-8)
    assert np.allclose(ours.E, ref.emissionprob_, atol=1e-8)
    assert np.allclose(ours.pi, ref.startprob_, atol=1e-8)
    assert np.isclose(ours.final_log_likelihood, ref.score(X, lengths), atol=1e-6)


def test_zero_denominator_guard():
    # State 3 is unreachable (pi_3 = 0 and no transitions into it): its expected counts are 0.
    P = np.array([[0.6, 0.2, 0.2, 0.0], [0.3, 0.5, 0.2, 0.0], [0.1, 0.4, 0.5, 0.0], [0.25, 0.25, 0.25, 0.25]])
    E = RNG.dirichlet(np.ones(6), size=4)
    pi = np.array([0.5, 0.3, 0.2, 0.0])
    seqs = [RNG.integers(0, 6, size=30) for _ in range(3)]
    P1, E1, pi1, _ = baum_welch_step(seqs, P, E, pi)
    for arr in (P1, E1, pi1):
        assert np.all(np.isfinite(arr))
    assert np.allclose(P1[3], P[3]) and np.allclose(E1[3], E[3])
    validate_hmm_params(P1, E1, pi1)


def test_converged_flag_at_max_iter():
    train = load_sequences()
    P0, E0, pi0 = get_initializations()["informed_asymmetric"]
    full = baum_welch(train, P0, E0, pi0)
    assert full.converged
    capped = baum_welch(train, P0, E0, pi0, max_iter=full.n_iter)  # stop exactly where it converges
    assert capped.converged and capped.n_iter == full.n_iter
    assert np.allclose(capped.P, full.P) and np.allclose(capped.E, full.E) and np.allclose(capped.pi, full.pi)
    short = baum_welch(train, P0, E0, pi0, max_iter=3)
    assert not short.converged and short.n_iter == 3


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"All {len(tests)} R4 tests passed.")
