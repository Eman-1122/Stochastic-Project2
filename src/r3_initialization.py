"""R3: Asymmetric HMM parameter initializations (P, E, pi) and validation."""

import numpy as np

N_STATES = 4
M_SYMBOLS = 6

STATE_NAMES = [
    "S0_Upright_Stillness",
    "S1_Horizontal_Rest",
    "S2_Moderate_Upright",
    "S3_Vigorous_Upright",
]

SYMBOL_CODES = ["O0", "O1", "O2", "O3", "O4", "O5"]


def validate_hmm_params(
    P: np.ndarray,
    E: np.ndarray,
    pi: np.ndarray,
    n_states: int = N_STATES,
    m_symbols: int = M_SYMBOLS,
    tol: float = 1e-9,
) -> None:
    """Validate shapes, non-negativity, finiteness, and stochasticity of (P, E, pi)."""
    P = np.asarray(P, dtype=np.float64)
    E = np.asarray(E, dtype=np.float64)
    pi = np.asarray(pi, dtype=np.float64)

    assert P.shape == (n_states, n_states), f"Expected P shape {(n_states, n_states)}, got {P.shape}"
    assert E.shape == (n_states, m_symbols), f"Expected E shape {(n_states, m_symbols)}, got {E.shape}"
    assert pi.shape == (n_states,), f"Expected pi shape {(n_states,)}, got {pi.shape}"

    for name, arr in (("P", P), ("E", E), ("pi", pi)):
        assert np.all(np.isfinite(arr)), f"{name} contains non-finite values"
        assert np.all(arr >= 0.0), f"{name} contains negative entries (min={arr.min()})"

    p_row_sums = P.sum(axis=1)
    assert np.allclose(p_row_sums, 1.0, atol=tol), f"P rows must sum to 1.0, got {p_row_sums}"

    e_row_sums = E.sum(axis=1)
    assert np.allclose(e_row_sums, 1.0, atol=tol), f"E rows must sum to 1.0, got {e_row_sums}"

    pi_sum = pi.sum()
    assert np.isclose(pi_sum, 1.0, atol=tol), f"pi must sum to 1.0, got {pi_sum}"


def _has_distinct_rows(matrix: np.ndarray, tol: float = 1e-6) -> bool:
    """Return True if no two rows of matrix are identical within tol."""
    for i in range(matrix.shape[0]):
        for j in range(i + 1, matrix.shape[0]):
            if np.allclose(matrix[i], matrix[j], atol=tol):
                return False
    return True


def init_informed_asymmetric() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Domain-informed sticky-state asymmetric initialization (strictly positive).

    State order matches R2:
      0: Upright stillness (mostly O0)
      1: Horizontal rest (mostly O3, occasional O4/O5)
      2: Moderate upright movement (mostly O1, some O2)
      3: Vigorous upright movement (mostly O2, some O1)
    """
    P = np.array(
        [
            [0.78, 0.08, 0.10, 0.04],
            [0.10, 0.82, 0.05, 0.03],
            [0.12, 0.03, 0.72, 0.13],
            [0.05, 0.02, 0.18, 0.75],
        ],
        dtype=np.float64,
    )

    E = np.array(
        [
            [0.74, 0.12, 0.04, 0.07, 0.02, 0.01],
            [0.08, 0.03, 0.02, 0.77, 0.06, 0.04],
            [0.10, 0.66, 0.17, 0.03, 0.03, 0.01],
            [0.04, 0.22, 0.68, 0.02, 0.02, 0.02],
        ],
        dtype=np.float64,
    )

    pi = np.array([0.40, 0.25, 0.20, 0.15], dtype=np.float64)

    validate_hmm_params(P, E, pi)
    return P, E, pi


def init_dirichlet_random(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Uninformed random Dirichlet asymmetric initialization for symmetry breaking."""
    rng = np.random.default_rng(seed)

    # Sample each row independently from Dirichlet(1) so all rows are asymmetric
    P = rng.dirichlet(np.ones(N_STATES), size=N_STATES)
    E = rng.dirichlet(np.ones(M_SYMBOLS), size=N_STATES)
    pi = rng.dirichlet(np.ones(N_STATES))

    validate_hmm_params(P, E, pi)
    return P, E, pi


def init_weak_sticky_random(seed: int = 123) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weakly diagonal-biased random Dirichlet initialization (for R7 comparison)."""
    rng = np.random.default_rng(seed)

    P = np.zeros((N_STATES, N_STATES), dtype=np.float64)
    for i in range(N_STATES):
        alpha = np.ones(N_STATES, dtype=np.float64)
        alpha[i] = 3.0 + 0.4 * i  # slight per-state asymmetry on diagonal
        P[i] = rng.dirichlet(alpha)

    E = rng.dirichlet(np.full(M_SYMBOLS, 1.5), size=N_STATES)
    pi = rng.dirichlet(np.array([2.0, 1.5, 1.2, 1.0]))

    validate_hmm_params(P, E, pi)
    return P, E, pi


def get_initializations() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return all named initializations for downstream R4/R7 experiments."""
    return {
        "informed_asymmetric": init_informed_asymmetric(),
        "dirichlet_random_seed42": init_dirichlet_random(seed=42),
        "weak_sticky_random_seed123": init_weak_sticky_random(seed=123),
    }


def _format_matrix(matrix: np.ndarray, row_labels: list[str], col_labels: list[str]) -> str:
    col_w = max(8, max(len(c) for c in col_labels) + 2)
    row_w = max(len(r) for r in row_labels) + 2
    header = " " * row_w + "".join(f"{c:>{col_w}}" for c in col_labels) + f"{'row_sum':>{col_w + 2}}"
    lines = [header]
    for r_label, row in zip(row_labels, matrix):
        vals = "".join(f"{v:>{col_w}.4f}" for v in row)
        lines.append(f"{r_label:<{row_w}}{vals}{row.sum():>{col_w + 2}.4f}")
    return "\n".join(lines)


def print_initialization(name: str, P: np.ndarray, E: np.ndarray, pi: np.ndarray) -> None:
    """Pretty-print an initialization with row sums and entry bounds."""
    short_states = [f"S{i}" for i in range(N_STATES)]
    print("=" * 72)
    print(f"Initialization: {name}")
    print("=" * 72)
    print("\nInitial state distribution pi:")
    for label, val in zip(STATE_NAMES, pi):
        print(f"  {label:<24s}: {val:.6f}")
    print(f"  {'sum(pi)':<24s}: {pi.sum():.6f}")

    print("\nTransition matrix P (4 x 4):")
    print(_format_matrix(P, STATE_NAMES, short_states))

    print("\nEmission matrix E (4 x 6):")
    print(_format_matrix(E, STATE_NAMES, SYMBOL_CODES))
    print(
        f"\nChecks passed: min(P)={P.min():.6f}, min(E)={E.min():.6f}, "
        f"min(pi)={pi.min():.6f}\n"
    )


def main() -> None:
    inits = get_initializations()
    names = list(inits.keys())

    for name, (P, E, pi) in inits.items():
        validate_hmm_params(P, E, pi)
        assert _has_distinct_rows(P), f"{name}: P has identical rows"
        assert _has_distinct_rows(E), f"{name}: E has identical rows"
        print_initialization(name, P, E, pi)

    # Verify initializations are pairwise distinct
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            P1, E1, pi1 = inits[names[i]]
            P2, E2, pi2 = inits[names[j]]
            assert not (
                np.allclose(P1, P2) and np.allclose(E1, E2) and np.allclose(pi1, pi2)
            ), f"Initializations {names[i]} and {names[j]} are not distinct"

    print(f"All {len(inits)} initializations validated successfully.")


if __name__ == "__main__":
    main()
