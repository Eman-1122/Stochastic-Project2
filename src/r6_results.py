from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.r3_initialization import STATE_NAMES, SYMBOL_CODES  # noqa: E402
from src.r4_baum_welch import (  # noqa: E402
    TEST_CSV,
    TRAIN_CSV,
    backward_scaled,
    compute_gamma_xi,
    forward_scaled,
    load_result,
)

TRAIN_GT_CSV = ROOT / "data" / "processed" / "eval_only" / "train_ground_truth.csv"
TEST_GT_CSV = ROOT / "data" / "processed" / "eval_only" / "test_ground_truth.csv"
OUT_DIR = ROOT / "outputs" / "r6"

BEST_INIT = "informed_asymmetric"
WINDOW_STEP_SEC = 1.28
ACTIVITIES = [
    "STANDING",
    "SITTING",
    "LAYING",
    "WALKING",
    "WALKING_UPSTAIRS",
    "WALKING_DOWNSTAIRS",
]


def stationary_distribution(P: np.ndarray, tol: float = 1e-12, max_iter: int = 10000) -> np.ndarray:
    n = P.shape[0]
    dist = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        nxt = dist @ P
        if np.max(np.abs(nxt - dist)) < tol:
            return nxt / nxt.sum()
        dist = nxt
    return dist / dist.sum()


def expected_dwell_times(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    stay = np.diag(P)
    windows = 1.0 / np.maximum(1.0 - stay, 1e-15)
    seconds = windows * WINDOW_STEP_SEC
    return windows, seconds


def emission_entropy(E: np.ndarray) -> np.ndarray:
    ent = np.zeros(E.shape[0], dtype=np.float64)
    for i in range(E.shape[0]):
        pos = E[i] > 0.0
        ent[i] = -np.sum(E[i, pos] * np.log2(E[i, pos]))
    return ent


def load_sequences_by_subject(path: Path) -> dict[str, np.ndarray]:
    by_subject: dict[str, np.ndarray] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            seq = np.array([int(x) for x in row["symbol_ids"].split()], dtype=np.int64)
            by_subject[row["subject_id"]] = seq
    return by_subject


def load_ground_truth(path: Path) -> dict[str, list[str]]:
    by_subject: dict[str, list[str]] = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sid = row["subject_id"]
            if sid not in by_subject:
                by_subject[sid] = []
            by_subject[sid].append(row["true_activity_name"].strip())
    return by_subject


def decode_map_states(
    sequences_by_subject: dict[str, np.ndarray],
    P: np.ndarray,
    E: np.ndarray,
    pi: np.ndarray,
) -> dict[str, np.ndarray]:
    decoded: dict[str, np.ndarray] = {}
    for sid, obs in sequences_by_subject.items():
        alpha_hat, c = forward_scaled(obs, P, E, pi)
        beta_hat = backward_scaled(obs, P, E, c)
        gamma, _ = compute_gamma_xi(obs, P, E, alpha_hat, beta_hat, c)
        decoded[sid] = np.argmax(gamma, axis=1)
    return decoded


def build_confusion_matrix(
    gt_by_subject: dict[str, list[str]],
    decoded_by_subject: dict[str, np.ndarray],
    activities: list[str],
    n_states: int,
) -> np.ndarray:
    act_to_idx = {name: idx for idx, name in enumerate(activities)}
    conf = np.zeros((len(activities), n_states), dtype=np.int64)
    for sid, labels in gt_by_subject.items():
        states = decoded_by_subject[sid]
        if len(labels) != len(states):
            raise ValueError(f"Length mismatch for subject {sid}: {len(labels)} vs {len(states)}")
        for act, state in zip(labels, states):
            conf[act_to_idx[act], int(state)] += 1
    return conf


def build_state_summary(
    P: np.ndarray,
    E: np.ndarray,
    train_conf: np.ndarray,
    activities: list[str],
) -> list[dict[str, str]]:
    stat = stationary_distribution(P)
    dwell_win, dwell_sec = expected_dwell_times(P)
    ent = emission_entropy(E)
    state_totals = train_conf.sum(axis=0)

    rows: list[dict[str, str]] = []
    for s in range(P.shape[0]):
        dom_sym_idx = int(np.argmax(E[s]))
        dom_act_idx = int(np.argmax(train_conf[:, s]))
        total_s = int(state_totals[s])
        purity = (train_conf[dom_act_idx, s] / total_s) if total_s > 0 else 0.0
        rows.append(
            {
                "state_id": str(s),
                "state_name": STATE_NAMES[s],
                "dominant_symbol": SYMBOL_CODES[dom_sym_idx],
                "dominant_emission_prob": f"{E[s, dom_sym_idx]:.4f}",
                "emission_entropy_bits": f"{ent[s]:.4f}",
                "self_transition_prob": f"{P[s, s]:.4f}",
                "expected_dwell_windows": f"{dwell_win[s]:.2f}",
                "expected_dwell_sec": f"{dwell_sec[s]:.1f}",
                "stationary_prob": f"{stat[s]:.4f}",
                "train_windows": str(total_s),
                "top_activity": activities[dom_act_idx],
                "top_activity_purity": f"{purity:.4f}",
            }
        )
    return rows


def _write_confusion_csv(path: Path, conf: np.ndarray, activities: list[str]) -> None:
    n_states = conf.shape[1]
    headers = ["activity"] + [f"S{i}" for i in range(n_states)] + ["total"]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for idx, act in enumerate(activities):
            counts = [int(v) for v in conf[idx]]
            writer.writerow([act] + counts + [sum(counts)])
        col_totals = [int(v) for v in conf.sum(axis=0)]
        writer.writerow(["total"] + col_totals + [sum(col_totals)])


def save_csv_outputs(
    summary_rows: list[dict[str, str]],
    train_conf: np.ndarray,
    test_conf: np.ndarray,
) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUT_DIR / "r6_state_summary.csv"
    fields = list(summary_rows[0].keys())
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    _write_confusion_csv(OUT_DIR / "r6_train_confusion.csv", train_conf, ACTIVITIES)
    _write_confusion_csv(OUT_DIR / "r6_test_confusion.csv", test_conf, ACTIVITIES)


def _plot_annotated_matrix(
    ax: plt.Axes,
    mat: np.ndarray,
    row_labels: list[str],
    col_labels: list[str],
    title: str,
    fmt: str,
    cmap: str = "Blues",
) -> None:
    im = ax.imshow(mat, cmap=cmap, aspect="auto")
    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, fontsize=9)
    ax.set_yticklabels(row_labels, fontsize=9)
    ax.set_title(title, fontsize=10.5)
    thresh = 0.5 * (float(np.max(mat)) + float(np.min(mat)))
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            color = "white" if val > thresh else "black"
            ax.text(j, i, format(val, fmt), ha="center", va="center", color=color, fontsize=8.5)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def make_plots(P: np.ndarray, E: np.ndarray, train_conf: np.ndarray, test_conf: np.ndarray) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state_short = [f"S{i}" for i in range(P.shape[0])]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.5))
    _plot_annotated_matrix(
        ax1, P, state_short, state_short, "Learned Transition Matrix P", ".3f", cmap="Blues"
    )
    ax1.set_xlabel("Next state")
    ax1.set_ylabel("Current state")

    _plot_annotated_matrix(
        ax2, E, state_short, SYMBOL_CODES, "Learned Emission Matrix E", ".3f", cmap="Greens"
    )
    ax2.set_xlabel("Observation symbol")
    ax2.set_ylabel("Hidden state")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "r6_transition_emission_heatmaps.png", dpi=150)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    _plot_annotated_matrix(
        ax1, train_conf, ACTIVITIES, state_short, "Train: Activity vs Decoded State", "d", cmap="YlGnBu"
    )
    ax1.set_xlabel("Decoded state")

    _plot_annotated_matrix(
        ax2, test_conf, ACTIVITIES, state_short, "Test: Activity vs Decoded State", "d", cmap="YlGnBu"
    )
    ax2.set_xlabel("Decoded state")

    fig.tight_layout()
    fig.savefig(OUT_DIR / "r6_state_activity_alignment.png", dpi=150)
    plt.close(fig)


def main() -> None:
    P, E, pi = load_result(BEST_INIT)
    train_seq = load_sequences_by_subject(TRAIN_CSV)
    test_seq = load_sequences_by_subject(TEST_CSV)
    train_gt = load_ground_truth(TRAIN_GT_CSV)
    test_gt = load_ground_truth(TEST_GT_CSV)

    train_decoded = decode_map_states(train_seq, P, E, pi)
    test_decoded = decode_map_states(test_seq, P, E, pi)

    train_conf = build_confusion_matrix(train_gt, train_decoded, ACTIVITIES, P.shape[0])
    test_conf = build_confusion_matrix(test_gt, test_decoded, ACTIVITIES, P.shape[0])

    summary_rows = build_state_summary(P, E, train_conf, ACTIVITIES)
    save_csv_outputs(summary_rows, train_conf, test_conf)
    make_plots(P, E, train_conf, test_conf)

    print(f"State interpretation summary ({BEST_INIT}):")
    for row in summary_rows:
        print(
            f"  S{row['state_id']} ({row['state_name']}): "
            f"dom={row['dominant_symbol']} ({row['dominant_emission_prob']}), "
            f"P_ii={row['self_transition_prob']}, dwell={row['expected_dwell_windows']}w "
            f"({row['expected_dwell_sec']}s), pi_inf={row['stationary_prob']}, "
            f"top={row['top_activity']} ({row['top_activity_purity']})"
        )


if __name__ == "__main__":
    main()
