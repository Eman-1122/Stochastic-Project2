import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "UCI HAR Dataset"
OUT_DATA = ROOT / "data" / "processed"
EVAL_DIR = OUT_DATA / "eval_only"
PLOT_DIR = ROOT / "outputs" / "r1"

UCI_LINK = "https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones"

# 6 discrete symbols: posture (0=Upright, 1=Horizontal) * 3 + motion (0=Low, 1=Medium, 2=High)
SYMBOLS = [
    (0, "O0", "Low_Upright", "Low", "Upright", "Stationary / minimal motion with vertical torso"),
    (1, "O1", "Medium_Upright", "Medium", "Upright", "Moderate steady locomotion with vertical torso"),
    (2, "O2", "High_Upright", "High", "Upright", "High-impact / vigorous locomotion with vertical torso"),
    (3, "O3", "Low_Horizontal", "Low", "Horizontal", "Stationary / resting with horizontal torso"),
    (4, "O4", "Medium_Horizontal", "Medium", "Horizontal", "Moderate posture adjustment / shifting while horizontal"),
    (5, "O5", "High_Horizontal", "High", "Horizontal", "Abrupt movement / posture transition while horizontal"),
]


def load_activity_labels():
    labels = {}
    with (RAW_DIR / "activity_labels.txt").open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                labels[int(parts[0])] = parts[1]
    return labels


def load_split(split):
    folder = RAW_DIR / split
    signals = folder / "Inertial Signals"

    bx = np.loadtxt(signals / f"body_acc_x_{split}.txt")
    by = np.loadtxt(signals / f"body_acc_y_{split}.txt")
    bz = np.loadtxt(signals / f"body_acc_z_{split}.txt")
    tx = np.loadtxt(signals / f"total_acc_x_{split}.txt")

    subjects = np.loadtxt(folder / f"subject_{split}.txt", dtype=int)
    activities = np.loadtxt(folder / f"y_{split}.txt", dtype=int)

    # RMS of 3D dynamic body acceleration and mean vertical gravity (in g)
    motion_rms = np.sqrt(np.mean(bx**2 + by**2 + bz**2, axis=1))
    gravity_x = np.mean(tx - bx, axis=1)

    return subjects, activities, motion_rms, gravity_x


def otsu_threshold(values, bins=256):
    # Find the split that maximizes between-class variance using only numpy
    counts, edges = np.histogram(values, bins=bins)
    counts = counts.astype(float)
    centers = 0.5 * (edges[:-1] + edges[1:])

    best_var = -1.0
    best_thresh = edges[1]
    total = np.sum(counts)
    total_sum = np.sum(counts * centers)

    w0 = 0.0
    sum0 = 0.0
    for i in range(bins - 1):
        w0 += counts[i]
        w1 = total - w0
        if w0 == 0 or w1 == 0:
            continue

        sum0 += counts[i] * centers[i]
        mu0 = sum0 / w0
        mu1 = (total_sum - sum0) / w1
        var = w0 * w1 * (mu0 - mu1) ** 2

        if var > best_var:
            best_var = var
            best_thresh = edges[i + 1]

    return float(best_thresh)


def discretize(motion_rms, gravity_x, tau_tilt, tau_low, tau_high):
    motion_bin = np.digitize(motion_rms, [tau_low, tau_high])
    posture_bin = (gravity_x < tau_tilt).astype(int)
    return posture_bin * 3 + motion_bin


def get_subject_order(subjects):
    order = []
    for s in subjects:
        s = int(s)
        if not order or order[-1] != s:
            order.append(s)
    assert len(order) == len(set(order)), "Subject rows are not contiguous."
    return order


def save_split_csvs(split, subjects, activities, symbols, activity_labels):
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    order = get_subject_order(subjects)
    seq_lengths = []

    # Unlabeled sequences for HMM training / testing
    seq_file = OUT_DATA / f"{split}_sequences.csv"
    with seq_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "seq_length", "symbol_ids"])
        for sid in order:
            seq = symbols[subjects == sid]
            seq_lengths.append(len(seq))
            writer.writerow([sid, len(seq), " ".join(str(int(x)) for x in seq)])

    # Ground-truth labels kept separate for post-training evaluation only
    eval_file = EVAL_DIR / f"{split}_ground_truth.csv"
    with eval_file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "step", "symbol_id", "true_activity_id", "true_activity_name"])
        for sid in order:
            mask = subjects == sid
            seq_syms = symbols[mask]
            seq_acts = activities[mask]
            for step in range(len(seq_syms)):
                act_id = int(seq_acts[step])
                writer.writerow([sid, step, int(seq_syms[step]), act_id, activity_labels[act_id]])

    return seq_lengths


def save_metadata(tau_tilt, tau_low, tau_high, train_sym, test_sym):
    tr_counts = np.bincount(train_sym, minlength=len(SYMBOLS))
    te_counts = np.bincount(test_sym, minlength=len(SYMBOLS))

    with (OUT_DATA / "symbol_codebook.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "symbol_id", "symbol_code", "symbol_name", "motion_level", "posture_level",
            "train_count", "train_pct", "test_count", "test_pct", "physical_interpretation",
        ])
        for row in SYMBOLS:
            sid, code, name, m_lvl, p_lvl, desc = row
            tr_c = int(tr_counts[sid])
            te_c = int(te_counts[sid])
            writer.writerow([
                sid, code, name, m_lvl, p_lvl,
                tr_c, f"{100 * tr_c / len(train_sym):.2f}",
                te_c, f"{100 * te_c / len(test_sym):.2f}", desc,
            ])

    with (OUT_DATA / "discretization_thresholds.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["parameter", "value_g", "method", "split_fitted_on"])
        writer.writerow(["tau_tilt_g", f"{tau_tilt:.6f}", "1D_Otsu_Between_Class_Variance", "train_unlabeled"])
        writer.writerow(["tau_motion_low_g", f"{tau_low:.6f}", "1D_Otsu_Between_Class_Variance", "train_unlabeled"])
        writer.writerow(["tau_motion_high_g", f"{tau_high:.6f}", "1D_Otsu_Between_Class_Variance", "train_unlabeled"])

    with (EVAL_DIR / "README.md").open("w", encoding="utf-8") as f:
        f.write(
            "# Evaluation-Only Ground Truth Labels\n\n"
            "Do NOT use these files during Baum-Welch training (R3-R5).\n"
            "Use `../train_sequences.csv` for training and only use these labels "
            "afterwards to evaluate the learned model (R6 / R8).\n"
        )


def make_plots(tr_subj, tr_motion, tr_grav, tr_sym, te_sym, tau_tilt, tau_low, tau_high):
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    colors = ["tab:blue", "tab:green", "tab:orange", "tab:purple", "tab:pink", "tab:brown"]

    # Plot 1: 2D feature space and motion histogram
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for sid, code, name, _, _, _ in SYMBOLS:
        mask = tr_sym == sid
        ax1.scatter(tr_motion[mask], tr_grav[mask], s=8, alpha=0.45, color=colors[sid],
                    label=f"{code}: {name} ({int(mask.sum())})")
    ax1.axvline(tau_low, color="black", linestyle="--", label=f"Low/Med = {tau_low:.3f} g")
    ax1.axvline(tau_high, color="gray", linestyle=":", label=f"Med/High = {tau_high:.3f} g")
    ax1.axhline(tau_tilt, color="red", linestyle="-.", label=f"Tilt = {tau_tilt:.3f} g")
    ax1.set_xlabel("Dynamic Body Acceleration RMS (g)")
    ax1.set_ylabel("Mean Vertical Gravity X (g)")
    ax1.set_title("2D Feature Space & Otsu Thresholds (Train)")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(alpha=0.25)

    ax2.hist(tr_motion, bins=60, color="tab:blue", alpha=0.75, edgecolor="white")
    ax2.axvline(tau_low, color="black", linestyle="--", label=f"Low/Med ({tau_low:.3f} g)")
    ax2.axvline(tau_high, color="tab:orange", linestyle=":", linewidth=1.6, label=f"Med/High ({tau_high:.3f} g)")
    ax2.set_xlabel("Dynamic Body Acceleration RMS (g)")
    ax2.set_ylabel("Number of Windows")
    ax2.set_title("Motion Intensity Distribution (Train)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "r1_feature_space_discretization.png", dpi=150)
    plt.close(fig)

    # Plot 2: Symbol distribution (train vs test)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    n_sym = len(SYMBOLS)
    x = np.arange(n_sym)
    tr_pct = 100.0 * np.bincount(tr_sym, minlength=n_sym) / len(tr_sym)
    te_pct = 100.0 * np.bincount(te_sym, minlength=n_sym) / len(te_sym)

    ax.bar(x - 0.18, tr_pct, width=0.36, label="Train (21 subjects)")
    ax.bar(x + 0.18, te_pct, width=0.36, label="Test (9 subjects)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s[1]}\n{s[2]}" for s in SYMBOLS], fontsize=8)
    ax.set_ylabel("Percentage of Windows (%)")
    ax.set_title("Observation Symbol Distribution (Train vs Test)")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "r1_symbol_distribution.png", dpi=150)
    plt.close(fig)

    # Plot 3: First training subject timeline
    first_subj = int(tr_subj[0])
    mask = tr_subj == first_subj
    seq = tr_sym[mask]
    t = np.arange(len(seq))

    fig, axes = plt.subplots(3, 1, figsize=(11, 6), sharex=True)
    axes[0].plot(t, tr_motion[mask], color="tab:green", linewidth=1)
    axes[0].axhline(tau_low, color="black", linestyle="--", linewidth=0.9)
    axes[0].axhline(tau_high, color="tab:orange", linestyle=":", linewidth=1)
    axes[0].set_ylabel("Motion RMS (g)")
    axes[0].set_title(f"Subject {first_subj} Sensor Signals and Discretized Sequence")

    axes[1].plot(t, tr_grav[mask], color="tab:blue", linewidth=1)
    axes[1].axhline(tau_tilt, color="red", linestyle="-.", linewidth=0.9)
    axes[1].set_ylabel("Gravity X (g)")

    axes[2].step(t, seq, where="mid", color="tab:purple", linewidth=1.1)
    axes[2].set_yticks(range(n_sym))
    axes[2].set_yticklabels([f"{s[1]} ({s[2]})" for s in SYMBOLS], fontsize=8)
    axes[2].set_xlabel("Time Step (2.56 s windows)")
    axes[2].set_ylabel("Symbol")

    for ax in axes:
        ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "r1_sample_subject_timeline.png", dpi=150)
    plt.close(fig)


def main():
    if not (RAW_DIR / "train" / "subject_train.txt").is_file():
        raise FileNotFoundError(
            f"UCI HAR dataset not found at {RAW_DIR}.\n"
            f"Download and extract it from {UCI_LINK} into {RAW_DIR.parent}."
        )

    activity_labels = load_activity_labels()
    tr_subj, tr_act, tr_motion, tr_grav = load_split("train")
    te_subj, te_act, te_motion, te_grav = load_split("test")

    # Fit thresholds on unlabeled training data only
    tau_tilt = otsu_threshold(tr_grav)
    tau_low = otsu_threshold(tr_motion)
    tau_high = otsu_threshold(tr_motion[tr_motion >= tau_low])

    tr_sym = discretize(tr_motion, tr_grav, tau_tilt, tau_low, tau_high)
    te_sym = discretize(te_motion, te_grav, tau_tilt, tau_low, tau_high)

    tr_lens = save_split_csvs("train", tr_subj, tr_act, tr_sym, activity_labels)
    te_lens = save_split_csvs("test", te_subj, te_act, te_sym, activity_labels)
    save_metadata(tau_tilt, tau_low, tau_high, tr_sym, te_sym)
    make_plots(tr_subj, tr_motion, tr_grav, tr_sym, te_sym, tau_tilt, tau_low, tau_high)

    print(f"Train: {len(tr_sym)} windows, {len(tr_lens)} subjects (min={min(tr_lens)}, max={max(tr_lens)})")
    print(f"Test : {len(te_sym)} windows, {len(te_lens)} subjects (min={min(te_lens)}, max={max(te_lens)})")
    print(f"Thresholds: tilt={tau_tilt:.4f}g, low/med={tau_low:.4f}g, med/high={tau_high:.4f}g")
    for sid, code, name, _, _, _ in SYMBOLS:
        print(f"  {code} {name:<18s} train={int((tr_sym == sid).sum()):4d}  test={int((te_sym == sid).sum()):4d}")


if __name__ == "__main__":
    main()
