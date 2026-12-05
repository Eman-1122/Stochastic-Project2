import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
R4_DIR = ROOT / "outputs" / "r4"
OUT_DIR = ROOT / "outputs" / "r5"

INIT_NAMES = [
    "informed_asymmetric",
    "weak_sticky_random_seed123",
    "dirichlet_random_seed42",
]

TOL = 1e-6
MAX_ITER = 500
TEST_TOLS = [1e-1, 1e-2, 1e-3, 1e-4, 1e-6]


def load_r4_run(name):
    hist_path = R4_DIR / f"r4_loglik_history_{name}.csv"
    params_path = R4_DIR / f"r4_params_{name}.json"
    if not hist_path.is_file() or not params_path.is_file():
        raise FileNotFoundError(
            f"Missing R4 outputs for '{name}' in {R4_DIR}. Run 'python src/r4_baum_welch.py' first."
        )

    iters = []
    lls = []
    with hist_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            iters.append(int(row["iteration"]))
            lls.append(float(row["log_likelihood"]))

    with params_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    return {
        "name": name,
        "iters": np.array(iters, dtype=int),
        "lls": np.array(lls, dtype=float),
        "n_iter": int(meta["n_iter"]),
        "converged": bool(meta["converged"]),
        "stopping_rule": meta["stopping_rule"],
    }


def analyze_run(run):
    lls = run["lls"]
    deltas = np.diff(lls)
    total_gain = float(lls[-1] - lls[0])

    # Verify EM monotonicity within floating-point round-off
    min_delta = float(np.min(deltas))
    monotone = bool(min_delta >= -1e-8 * max(1.0, float(np.max(np.abs(lls)))))

    # First iteration reaching 99% of the total log-likelihood gain
    gain_so_far = lls - lls[0]
    iter_99pct = int(np.argmax(gain_so_far >= 0.99 * total_gain))

    return {
        "initialization": run["name"],
        "n_iter": run["n_iter"],
        "converged": run["converged"],
        "monotone": monotone,
        "initial_loglik": float(lls[0]),
        "final_loglik": float(lls[-1]),
        "total_gain": total_gain,
        "first_step_gain": float(deltas[0]),
        "final_step_gain": float(deltas[-1]),
        "min_step_gain": min_delta,
        "iter_99pct_gain": iter_99pct,
    }


def simulate_stopping_tol(lls, tol):
    deltas = np.diff(lls)
    for k, d in enumerate(deltas, start=1):
        if d < tol:
            return k, float(lls[k]), True
    return len(deltas), float(lls[-1]), False


def save_summary_csvs(summaries, runs):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = OUT_DIR / "r5_convergence_summary.csv"
    fields = [
        "initialization", "n_iter", "converged", "monotone",
        "initial_loglik", "final_loglik", "total_gain",
        "first_step_gain", "final_step_gain", "min_step_gain", "iter_99pct_gain",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            formatted = dict(row)
            for k in ("initial_loglik", "final_loglik", "total_gain", "first_step_gain"):
                formatted[k] = f"{row[k]:.6f}"
            for k in ("final_step_gain", "min_step_gain"):
                formatted[k] = f"{row[k]:.3e}"
            writer.writerow(formatted)

    tol_path = OUT_DIR / "r5_tolerance_sensitivity.csv"
    with tol_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["initialization", "tolerance", "stop_iter", "loglik_at_stop", "converged"])
        for run in runs:
            for tol in TEST_TOLS:
                stop_k, stop_ll, conv = simulate_stopping_tol(run["lls"], tol)
                writer.writerow([run["name"], f"{tol:g}", stop_k, f"{stop_ll:.6f}", conv])


def make_plots(runs):
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    styles = {
        "informed_asymmetric": ("tab:blue", "-"),
        "weak_sticky_random_seed123": ("tab:green", "-"),
        "dirichlet_random_seed42": ("tab:orange", "--"),
    }
    best_ll = max(float(r["lls"][-1]) for r in runs)

    # Plot 1: Log-likelihood vs iteration (full trajectory + early zoom)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    for run in runs:
        color, ls = styles[run["name"]]
        suffix = f"{run['n_iter']} iters" if run["converged"] else f"{run['n_iter']} cap"
        label = f"{run['name']} ({suffix})"
        iters, lls = run["iters"], run["lls"]

        ax1.plot(iters, lls, color=color, linestyle=ls, linewidth=1.8, label=label)
        marker = "o" if run["converged"] else "x"
        ax1.scatter(iters[-1], lls[-1], color=color, marker=marker, s=45, zorder=4)

        mask = iters <= 25
        ax2.plot(iters[mask], lls[mask], color=color, linestyle=ls, linewidth=1.8, label=label)
        if iters[-1] <= 25:
            ax2.scatter(iters[-1], lls[-1], color=color, marker=marker, s=45, zorder=4)

    ax1.axhline(best_ll, color="gray", linestyle=":", linewidth=1.0, label=f"Best log L ({best_ll:,.2f})")
    ax1.set_xlabel("Iteration k")
    ax1.set_ylabel(r"Training Log-Likelihood  $\log L(\lambda_k)$")
    ax1.set_title("Baum-Welch Convergence Across All Iterations (0-500)")
    ax1.legend(fontsize=8, loc="lower right")
    ax1.grid(alpha=0.25)

    ax2.axhline(best_ll, color="gray", linestyle=":", linewidth=1.0)
    ax2.set_xlabel("Iteration k")
    ax2.set_ylabel(r"Training Log-Likelihood  $\log L(\lambda_k)$")
    ax2.set_title("Early Iterations Zoom (k = 0-25)")
    ax2.set_xlim(0, 25)
    ax2.legend(fontsize=8, loc="lower right")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "r5_loglik_convergence.png", dpi=150)
    plt.close(fig)

    # Plot 2: Per-iteration gain delta_k on log scale vs stopping threshold
    fig, ax = plt.subplots(figsize=(10, 4.8))

    for run in runs:
        color, ls = styles[run["name"]]
        suffix = f"{run['n_iter']} iters" if run["converged"] else f"{run['n_iter']} cap"
        label = f"{run['name']} ({suffix})"
        deltas = np.diff(run["lls"])
        k_steps = run["iters"][1:]
        # Floor tiny non-positive round-off strictly for log-axis display
        safe_deltas = np.maximum(deltas, 1e-12)
        ax.semilogy(k_steps, safe_deltas, color=color, linestyle=ls, linewidth=1.5, label=label)

    ax.axhline(TOL, color="red", linestyle="--", linewidth=1.3, label=f"Stopping threshold (tol = {TOL:g})")
    ax.set_xlabel("Iteration k")
    ax.set_ylabel(r"Log-Likelihood Gain  $\Delta L_k = \log L(\lambda_k) - \log L(\lambda_{k-1})$")
    ax.set_title("Per-Iteration Log-Likelihood Gain (Log Scale)")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(True, which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "r5_step_gain_convergence.png", dpi=150)
    plt.close(fig)


def main():
    runs = [load_r4_run(name) for name in INIT_NAMES]
    summaries = [analyze_run(run) for run in runs]
    save_summary_csvs(summaries, runs)
    make_plots(runs)

    print(f"Stopping criterion: log L(k) - log L(k-1) < {TOL:g} or k = {MAX_ITER}")
    print("-" * 78)
    for row in summaries:
        status = "converged" if row["converged"] else "hit max_iter"
        print(
            f"{row['initialization']:<28s}  iters={row['n_iter']:3d} ({status:<12s})  "
            f"logL: {row['initial_loglik']:9.2f} -> {row['final_loglik']:8.2f}  "
            f"final_delta={row['final_step_gain']:.2e}  monotone={row['monotone']}"
        )

    print("\nTolerance sensitivity on weak_sticky_random_seed123:")
    ws = next(r for r in runs if r["name"] == "weak_sticky_random_seed123")
    for tol in TEST_TOLS:
        stop_k, stop_ll, conv = simulate_stopping_tol(ws["lls"], tol)
        print(f"  tol={tol:<6g} -> stop at iter {stop_k:3d}, logL={stop_ll:10.4f} (converged={conv})")


if __name__ == "__main__":
    main()
