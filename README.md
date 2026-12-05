# Stochastic Processes — Project 2

Unsupervised Hidden Markov Model (HMM) parameter learning with the **Baum–Welch Algorithm** on smartphone inertial sensor sequences from the **UCI Human Activity Recognition (HAR)** dataset (Fall 2026).

## Repository Structure

```text
.
├── data/
│   ├── raw/                           # Local-only raw UCI HAR dataset (gitignored; not needed for R2–R8)
│   └── processed/                     # Preprocessed unlabeled discrete sequences (M = 6 symbols) & codebook
│       ├── train_sequences.csv        # 21 unlabeled training sequences (7,352 windows total)
│       ├── test_sequences.csv         # 9 unlabeled held-out test sequences (2,947 windows total)
│       ├── symbol_codebook.csv        # Definitions & counts for observation symbols O0..O5
│       ├── discretization_thresholds.csv  # Unsupervised Otsu thresholds fitted on train
│       └── eval_only/                 # Post-training ground-truth labels (ONLY for R6/R8 evaluation!)
├── src/
│   ├── r1_dataset.py                  # R1: Raw signal extraction & pure-NumPy 2D Otsu discretization
│   ├── r3_initialization.py           # R3: Asymmetric initializations of P, E, π + validation
│   ├── r4_baum_welch.py               # R4: Scaled forward/backward, γ/ξ, re-estimation, EM loop
│   ├── r5_convergence.py              # R5: Convergence checks, tolerance sensitivity, log-likelihood plots
│   └── r6_results.py                  # R6: Learned parameter interpretation & ground-truth state alignment
├── tests/
│   └── test_r4_baum_welch.py          # R4 verification (brute force, log-space, textbook step, hmmlearn)
├── outputs/
│   ├── r1/                            # R1 diagnostic plots (feature space, symbol distribution, timeline)
│   ├── r4/                            # R4 learned P/E/π per initialization + log-likelihood histories
│   ├── r5/                            # R5 convergence plots and summary tables
│   └── r6/                            # R6 state summary, confusion tables, and heatmaps
└── docs/
    ├── r1_dataset.md                  # R1 written report & downstream handoff guide for R2–R8
    ├── r2_model_design.md             # R2 choice of N = 4
    ├── r3_initialization.md           # R3 initial P, E, π
    ├── r4_baum_welch.md               # R4 algorithm, formulas, results, verification
    ├── r5_convergence.md              # R5 stopping criterion, monotonicity, log-likelihood curves
    └── r6_results.md                  # R6 parameter interpretation & ground-truth evaluation
```

## Documentation

- [R1 — Dataset, Preprocessing, and Discretization](docs/r1_dataset.md)
- [R2 — HMM Model Design](docs/r2_model_design.md)
- [R3 — HMM Parameter Initialization](docs/r3_initialization.md)
- [R4 — Baum–Welch Algorithm](docs/r4_baum_welch.md)
- [R5 — Convergence Analysis and Log-Likelihood Curves](docs/r5_convergence.md)
- [R6 — Results and State Interpretation](docs/r6_results.md)

## Tasks Tracker *(temporary — remove before submission)*

| Task | Description | Assigned To | Status |
| :--- | :--- | :--- | :--- |
| R1 | Dataset & discretization | Waddah | Done |
| R2 | Model design (choosing N) | Mohamed Ahmed | Done |
| R3 | Initialization (P, E, π) | Tbi| Done |
| R4 | Baum–Welch algorithm | Scooby &Fadi | Done |
| R5 | Convergence & log-likelihood plot | Waddah & Eman | Done |
| R6 | Results & state interpretation | Eman | Done |
| R7 | Comparing different initializations |ODI| Pending |
| R8 | Viterbi decoding / sequence likelihood | Karam | Pending |

## Reproducing R1 from Raw Data (Optional)

Teammates working on `R2`–`R8` can load `data/processed/train_sequences.csv` directly without downloading the raw archive.

If you want to re-run preprocessing from the raw inertial streams:
1. Download and extract the official [UCI HAR Dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) into `data/raw/UCI HAR Dataset/`.
2. Run:
   ```bash
   python src/r1_dataset.py
   ```

## Constraints

All mathematical computations (RMS dynamic acceleration, gravitational component extraction, 1D Otsu between-class variance maximization, and downstream HMM/Baum–Welch/Viterbi algorithms) are implemented **from scratch using only NumPy** (`matplotlib` is used strictly for plotting, and standard Python `csv`/`pathlib` for file I/O).
