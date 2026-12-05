# R2 Model Design

We choose **four hidden states (N = 4)** for the discrete HMM. Each step corresponds to one sensor window in a participant's sequence. The observations are the six symbols (M = 6) defined in [R1](r1_dataset.md), which combine motion intensity with upright or horizontal posture.

## Expected hidden states

The table gives the state order for initialization. The expected emissions describe which symbols should be common in each state. Each state can emit multiple symbols.

| State index | Expected meaning | Expected emission pattern |
| --- | --- | --- |
| 0 | Upright stillness, such as sitting or standing with little movement | Mostly `O0` (low motion, upright) |
| 1 | Horizontal rest, such as lying with little movement | Mostly `O3` (low motion, horizontal), with occasional `O4` or `O5` during posture adjustments |
| 2 | Moderate upright movement, such as steady walking | Mostly `O1` (medium motion, upright), with some `O2` as intensity varies |
| 3 | Vigorous upright movement, such as brisk or high-impact steps | Mostly `O2` (high motion, upright), with some `O1` as intensity varies |

## Why four states

Posture distinguishes two common low-motion patterns. The [R1 observation codebook](../data/processed/symbol_codebook.csv) reports 2,625 `O0` windows and 1,375 `O3` windows. The two upright movement levels also have substantial support, with 2,087 `O1` windows and 1,218 `O2` windows. Four states let the HMM estimate separate emission and transition patterns for both of those movement levels. A three-state design would pool them into a single expected movement state.

A six-state design based on a separate state for each observation would give the two rare horizontal-motion symbols, `O4` and `O5`, dedicated states even though they occur in only 47 of the 7,352 training windows combined. We treat them as possible emissions from brief movements. The original activity labels also give limited guidance for choosing the state count because, for example, both sitting and standing can produce `O0`. With six observation symbols, the HMM has $N(N-1) + N(6-1) + (N-1)$ free parameters across $P$, $E$, and $\pi$. This gives 35 for $N=4$ and 65 for $N=6$.

These interpretations are hypotheses for the unlabeled training sequences. After training, the emission distributions and decoded sequences can show whether moderate and vigorous movement formed distinct states. The `eval_only` labels are reserved for post-training interpretation. In unsupervised Baum–Welch, the learned state indices 0–3 can permute. R6 matches the learned states to interpretations using their emission profiles and post-training evaluation.

## Handoff to R3

Use state order 0–3 as listed above and observation columns `O0` through `O5` in codebook order. The shape of $P$ is 4 × 4, the shape of $E$ is 4 × 6, and $\pi$ has length 4. Each participant starts a separate sequence with the same initial distribution $\pi$.
