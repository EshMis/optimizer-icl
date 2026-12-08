Run 6, numbers for the clocks figure (v2 review): per seed, the threshold gap between the
settings that memorise like Muon and those that behave like AdamW, at a matched value of each clock.

Groups (from the end-of-training thresholds in reports/run06_table.md):
  Muon-like:  Muon 0.005, Muon 5 NS steps norm-matched, Muon on MLP only
  AdamW-like: AdamW 3e-4, Adam direction at Muon's step size, Muon 0 and 2 NS steps, Muon on attention only
For every setting and seed, log2 M*(t) is computed at each evaluation (pools 16..256), and each
clock is made monotone with run06_mech.monotone_clock (the logged training loss ticks up in every
series, so the raw arrays cannot be interpolated). Each clock is compared at three points of the
range all eight settings of that seed cover: its far end ("the largest value each clock reaches in
both groups"; for training loss, the lowest loss), its start, and the geometric middle.
  gap        = mean log2 M* of Muon-like settings - mean of AdamW-like settings
  separation = lowest Muon-like setting - highest AdamW-like setting (> 0: the groups do not overlap)

## step

| seed | point | clock value | gap (doublings) | separation | Muon 0.005 | Muon, 5 NS steps (norm-matched) | Muon on MLP only | AdamW 3e-4 | Adam direction, Muon step size | Muon, 0 NS steps (no orthogonalisation) | Muon, 2 NS steps | Muon on attention only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | far end | 3e+04 | +0.81 | +0.64 | 6.33 | 6.24 | 6.15 | 5.44 | 5.50 | 5.42 | 5.51 | 5.31 |
| 0 | middle | 8265 | +0.68 | +0.22 | 5.68 | 5.70 | 5.50 | 4.49 | 5.18 | 4.95 | 5.28 | 4.85 |
| 0 | start | 2277 | +0.63 | +0.26 | 5.09 | 4.89 | 4.88 | 4.09 | 4.30 | 4.27 | 4.62 | 4.31 |
| 1 | far end | 3e+04 | +0.88 | +0.45 | 6.30 | 6.18 | 5.98 | 5.23 | 5.53 | 5.30 | 5.37 | 4.91 |
| 1 | middle | 8265 | +0.72 | +0.23 | 5.55 | 5.50 | 5.30 | 4.37 | 5.08 | 4.68 | 4.95 | 4.58 |
| 1 | start | 2277 | +0.41 | +0.15 | 4.69 | 4.69 | 4.55 | 4.05 | 4.23 | 4.18 | 4.41 | 4.30 |
| 2 | far end | 3e+04 | +0.91 | +0.65 | 6.35 | 6.45 | 6.42 | 5.50 | 5.69 | 5.35 | 5.59 | 5.31 |
| 2 | middle | 8265 | +0.62 | +0.29 | 5.60 | 5.69 | 5.60 | 4.72 | 5.31 | 4.87 | 5.18 | 4.94 |
| 2 | start | 2277 | +0.31 | +0.12 | 4.88 | 4.87 | 4.87 | 4.40 | 4.64 | 4.39 | 4.75 | 4.66 |

## path length (attn + MLP)

| seed | point | clock value | gap (doublings) | separation | Muon 0.005 | Muon, 5 NS steps (norm-matched) | Muon on MLP only | AdamW 3e-4 | Adam direction, Muon step size | Muon, 0 NS steps (no orthogonalisation) | Muon, 2 NS steps | Muon on attention only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | far end | 1.397e+04 | +0.47 | -0.02 | 5.56 | 5.41 | 5.54 | 5.44 | 4.95 | 4.66 | 5.11 | 5.00 |
| 0 | middle | 8869 | +0.54 | -0.03 | 5.45 | 5.12 | 5.43 | 5.15 | 4.58 | 4.52 | 4.90 | 4.81 |
| 0 | start | 5631 | +0.62 | +0.12 | 5.19 | 4.89 | 5.30 | 4.77 | 4.30 | 4.27 | 4.62 | 4.59 |
| 1 | far end | 1.41e+04 | +0.58 | +0.01 | 5.39 | 5.24 | 5.37 | 5.23 | 4.75 | 4.47 | 4.70 | 4.62 |
| 1 | middle | 8912 | +0.52 | +0.06 | 5.15 | 4.96 | 5.17 | 4.90 | 4.50 | 4.36 | 4.55 | 4.56 |
| 1 | start | 5631 | +0.48 | +0.14 | 4.85 | 4.69 | 4.96 | 4.55 | 4.23 | 4.18 | 4.41 | 4.41 |
| 2 | far end | 1.408e+04 | +0.43 | -0.12 | 5.47 | 5.39 | 5.72 | 5.50 | 5.10 | 4.79 | 5.06 | 5.00 |
| 2 | middle | 8903 | +0.44 | -0.03 | 5.26 | 5.15 | 5.49 | 5.17 | 4.83 | 4.54 | 4.88 | 4.86 |
| 2 | start | 5631 | +0.34 | -0.04 | 4.96 | 4.87 | 5.29 | 4.90 | 4.64 | 4.39 | 4.75 | 4.83 |

## distance from init

| seed | point | clock value | gap (doublings) | separation | Muon 0.005 | Muon, 5 NS steps (norm-matched) | Muon on MLP only | AdamW 3e-4 | Adam direction, Muon step size | Muon, 0 NS steps (no orthogonalisation) | Muon, 2 NS steps | Muon on attention only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | far end | 179.3 | +0.57 | +0.27 | 5.70 | 5.58 | 5.76 | - | 5.19 | 4.79 | 5.15 | 5.31 |
| 0 | middle | 129 | +0.55 | +0.14 | 5.53 | 5.28 | 5.54 | - | 4.92 | 4.59 | 4.96 | 5.14 |
| 0 | start | 92.77 | +0.57 | -0.08 | 5.33 | 4.91 | 5.36 | - | 4.59 | 4.32 | 4.62 | 4.99 |
| 0 | AdamW 3e-4 left out: it ends at 46.76 with log2 M* 5.44 |
| 1 | far end | 179.3 | +0.73 | +0.27 | 5.69 | 5.43 | 5.62 | - | 5.16 | 4.55 | 4.78 | 4.91 |
| 1 | middle | 129 | +0.61 | +0.31 | 5.34 | 5.15 | 5.33 | - | 4.83 | 4.43 | 4.58 | 4.78 |
| 1 | start | 92.83 | +0.52 | +0.18 | 5.03 | 4.79 | 5.06 | - | 4.50 | 4.23 | 4.41 | 4.61 |
| 1 | AdamW 3e-4 left out: it ends at 46.82 with log2 M* 5.23 |
| 2 | far end | 179.1 | +0.63 | +0.17 | 5.75 | 5.51 | 6.05 | - | 5.35 | 4.83 | 5.09 | 5.31 |
| 2 | middle | 129.6 | +0.48 | +0.11 | 5.40 | 5.24 | 5.65 | - | 5.14 | 4.65 | 4.92 | 5.11 |
| 2 | start | 93.73 | +0.36 | -0.08 | 5.13 | 4.93 | 5.35 | - | 4.87 | 4.47 | 4.75 | 5.00 |
| 2 | AdamW 3e-4 left out: it ends at 46.66 with log2 M* 5.50 |

## training loss (running min)

| seed | point | clock value | gap (doublings) | separation | Muon 0.005 | Muon, 5 NS steps (norm-matched) | Muon on MLP only | AdamW 3e-4 | Adam direction, Muon step size | Muon, 0 NS steps (no orthogonalisation) | Muon, 2 NS steps | Muon on attention only |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | far end | 2.173 | +0.17 | +0.06 | 5.52 | 5.55 | 5.49 | 5.35 | 5.36 | 5.41 | 5.43 | 5.20 |
| 0 | middle | 2.385 | +0.26 | +0.08 | 5.26 | 5.21 | 5.27 | 4.81 | 5.06 | 5.05 | 5.13 | 4.87 |
| 0 | start | 2.617 | +0.38 | +0.03 | 5.09 | 4.90 | 4.97 | 4.31 | 4.73 | 4.77 | 4.87 | 4.34 |
| 1 | far end | 2.275 | +0.13 | -0.10 | 5.32 | 5.38 | 5.22 | 5.14 | 5.31 | 5.29 | 5.32 | 4.81 |
| 1 | middle | 2.497 | +0.17 | -0.09 | 4.95 | 4.99 | 4.88 | 4.50 | 4.96 | 4.96 | 4.84 | 4.56 |
| 1 | start | 2.741 | +0.23 | -0.02 | 4.69 | 4.71 | 4.66 | 4.18 | 4.68 | 4.56 | 4.51 | 4.36 |
| 2 | far end | 2.166 | +0.09 | -0.07 | 5.28 | 5.44 | 5.37 | 5.17 | 5.35 | 5.35 | 5.35 | 5.12 |
| 2 | middle | 2.327 | +0.13 | -0.14 | 5.01 | 5.18 | 5.17 | 4.75 | 5.15 | 5.13 | 5.10 | 4.82 |
| 2 | start | 2.5 | +0.11 | -0.08 | 4.88 | 4.89 | 4.96 | 4.54 | 4.92 | 4.96 | 4.90 | 4.69 |

## Summary: gap per seed (separation per seed)

| clock | point | gap, seeds 0 1 2 | separation, seeds 0 1 2 |
|---|---|---|---|
| step | start | +0.63 +0.41 +0.31 | +0.26 +0.15 +0.12 |
| step | middle | +0.68 +0.72 +0.62 | +0.22 +0.23 +0.29 |
| step | far end | +0.81 +0.88 +0.91 | +0.64 +0.45 +0.65 |
| path length (attn + MLP) | start | +0.62 +0.48 +0.34 | +0.12 +0.14 -0.04 |
| path length (attn + MLP) | middle | +0.54 +0.52 +0.44 | -0.03 +0.06 -0.03 |
| path length (attn + MLP) | far end | +0.47 +0.58 +0.43 | -0.02 +0.01 -0.12 |
| distance from init | start | +0.57 +0.52 +0.36 | -0.08 +0.18 -0.08 |
| distance from init | middle | +0.55 +0.61 +0.48 | +0.14 +0.31 +0.11 |
| distance from init | far end | +0.57 +0.73 +0.63 | +0.27 +0.27 +0.17 |
| training loss (running min) | start | +0.38 +0.23 +0.11 | +0.03 -0.02 -0.08 |
| training loss (running min) | middle | +0.26 +0.17 +0.13 | +0.08 -0.09 -0.14 |
| training loss (running min) | far end | +0.17 +0.13 +0.09 | +0.06 -0.10 -0.07 |
