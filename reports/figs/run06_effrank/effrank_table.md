Run 6 and Run 7b (v2 review): effective rank of the weight change against alpha, all seeds and pools,
and singular-value spectra of the MLP update at 64 tasks from the final checkpoints.

Effective rank (Roy and Vetterli 2007) of a matrix with singular values s: exp(entropy of s / sum s).
icl/metrics.py logs it at every evaluation for the change W - W0 of every block matrix. Here a run's
value is the mean over the 16 MLP matrices (fc, proj in 8 layers), or the 32 attention matrices
(q, k, v, o), averaged over the last 5 evaluations, like alpha.

## At 64 tasks, per seed: effective rank of the weight change, MLP / attention, and alpha on new tasks

| setting | seed 0: MLP / attn / alpha | seed 1: MLP / attn / alpha | seed 2: MLP / attn / alpha | mean MLP | mean attn |
|---|---|---|---|---|---|
| AdamW 3e-4 | 85 / 52 / 0.36 | 85 / 52 / 0.35 | 85 / 54 / 0.39 | 85 | 52 |
| Adam direction, Muon step size | 80 / 53 / 0.37 | 77 / 50 / 0.40 | 80 / 55 / 0.43 | 79 | 53 |
| Muon, 0 NS steps (no orthogonalisation) | 55 / 32 / 0.35 | 51 / 24 / 0.34 | 51 / 26 / 0.33 | 52 | 28 |
| Muon, 2 NS steps | 74 / 35 / 0.36 | 75 / 37 / 0.36 | 74 / 36 / 0.39 | 74 | 36 |
| Muon, 5 NS steps (norm-matched) | 114 / 76 / 0.56 | 114 / 78 / 0.54 | 113 / 76 / 0.62 | 114 | 76 |
| Signum, norm-matched (Run 7b) | 79 / 70 / 0.42 | 87 / 68 / 0.41 | 83 / 70 / 0.46 | 83 | 69 |
| Muon 0.005 | 114 / 77 / 0.59 | 114 / 79 / 0.56 | 114 / 78 / 0.57 | 114 | 78 |
| Muon on attention only | 69 / 77 / 0.38 | 69 / 78 / 0.37 | 68 / 78 / 0.39 | 69 | 78 |
| Muon on MLP only | 115 / 44 / 0.54 | 114 / 38 / 0.49 | 113 / 41 / 0.60 | 114 | 41 |

## MLP effective rank, mean over seeds, at every pool size

| setting | M=16 | M=32 | M=64 | M=128 | M=256 |
|---|---|---|---|---|---|
| AdamW 3e-4 | 82 | 87 | 85 | 82 | 78 |
| Adam direction, Muon step size | 73 | 79 | 79 | 71 | 63 |
| Muon, 0 NS steps (no orthogonalisation) | 53 | 62 | 52 | 43 | 33 |
| Muon, 2 NS steps | 62 | 75 | 74 | 68 | 51 |
| Muon, 5 NS steps (norm-matched) | 110 | 112 | 114 | 114 | 113 |
| Signum, norm-matched (Run 7b) | 93 | 83 | 83 | 82 | 90 |
| Muon 0.005 | 108 | 111 | 114 | 114 | 113 |
| Muon on attention only | 68 | 70 | 69 | 66 | 64 |
| Muon on MLP only | 107 | 112 | 114 | 114 | 112 |

## Does the MLP effective rank separate the memorising settings?

Memorising settings: Muon 0.005, Muon 5 NS steps norm-matched, Muon on MLP only. Per pool size and seed:
lowest MLP effective rank among them minus the highest among the other six settings (> 0: fully separated).

| M | seed 0 | seed 1 | seed 2 | lowest other setting is |
|---|---|---|---|---|
| 16 | +12 | +13 | +16 | highest other: Signum, norm-matched (Run 7b) |
| 32 | +24 | +24 | +26 | highest other: AdamW 3e-4 |
| 64 | +29 | +27 | +27 | highest other: AdamW 3e-4, Signum, norm-matched (Run 7b) |
| 128 | +33 | +31 | +29 | highest other: AdamW 3e-4, Signum, norm-matched (Run 7b) |
| 256 | +20 | +18 | +29 | highest other: Signum, norm-matched (Run 7b) |

## Rank correlation (Spearman) between effective rank and alpha

| pool size | MLP vs alpha | attention vs alpha |
|---|---|---|
| 16 | +0.12 | -0.11 |
| 32 | +0.68 | +0.06 |
| 64 | +0.80 | +0.53 |
| 128 | +0.85 | +0.53 |
| 256 | +0.88 | +0.51 |
| all | +0.23 | +0.24 |

## MLP update spectra at 64 tasks (final checkpoint, mean over 16 matrices and 3 seeds)

| setting | s_10 / s_1 | s_32 / s_1 | s_64 / s_1 | s_100 / s_1 |
|---|---|---|---|---|
| AdamW 3e-4 | 0.516 | 0.250 | 0.130 | 0.064 |
| Muon, 0 NS steps (no orthogonalisation) | 0.432 | 0.123 | 0.047 | 0.016 |
| Muon, 2 NS steps | 0.582 | 0.216 | 0.106 | 0.049 |
| Muon, 5 NS steps (norm-matched) | 0.733 | 0.566 | 0.418 | 0.277 |
| Muon 0.005 | 0.714 | 0.555 | 0.404 | 0.268 |
