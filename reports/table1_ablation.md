| Setting (attention and MLP matrices) | runs | M* | vs AdamW, doublings per seed |
|---|---|---|---|
| AdamW | 15 | 41 | -- |
| Adam direction, Muon's step size | 15 | 48 | +0.08, +0.33, +0.20 |
| Muon, 0 Newton-Schulz steps, Muon's step size | 15 | 41 | -0.04, +0.08, -0.14 |
| Muon, 2 Newton-Schulz steps, Muon's step size | 15 | 45 | +0.07, +0.19, +0.09 |
| Signum, Muon's step size | 15 | 51 | +0.23, +0.34, +0.34 |
| Muon, 5 Newton-Schulz steps, Muon's step size | 15 | 77 | +0.80, +0.95, +0.93 |
| Muon 0.005 (not norm-matched) | 15 | 80 | +0.92, +1.10, +0.83 |
| Muon on attention only | 15 | 36 | -0.16, -0.31, -0.19 |
| Muon on MLP only | 15 | 71 | +0.73, +0.72, +0.90 |
