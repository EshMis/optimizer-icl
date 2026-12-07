"""What k Newton-Schulz iterations do to one singular value (Muon's quintic, Keller Jordan's coefficients).

NS_k scales its input to unit Frobenius norm, so every singular value starts in (0, 1]. Each
iteration maps s -> a s + b s^3 + c s^5. The table shows where small and large values end up after
k iterations, and for each k the smallest starting value s0 such that every s >= s0 ends inside
[0.5, 1.2]. Once inside, values keep oscillating within about [0.68, 1.13] rather than converging to 1.
Added 2026-12-06 for the v2 review (Appendix E).
usage: python scripts/ns_map.py > reports/ns_map.txt
"""
import numpy as np

A, B, C = 3.4445, -4.7750, 2.0315
S0 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
GRID = np.logspace(-5, 0, 200001)
LO, HI = 0.5, 1.2


def ns(s, k):
    s = np.asarray(s, dtype=np.float64)
    for _ in range(k):
        s = A * s + B * s**3 + C * s**5
    return s


print("start s  " + " ".join(f"{s:>7g}" for s in S0))
for k in range(7):
    print(f"k={k}      " + " ".join(f"{v:7.3f}" for v in ns(S0, k)))
print(f"\nsmallest s0 such that every start s >= s0 ends inside [{LO}, {HI}] after k iterations")
for k in range(1, 7):
    out = ns(GRID, k)
    bad = np.where((out < LO) | (out > HI))[0]
    s0 = GRID[bad[-1] + 1] if len(bad) else GRID[0]
    sel = out[GRID >= s0]
    print(f"k={k}: s0 = {s0:.3g}   outputs for s >= s0 span [{sel.min():.3f}, {sel.max():.3f}]")
