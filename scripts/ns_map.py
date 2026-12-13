"""What k Newton-Schulz iterations do to one singular value (Muon's quintic, Keller Jordan's coefficients).

NS_k scales its input to unit Frobenius norm, so every singular value starts in (0, 1]. Each
iteration maps s -> a s + b s^3 + c s^5. The table shows where small and large values end up after
k iterations, and for each k the smallest starting value s0 such that every s >= s0 ends at 0.5 or
more. No output ever exceeds 1.2024, the peak of one iteration (at s = 0.5545), and values between
0.68 and 1.2 stay in that range. Added 2026-12-06 for the v2 review (Appendix G of the final report).
Corrected 2026-12-08: the first version asked for every s >= s0 to end inside [0.5, 1.2]. The
iteration's peak, 1.2024, sits just above that upper edge, so the cut-offs it printed (0.175 after
two iterations, 0.0043 after five) measured where the peak pokes past 1.2, not where small
directions are lifted. The lower edge alone gives 0.044 and 0.0011.
usage: python scripts/ns_map.py > reports/ns_map.txt
"""
import numpy as np

A, B, C = 3.4445, -4.7750, 2.0315
S0 = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
GRID = np.logspace(-5, 0, 200001)
LO = 0.5


def ns(s, k):
    s = np.asarray(s, dtype=np.float64)
    for _ in range(k):
        s = A * s + B * s**3 + C * s**5
    return s


print("start s  " + " ".join(f"{s:>7g}" for s in S0))
for k in range(7):
    print(f"k={k}      " + " ".join(f"{v:7.3f}" for v in ns(S0, k)))
print(f"\nsmallest s0 such that every start s >= s0 ends at {LO} or more after k iterations")
for k in range(1, 7):
    out = ns(GRID, k)
    bad = np.where(out < LO)[0]
    s0 = GRID[bad[-1] + 1] if len(bad) else GRID[0]
    sel = out[GRID >= s0]
    print(f"k={k}: s0 = {s0:.3g}   outputs for s >= s0 span [{sel.min():.3f}, {sel.max():.3f}]")
x = np.linspace(0, 1, 100001)
p = A * x + B * x**3 + C * x**5
print(f"\nlargest output of one iteration on [0, 1]: {p.max():.4f} at s = {x[p.argmax()]:.4f}")
