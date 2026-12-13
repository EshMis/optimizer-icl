"""Is Muon's regression lead only speed? Run 3 (AdamW 3e-4 vs Muon 0.005, 4 seeds, 300k steps).

Three readings, all from logged evaluations (no training):
1. Clock shift: for each pool size and seed, the factor k that best maps Muon's curve onto AdamW's
   (AdamW at step t against Muon at step t/k, compared on a log-step grid). If Muon only travels the
   same path faster, one k should fit every observable and leave little residual.
2. Best new-task error: the lowest new-task error each run reaches. No change of clock moves a
   minimum, so a paired difference here is not a speed effect.
3. Threshold at matched training loss (reviewer 7's request): log2 M* against the training loss
   averaged over pool sizes, as in the paper's Fig. 3, with the paired gap per seed on the common loss range.
Added 2026-12-07 for the v2 review.
usage: python scripts/speed_vs_path.py results/run03_long > reports/speed_vs_path.txt
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze import load  # noqa: E402

runs = [r for r in load(sys.argv[1]) if r["done"] and r["done"]["status"] == "ok"]
R = {(r["cfg"]["opt"], r["cfg"]["M"], r["cfg"]["seed"]): r for r in runs}
POOLS = sorted({m for (_, m, _) in R})
SEEDS = sorted({s for (_, _, s) in R})


def curve(r, key):
    st = np.array([row["step"] for row in r["rows"]], float)
    if key == "new/ridge":
        y = np.array([row["mse_ood_last"] for row in r["rows"]]) / r["base"]["ridge_ood_mse_pos"][-1]
    elif key == "pool/dMMSE":
        y = np.array([row["mse_id_last"] for row in r["rows"]]) / r["base"]["dmmse_id_mse_pos"][-1]
    else:
        y = np.array([row[key] for row in r["rows"]], float)
    keep = st >= 10  # drop step 0 (log axis); Muon reaches its best new-task error before step 1,000 at small pools
    return st[keep], y[keep]


def shift_fit(sa, ya, sm, ym, logy):
    """Best k (AdamW at t ~ Muon at t/k), searched over 1..16, and RMS residual before/after."""
    f = (lambda v: np.log(v)) if logy else (lambda v: v)
    grid = np.geomspace(4000, 300000, 80)
    a = f(np.interp(np.log(grid), np.log(sa), ya))
    best = (math.inf, 1.0)
    for k in np.geomspace(1, 16, 161):
        g = grid / k
        ok = g >= sm[0]
        m = f(np.interp(np.log(g[ok]), np.log(sm), ym))
        res = float(np.sqrt(np.mean((a[ok] - m) ** 2)))
        if res < best[0]:
            best = (res, float(k))
    m0 = f(np.interp(np.log(grid), np.log(sm), ym))
    return best[1], float(np.sqrt(np.mean((a - m0) ** 2))), best[0]


print("## 1. Clock shift: AdamW at step t against Muon at step t/k (steps 4k-300k)\n")
print("| observable | M | best k per seed | RMS gap, k=1 | RMS gap, best k |")
print("|---|---|---|---|---|")
for key, logy in (("alpha_ood", False), ("new/ridge", True), ("pool/dMMSE", True)):
    for M in POOLS:
        ks, r0, r1 = [], [], []
        for s in SEEDS:
            if ("adamw", M, s) not in R or ("muon", M, s) not in R:
                continue
            k, a0, a1 = shift_fit(*curve(R[("adamw", M, s)], key), *curve(R[("muon", M, s)], key), logy)
            ks.append(k); r0.append(a0); r1.append(a1)
        unit = " (log)" if logy else ""
        print(f"| {key}{unit} | {M} | {' '.join(f'{k:.1f}' for k in ks)} | {np.mean(r0):.3f} | {np.mean(r1):.3f} |")

print("\n## 2. Best new-task error reached (relative to ridge), paired by seed\n")
print("| M | AdamW best (per seed) | Muon best (per seed) | log2 Muon/AdamW per seed | seeds where Muon's best is worse |")
print("|---|---|---|---|---|")
for M in POOLS:
    a = [curve(R[("adamw", M, s)], "new/ridge")[1].min() for s in SEEDS]
    m = [curve(R[("muon", M, s)], "new/ridge")[1].min() for s in SEEDS]
    d = np.log2(np.array(m) / np.array(a))
    print(f"| {M} | {' '.join(f'{v:.2f}' for v in a)} | {' '.join(f'{v:.2f}' for v in m)} | "
          f"{' '.join(f'{v:+.2f}' for v in d)} | {int((d > 0).sum())}/{len(d)} |")


def thr(Ms, al, c=0.5):
    x = np.log2(Ms)
    for i in range(len(x) - 1):
        if al[i] >= c > al[i + 1]:
            return x[i] + (al[i] - c) / (al[i] - al[i + 1]) * (x[i + 1] - x[i])
    return math.nan


print("\n## 3. Threshold against training loss (mean over pool sizes), paired by seed\n")
print("Training loss here is the mean of the five pools' logged training loss at the same step, as in the paper's Fig. 3.")
print("Gap = log2 M*(Muon) - log2 M*(AdamW) at equal training loss, on the loss range both runs cover.\n")
print("| seed | loss range compared | gap at the high-loss end | middle | low-loss end |")
print("|---|---|---|---|---|")
for s in SEEDS:
    xy = {}
    for o in ("adamw", "muon"):
        rows = [R[(o, M, s)]["rows"] for M in POOLS]
        n = min(len(r) for r in rows)
        xs, ys = [], []
        for i in range(n):
            if rows[0][i]["step"] < 1000:
                continue
            t = thr(POOLS, [r[i]["alpha_ood"] for r in rows])
            if np.isfinite(t):
                xs.append(np.mean([r[i]["train_loss"] for r in rows])); ys.append(t)
        xy[o] = (np.array(xs), np.array(ys))
    lo = max(xy[o][0].min() for o in xy); hi = min(xy[o][0].max() for o in xy)
    if not hi > lo:
        print(f"| {s} | no overlap | | | |"); continue
    pts = np.geomspace(hi, lo, 3)
    gaps = []
    for p in pts:
        v = {}
        for o, (x, y) in xy.items():
            order = np.argsort(x)
            v[o] = np.interp(p, x[order], y[order])  # sorted by loss, so a non-monotone loss cannot scramble it
        gaps.append(v["muon"] - v["adamw"])
    print(f"| {s} | {hi:.3f} to {lo:.3f} | {gaps[0]:+.2f} | {gaps[1]:+.2f} | {gaps[2]:+.2f} |")
