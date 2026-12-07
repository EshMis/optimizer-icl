"""Cut-off sensitivity of the threshold M*: is Muon's lead an artefact of reading alpha at 0.5?

M* is recomputed at cut-offs 0.3 to 0.7 for every Run 2 and Run 5 cell (30k steps, no weight
decay, pools up to 1,024), then the paired per-seed gap log2 M*(Muon) - log2 M*(AdamW) is
printed for each pairing of learning rates. Added 2026-12-06 for the v2 review.
usage: python scripts/cutoff_sensitivity.py results/run02_main > reports/cutoff_sensitivity.txt
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze import load  # noqa: E402

def thr(Ms, al, c):
    x = np.log2(Ms)
    for i in range(len(x) - 1):
        if al[i] >= c > al[i + 1]:
            return x[i] + (al[i] - c) / (al[i] - al[i + 1]) * (x[i + 1] - x[i])
    return math.nan

runs = [r for r in load(sys.argv[1]) if r["done"] and r["done"]["status"] == "ok"
        and r["cfg"]["wd"] == 0 and r["cfg"]["M"] not in (0, None) and r["cfg"]["opt"] in ("adamw", "muon")]
tab = {}
for r in runs:
    c = r["cfg"]
    if not isinstance(c["M"], int) or c["M"] > 1024: continue
    a = float(np.mean([row["alpha_ood"] for row in r["rows"][-5:]]))
    tab.setdefault((c["opt"], c["lr"], c["seed"]), {})[c["M"]] = a
cells = {}
for (o, lr, s), d in tab.items():
    Ms = sorted(d); cells.setdefault((o, lr), {})[s] = (Ms, [d[m] for m in Ms])
cuts = [0.3, 0.4, 0.5, 0.6, 0.7]
print("cell | n seeds | M* at cut-off " + " ".join(map(str, cuts)))
for k in sorted(cells):
    vals = []
    for c in cuts:
        v = [thr(*cells[k][s], c) for s in sorted(cells[k])]
        vals.append(2 ** np.nanmean(v))
    print(k, len(cells[k]), " ".join(f"{v:6.1f}" for v in vals))
pairs = [(("adamw", 3e-4), ("muon", 0.005))] + [((("adamw", a)), ("muon", m)) for a in (3e-5, 1e-4, 3e-4, 1e-3) for m in (0.0025, 0.005, 0.01)]
print("\npaired gap log2 M*(muon) - log2 M*(adamw): mean [min,max over seeds], seeds positive")
for A, B in pairs:
    if A not in cells or B not in cells: continue
    row = []
    for c in cuts:
        d = [thr(*cells[B][s], c) - thr(*cells[A][s], c) for s in sorted(set(cells[A]) & set(cells[B]))]
        d = [x for x in d if np.isfinite(x)]
        row.append(f"{np.mean(d):+.2f}[{min(d):+.2f},{max(d):+.2f}] {sum(x>0 for x in d)}/{len(d)}" if d else "nan")
    print(A, B, " | ".join(row))
