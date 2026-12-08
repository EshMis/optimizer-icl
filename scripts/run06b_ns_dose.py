"""Run 6 + Run 6b (v2 review): threshold M* against the number of Newton-Schulz iterations.

Muon 0.005 with 0 to 5 Newton-Schulz iterations, every update rescaled to the Frobenius norm of an
exactly orthogonal update (--fro_match), so only the shape of the update changes. 0, 2 and 5 come
from Run 6, 1, 3 and 4 from Run 6b; pools 16 to 256, three paired seeds, 30,000 steps. AdamW 3e-4
and Muon 0.005 from Run 6 are drawn as reference lines. Settings with fewer than three finished
seeds are reported but marked.
usage: python scripts/run06b_ns_dose.py results/run06_mech results/run06b_ns_dose reports/figs/run06b
"""
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze import load  # noqa: E402
from scripts.run06_mech import setting  # noqa: E402
from stats import tail_mean, threshold_log2M  # noqa: E402


def main():
    r6, r6b, outd = sys.argv[1:4]
    os.makedirs(outd, exist_ok=True)
    per = defaultdict(lambda: defaultdict(dict))  # setting -> seed -> M -> alpha
    for d in (r6, r6b):
        if not os.path.isdir(d):
            continue
        for r in load(d):
            if r["done"] is not None and r["done"]["status"] == "ok":
                per[setting(r["cfg"])][r["cfg"]["seed"]][r["cfg"]["M"]] = tail_mean(r, "alpha_ood")
    thr = {}
    for s, bys in per.items():
        thr[s] = {sd: threshold_log2M(sorted(a), [a[M] for M in sorted(a)]) for sd, a in bys.items() if len(a) == 5}
    ref = thr["adamw_base"]
    out = ["| Newton-Schulz steps | seeds | M* | log2 M* per seed | vs AdamW, doublings per seed |", "|---|---|---|---|---|"]
    xs, ys, es = [], [], []
    for n in range(6):
        s = f"muon_ns{n}fm"
        t = thr.get(s, {})
        if not t:
            out.append(f"| {n} | 0 | not run yet | | |")
            continue
        sds = sorted(t)
        v = np.array([t[sd] for sd in sds])
        dv = [t[sd] - ref[sd] for sd in sds if sd in ref]
        out.append(f"| {n} | {len(sds)}{'' if len(sds) == 3 else ' (incomplete)'} | {2 ** v.mean():.0f} | "
                   f"{' '.join(f'{x:.2f}' for x in v)} | {' '.join(f'{x:+.2f}' for x in dv)} |")
        xs.append(n)
        ys.append(v.mean())
        es.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0)
    txt = "\n".join(out)
    print(txt)
    open(os.path.join(outd, "ns_dose_table.md"), "w").write(txt + "\n")

    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.errorbar(xs, ys, yerr=es, color="#e0a000", marker="o", lw=2, capsize=3, label="Muon, n Newton-Schulz steps, norm-matched")
    for s, lab, col in (("adamw_base", "AdamW 3e-4", "#2a78d6"), ("muon_base", "Muon 0.005", "#eb6834")):
        if s in thr:
            ax.axhline(np.mean(list(thr[s].values())), color=col, ls="--", lw=1.2, label=lab)
    ax.set_xlabel("Newton-Schulz iterations")
    ax.set_ylabel("log2 M* at 30,000 steps")
    ax.set_xticks(range(6))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outd, "threshold_vs_ns_steps.png"), dpi=160)


if __name__ == "__main__":
    main()
