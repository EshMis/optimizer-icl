"""Paper Fig. 4 (fig_ablation) and Table 1 (thresholds of the ablations), from the same runs.

Runs: Run 6 (results/run06_mech, eight settings) and Run 7b (results/run07b_signum, Signum at
Muon's step size), pools 16 to 256, three paired seeds, 30,000 steps. The figure shows alpha on
new tasks against pool size in two panels: (a) update shape at Muon's step size; (b) which block
gets Muon. Points are means over the three seeds, bars are standard errors over seeds. The table
(printed to stdout) gives each setting's threshold M* (2 to the mean of log2 M* over seeds, as in
reports/run06_table.md) and its per-seed difference from AdamW in doublings.
usage: python scripts/paper_fig_ablation.py results/run06_mech results/run07b_signum reports/figs/fig_ablation.png > reports/table1_ablation.md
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

PANELS = [
    ("(a) Update shape, at Muon's step size", [
        ("adamw_base", "AdamW", "#2a78d6"), ("muon_base", "Muon", "#eb6834"),
        ("muon_ns0fm", "Muon, 0 Newton-Schulz steps", "#1baf7a"), ("muon_ns2fm", "Muon, 2 Newton-Schulz steps", "#eda100"),
        ("muon_ns5fm", "Muon, 5 steps, norm-matched", "#e87ba4"), ("adamw_fn", "Adam direction, Muon step size", "#008300"),
        ("signum_fm", "Signum, Muon step size", "#7d7d7d")]),
    ("(b) Which block gets Muon", [
        ("adamw_base", "AdamW (both blocks)", "#2a78d6"), ("muon_base", "Muon (both blocks)", "#eb6834"),
        ("muon_attn", "Muon on attention only", "#6250d6"), ("muon_mlp", "Muon on MLP only", "#e34948")]),
]
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a66", "#e6e5e0", "#ffffff"


TABLE = [("adamw_base", "AdamW"), ("adamw_fn", "Adam direction, Muon's step size"),
         ("muon_ns0fm", "Muon, 0 Newton-Schulz steps, Muon's step size"), ("muon_ns2fm", "Muon, 2 Newton-Schulz steps, Muon's step size"),
         ("signum_fm", "Signum, Muon's step size"), ("muon_ns5fm", "Muon, 5 Newton-Schulz steps, Muon's step size"),
         ("muon_base", "Muon 0.005 (not norm-matched)"), ("muon_attn", "Muon on attention only"), ("muon_mlp", "Muon on MLP only")]


def key(c):
    return "signum_fm" if c["opt"] == "signum" else setting(c)


def main():
    r6, r7b, out = sys.argv[1:4]
    runs = [r for d in (r6, r7b) for r in load(d) if r["done"] is not None and r["done"]["status"] == "ok"]
    by = defaultdict(lambda: defaultdict(list))
    per = defaultdict(dict)  # setting -> seed -> {M: alpha}
    for r in runs:
        a = tail_mean(r, "alpha_ood")
        by[key(r["cfg"])][r["cfg"]["M"]].append(a)
        per[key(r["cfg"])].setdefault(r["cfg"]["seed"], {})[r["cfg"]["M"]] = a
    thr = {s: {sd: threshold_log2M(sorted(d), [d[M] for M in sorted(d)]) for sd, d in per[s].items()} for s in per}
    print("| Setting (attention and MLP matrices) | runs | M* | vs AdamW, doublings per seed |")
    print("|---|---|---|---|")
    for s, lab in TABLE:
        seeds = sorted(thr[s])
        diff = ", ".join(f"{thr[s][sd] - thr['adamw_base'][sd]:+.2f}" for sd in seeds)
        n = sum(len(v) for v in by[s].values())
        print(f"| {lab} | {n} | {2 ** np.mean([thr[s][sd] for sd in seeds]):.0f} | {'--' if s == 'adamw_base' else diff} |")
    Ms = sorted({M for d in by.values() for M in d})
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    fig.patch.set_facecolor(SURF)
    for ax, (title, series) in zip(axes, PANELS):
        ax.set_facecolor(SURF)
        for k, lab, col in series:
            mu = [np.mean(by[k][M]) for M in Ms]
            se = [np.std(by[k][M], ddof=1) / np.sqrt(len(by[k][M])) for M in Ms]
            ax.errorbar(Ms, mu, yerr=se, color=col, lw=2, marker="o", ms=7, mec=SURF, mew=1.5,
                        capsize=3, elinewidth=1.2, label=lab, zorder=3)
        ax.axhline(0.5, color=MUTED, ls=":", lw=1)
        ax.set_xscale("log", base=2); ax.set_xticks(Ms); ax.set_xticklabels([str(M) for M in Ms])
        ax.set_xlabel("number of training tasks M (log scale)", color=MUTED)
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=MUTED)
        ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower left")
    axes[0].set_ylabel("alpha on new tasks\n(1 = memorizer, 0 = ridge)", color=MUTED)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=200, facecolor=SURF)


if __name__ == "__main__":
    main()
