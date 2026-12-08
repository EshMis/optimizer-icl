"""Paper figure: cipher task, alpha on new ciphers against pool size, full Muon vs Muon on
attention only (Run 8d). Means over three seeds, bars are standard errors over seeds.
usage: python scripts/paper_fig_cipher.py results/run08d_mlp paper/figs/fig_cipher.png
"""
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.run08_cipher import load, setting, tail  # noqa: E402

SERIES = [("muon", "Muon (both blocks)", "#eb6834"), ("muon_attn", "Muon on attention only (MLP on AdamW)", "#6250d6")]
INK, MUTED, GRID, SURF = "#1f1f1e", "#6b6a66", "#e6e5e0", "#ffffff"


def main():
    res, out = sys.argv[1:3]
    by = defaultdict(lambda: defaultdict(list))
    for r in load(res):
        if r["cfg"]["M"] > 0:
            by[setting(r["cfg"])][r["cfg"]["M"]].append(tail(r, "alpha_ood"))
    Ms = sorted({M for d in by.values() for M in d})
    fig, ax = plt.subplots(figsize=(6, 3.8))
    fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    for k, lab, col in SERIES:
        mu = [np.mean(by[k][M]) for M in Ms]
        se = [np.std(by[k][M], ddof=1) / np.sqrt(len(by[k][M])) for M in Ms]
        ax.errorbar(Ms, mu, yerr=se, color=col, lw=2, marker="o", ms=7, mec=SURF, mew=1.5, capsize=3,
                    elinewidth=1.2, label=lab, zorder=3)
    ax.axhline(0.5, color=MUTED, ls=":", lw=1)
    ax.set_xscale("log", base=2); ax.set_xticks(Ms); ax.set_xticklabels([str(M) for M in Ms], fontsize=8)
    ax.set_xlabel("number of training ciphers M (log scale)", color=MUTED)
    ax.set_ylabel("alpha on new ciphers\n(1 = memorizer, 0 = in-context decoder)", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    fig.tight_layout(); fig.savefig(out, dpi=200, facecolor=SURF)


if __name__ == "__main__":
    main()
