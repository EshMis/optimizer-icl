"""Fig. 2 with training curves: new-task error / ridge above, pool-task error / dMMSE below.

Run 3 (300k steps, 256 and 1,024 tasks). The lower row is error on the training pool relative to
the memorizer, so it shows how fast each optimizer memorizes. Added 2026-12-06 for the v2 review.
usage: python scripts/fig2_training_curves.py results/run03_long reports/figs/writeup
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze import COL, load  # noqa: E402
runs = [r for r in load(sys.argv[1]) if r["done"] and r["done"]["status"] == "ok"]
fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
for j, M in enumerate((256, 1024)):
    for o, lab in (("adamw", "AdamW 3e-4"), ("muon", "Muon 0.005")):
        rs = [r for r in runs if r["cfg"]["M"] == M and r["cfg"]["opt"] == o]
        ys = {0: [], 1: []}
        for r in rs:
            st = np.array([row["step"] for row in r["rows"]])
            ood = np.array([row["mse_ood_last"] for row in r["rows"]]) / r["base"]["ridge_ood_mse_pos"][-1]
            iid = np.array([row["mse_id_last"] for row in r["rows"]]) / r["base"]["dmmse_id_mse_pos"][-1]
            for i, y in ((0, ood), (1, iid)):
                axes[i][j].plot(np.maximum(st, 1), y, color=COL[o], lw=0.5, alpha=0.4)
                ys[i].append(y)
        for i in (0, 1):
            n = min(len(y) for y in ys[i])
            axes[i][j].plot(np.maximum(st[:n], 1), np.mean([y[:n] for y in ys[i]], 0), color=COL[o], lw=1.8, label=f"{lab} ({len(rs)} seeds)")
    axes[0][j].set_title(f"{M} training tasks")
    axes[1][j].set_xlabel("training step")
for ax in axes.flat:
    ax.set_xscale("log"); ax.set_yscale("log"); ax.grid(alpha=0.3)
axes[0][0].set_ylabel("new-task error / ridge\n(validation: in-context learning)")
axes[1][0].set_ylabel("pool-task error / dMMSE\n(training tasks: memorization)")
axes[0][0].legend(fontsize=8)
fig.tight_layout()
os.makedirs(sys.argv[2], exist_ok=True)
fig.savefig(os.path.join(sys.argv[2], "fig2_with_training_curves.png"), dpi=150)
for M in (256, 1024):
    for o in ("adamw", "muon"):
        rs = [r for r in runs if r["cfg"]["M"] == M and r["cfg"]["opt"] == o]
        tl = [r["rows"][-1]["train_loss"] for r in rs]
        print(M, o, "final pool err/dMMSE", np.round([r["rows"][-1]["mse_id_last"] / r["base"]["dmmse_id_mse_pos"][-1] for r in rs], 3), "final train_loss", np.round(tl, 3))
