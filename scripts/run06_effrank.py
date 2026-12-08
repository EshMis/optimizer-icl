"""Run 6 and Run 7b (v2 review): effective rank of the weight change against alpha, all seeds and pools,
and singular-value spectra of the MLP update at 64 tasks from the final checkpoints.

Effective rank (Roy and Vetterli 2007) of a matrix with singular values s: exp(entropy of s / sum s).
icl/metrics.py logs it at every evaluation for the change W - W0 of every block matrix. Here a run's
value is the mean over the 16 MLP matrices (fc, proj in 8 layers), or the 32 attention matrices
(q, k, v, o), averaged over the last 5 evaluations, like alpha.

Outputs (in <outdir>):
  effrank_table.md          per seed at 64 tasks, and mean over seeds at every pool size; rank correlation
  effrank_vs_alpha.png      MLP (left) and attention (right) effective rank against alpha, every run
  mlp_update_spectra.png    sorted singular values of the MLP update, divided by the largest, at 64 tasks
usage: python scripts/run06_effrank.py results/run06_mech results/run07b_signum reports/figs/run06_effrank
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
from scripts.run06_mech import COLS, LABEL, ORDER, setting  # noqa: E402
from stats import tail_mean  # noqa: E402

ORDER = ORDER[:5] + ["signum_fm"] + ORDER[5:]
LABEL = dict(LABEL, signum_fm="Signum, norm-matched (Run 7b)")
COLS = dict(COLS, signum_fm="#555555")
MEMORISERS = {"muon_base", "muon_ns5fm", "muon_mlp"}
SPECTRA = ["adamw_base", "muon_ns0fm", "muon_ns2fm", "muon_ns5fm", "muon_base"]


def key(c):
    return "signum_fm" if c["opt"] == "signum" else setting(c)


def erank(r, block, n=5):
    vals = []
    for row in r["rows"][-n:]:
        v = [s[4] for k, s in row["spec"].items() if (k.split(".")[1] in ("fc", "proj")) == (block == "mlp")]
        vals.append(np.mean(v))
    return float(np.mean(vals))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def update_spectra(r):
    """Singular values of W_final - W0 for each MLP matrix. W0 is rebuilt from the seed exactly as
    train.py builds it (torch.manual_seed(seed), then the model on CPU); checked against the logged
    Frobenius norm of the change."""
    import torch
    from icl.model import ICLTransformer
    c = r["cfg"]
    torch.manual_seed(c["seed"])
    m0 = ICLTransformer(c["d"], c["K"], c["n_layer"], c["n_embd"], c["n_head"])
    W0 = {n: p.detach().clone() for n, p in m0.hidden_matrices().items()}
    sd = torch.load(os.path.join(r["dir"], "ckpt", f"step_{c['steps']}.pt"), map_location="cpu")
    out = []
    for n, w0 in W0.items():
        if n.split(".")[2] not in ("fc", "proj"):
            continue
        dW = sd[n].float() - w0.float()
        logged = r["rows"][-1]["spec"][n.replace("blocks.", "").replace(".weight", "")][6]
        assert abs(dW.norm().item() - logged) < 1e-3 * max(1.0, logged), (n, dW.norm().item(), logged)
        s = torch.linalg.svdvals(dW).numpy()
        out.append(s / s[0])
    return np.array(out)  # (16, 128)


def main():
    r6, r7b, outd = sys.argv[1:4]
    os.makedirs(outd, exist_ok=True)
    runs = []
    for d in (r6, r7b):
        for r in load(d):
            if r["done"] is not None and r["done"]["status"] == "ok":
                r["dir"] = os.path.join(d, r["id"])
                runs.append(r)
    by = defaultdict(dict)
    for r in runs:
        by[key(r["cfg"])][(r["cfg"]["seed"], r["cfg"]["M"])] = r
    seeds = sorted({k[0] for d in by.values() for k in d})
    Ms = sorted({k[1] for d in by.values() for k in d})
    pts = []  # (setting, seed, M, alpha, erank mlp, erank attn)
    for s in ORDER:
        for (sd, M), r in sorted(by[s].items()):
            pts.append((s, sd, M, tail_mean(r, "alpha_ood"), erank(r, "mlp"), erank(r, "attn")))

    out = [__doc__.split("Outputs")[0].strip(), ""]
    out += ["## At 64 tasks, per seed: effective rank of the weight change, MLP / attention, and alpha on new tasks", "",
            "| setting | " + " | ".join(f"seed {sd}: MLP / attn / alpha" for sd in seeds) + " | mean MLP | mean attn |",
            "|---|" + "---|" * (len(seeds) + 2)]
    for s in ORDER:
        p = {sd: x for x in pts if x[0] == s and x[2] == 64 for sd in [x[1]]}
        out.append(f"| {LABEL[s]} | " + " | ".join(f"{p[sd][4]:.0f} / {p[sd][5]:.0f} / {p[sd][3]:.2f}" if sd in p else "-" for sd in seeds)
                   + f" | {np.mean([p[sd][4] for sd in p]):.0f} | {np.mean([p[sd][5] for sd in p]):.0f} |")
    out += ["", "## MLP effective rank, mean over seeds, at every pool size", "",
            "| setting | " + " | ".join(f"M={M}" for M in Ms) + " |", "|---|" + "---|" * len(Ms)]
    for s in ORDER:
        out.append(f"| {LABEL[s]} | " + " | ".join(f"{np.mean([x[4] for x in pts if x[0] == s and x[2] == M]):.0f}" for M in Ms) + " |")
    out += ["", "## Does the MLP effective rank separate the memorising settings?", "",
            "Memorising settings: Muon 0.005, Muon 5 NS steps norm-matched, Muon on MLP only. Per pool size and seed:",
            "lowest MLP effective rank among them minus the highest among the other six settings (> 0: fully separated).", "",
            "| M | " + " | ".join(f"seed {sd}" for sd in seeds) + " | lowest other setting is |", "|---|" + "---|" * (len(seeds) + 1)]
    for M in Ms:
        cells, who = [], set()
        for sd in seeds:
            mem = [x for x in pts if x[2] == M and x[1] == sd and x[0] in MEMORISERS]
            oth = [x for x in pts if x[2] == M and x[1] == sd and x[0] not in MEMORISERS]
            top = max(oth, key=lambda x: x[4])
            cells.append(f"{min(x[4] for x in mem) - top[4]:+.0f}")
            who.add(LABEL[top[0]])
        out.append(f"| {M} | " + " | ".join(cells) + f" | highest other: {', '.join(sorted(who))} |")
    out += ["", "## Rank correlation (Spearman) between effective rank and alpha", "",
            "| pool size | MLP vs alpha | attention vs alpha |", "|---|---|---|"]
    for M in Ms + ["all"]:
        q = [x for x in pts if M == "all" or x[2] == M]
        out.append(f"| {M} | {spearman([x[4] for x in q], [x[3] for x in q]):+.2f} | {spearman([x[5] for x in q], [x[3] for x in q]):+.2f} |")

    # scatter
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    mk = {16: "v", 32: "s", 64: "o", 128: "D", 256: "^"}
    for ax, idx, name in ((axes[0], 4, "MLP"), (axes[1], 5, "attention")):
        for s in ORDER:
            for x in [x for x in pts if x[0] == s]:
                ax.scatter(x[idx], x[3], color=COLS[s], marker=mk.get(x[2], "o"), s=30, alpha=0.85, edgecolor="white", lw=0.5)
        ax.set_xlabel(f"{name}: effective rank of W - W0")
        ax.axhline(0.5, color="#999", ls=":", lw=1)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("alpha on new tasks (1 = memoriser)")
    h = [plt.Line2D([], [], color=COLS[s], marker="o", ls="", label=LABEL[s]) for s in ORDER]
    h += [plt.Line2D([], [], color="#444", marker=mk[M], ls="", label=f"M = {M}") for M in Ms]
    axes[1].legend(handles=h, fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.suptitle("Effective rank of the weight change against alpha: 9 settings x 5 pools x 3 seeds, 30,000 steps")
    fig.tight_layout()
    fig.savefig(os.path.join(outd, "effrank_vs_alpha.png"), dpi=160)

    # spectra at 64 tasks
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    out += ["", "## MLP update spectra at 64 tasks (final checkpoint, mean over 16 matrices and 3 seeds)", "",
            "| setting | s_10 / s_1 | s_32 / s_1 | s_64 / s_1 | s_100 / s_1 |", "|---|---|---|---|---|"]
    for s in SPECTRA:
        sp = [update_spectra(by[s][(sd, 64)]) for sd in seeds if (sd, 64) in by[s]]
        mean = np.mean([a.mean(0) for a in sp], 0)
        ax.plot(np.arange(1, len(mean) + 1), mean, color=COLS[s], lw=2, label=LABEL[s])
        out.append(f"| {LABEL[s]} | " + " | ".join(f"{mean[i - 1]:.3f}" for i in (10, 32, 64, 100)) + " |")
    ax.set_yscale("log")
    ax.set_xlabel("singular value index")
    ax.set_ylabel("singular value / largest")
    ax.set_title("MLP weight change at 64 tasks, 30,000 steps", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(outd, "mlp_update_spectra.png"), dpi=160)

    txt = "\n".join(out)
    print(txt)
    open(os.path.join(outd, "effrank_table.md"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
