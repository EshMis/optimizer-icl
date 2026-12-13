"""Figures and the numbers table of the ViT study (Section 6 and Appendix J of the report; figure labels below are REPORT.md's).

usage: python vit/make_figs.py [OUT_DIR]          (default OUT_DIR: vit/figs, next to this file)

Reads vit/data/vit_page_data.json and writes every figure as .png and .pdf, plus vit/numbers.md (the table of
end-of-training numbers quoted in the report). Nothing is typed in by hand: every plotted or printed value
comes from the data file.

The data file holds the per-seed end-of-training values, the means and seed ranges at the 17 checkpoints, and
the per-test, per-layer and control-run differences with their 95% intervals. vit/extract_data.py says where it
comes from. The raw per-run read-outs and the model checkpoints are not in this repository.

Conventions, the same as in the study:
  - "never-seen classes" = mean five-shot accuracy (%) over 14 tests on classes the model was never trained to
    tell apart, nearest class mean on frozen features, 1,000 rounds per test;
  - read points: `gap` = encoder output (mean over patches after block 12), `pre_logits` = after the last hidden
    layer (a linear map and a tanh), which is what the classifier reads;
  - plain = features as they are, equalized = features whitened first;
  - differences are taken seed by seed (same initial weights and data order under each optimizer); intervals are
    95% Student-t intervals over seeds; bands in the training curves are the range over seeds.
Colors and plot style follow scripts/writeup_figs.py, so the ViT figures match the regression figures.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "vit_page_data.json")

COL = {"adamw": "#2a78d6", "muon": "#eb6834", "sgd": "#52514e"}      # as analyze.COL (sgdm there)
INK, MUTED = "#0b0b0b", "#52514e"
NAME = {"adamw": "AdamW (1e-3)", "muon": "Muon (3e-3)", "sgd": "SGD (1.0)"}
# Every figure is drawn at its printed size for a 5.5-inch text width, so `\includegraphics[width=\linewidth]`
# prints its text at 7 to 8.5 pt. Wider columns only make it larger.
TEXTW = 5.5
FS, FS_SMALL, FS_TITLE = 8, 7, 8.5
plt.rcParams.update({"font.size": FS, "axes.titlesize": FS_TITLE, "axes.labelsize": FS, "xtick.labelsize": FS_SMALL,
                     "ytick.labelsize": FS_SMALL, "legend.fontsize": FS_SMALL, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.18,
                     "grid.linewidth": 0.5, "axes.linewidth": 0.7, "lines.linewidth": 1.4, "lines.markersize": 3.5,
                     "legend.frameon": False, "legend.handlelength": 1.6, "figure.facecolor": "white",
                     "savefig.facecolor": "white", "pdf.fonttype": 42})

# the 14 tests, grouped as the report lists them
TESTS = [("dogs_5way", "Dog breeds, 5-way"), ("dogs_20way", "Dog breeds, 20-way"),
         ("dogs_118way", "Dog breeds, 118-way"), ("wildcanids_5way", "Wolves, foxes, kin, 5-way"),
         ("wildcanids_12way", "Wolves, foxes, kin, 12-way"), ("cats", "House-cat breeds, 5-way"),
         ("felines_5way", "Cat family, 5-way"), ("felines_13way", "Cat family, 13-way"),
         ("birds_5way", "Bird species, 5-way"), ("birds_20way", "Bird species, 20-way"),
         ("birds_59way", "Bird species, 59-way"), ("inet_5way", "ImageNet classes, 5-way"),
         ("inet_20way", "ImageNet classes, 20-way"), ("control", "Held-out Objects365, 20-way")]
TICKS = [0, 1, 4, 10, 40, 100]          # % of training labelled on the stretched time axis


def tx(pct):
    """Position of a checkpoint on the time axis: log2(% of training + 0.5), which spreads out the early
    checkpoints (0, 0.5, 1, 2, 4 %) where the optimizers differ most."""
    return np.log2(np.asarray(pct, dtype=float) + 0.5)


def time_axis(ax, ticks=TICKS, label="training done (%)"):
    ax.set_xticks(tx(ticks))
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.set_xlabel(label)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print("wrote", name)


def fig_read_points(D, out):
    """Never-seen classes at the end of training, seed by seed, at the two read points and in the model built
    without the last hidden layer. REPORT.md: Figure 5."""
    sc = D["score"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 3.0), sharey=True)
    for ax, (r, title) in zip(axes, (("p", "Plain reading"), ("w", "Equalized reading (whitened)"))):
        gap, pl, npl = sc[f"un_gap_{r}"], sc[f"un_pl_{r}"], sc[f"np_{r}"]
        for o, k in (("sgd", "s"), ("adamw", "a"), ("muon", "m")):
            g, p = np.array(gap[k]), np.array(pl[k])
            for a, b in zip(g, p):
                ax.plot([0, 1], [a, b], color=COL[o], lw=0.5, alpha=0.35)
            ax.plot([0, 1], [g.mean(), p.mean()], color=COL[o], lw=1.6, marker="o", ms=4, label=NAME[o], zorder=3)
        for o, k, dx in (("adamw", "a", -0.1), ("muon", "m", 0.1)):
            v = np.array(npl[k])
            ax.scatter([2 + dx] * len(v), v, s=6, color=COL[o], alpha=0.4, lw=0, zorder=2)
            ax.scatter([2 + dx], [v.mean()], s=26, marker="D", color=COL[o], edgecolor="white", linewidth=0.8,
                       zorder=3)
        ax.axvline(1.5, color=MUTED, lw=0.6, ls=":")
        # Muon minus AdamW at each place, 95% interval over the five paired seeds; grey where it includes zero
        for x, e in enumerate((gap, pl, npl)):
            clear = abs(e["d"]) > e["hw"]
            ax.text(x, 1.02, f"{e['d']:+.1f} ± {e['hw']:.1f}", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=FS_SMALL, color=INK if clear else MUTED,
                    fontweight="bold" if clear else "normal")
        ax.set_xlim(-0.4, 2.4)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Encoder\noutput", "Last hidden\nlayer", "Built without\nthat layer"], color=INK)
        ax.set_title(title, loc="left", pad=14)
    axes[0].set_ylabel("never-seen classes, accuracy (%)")
    axes[0].legend(loc="lower left")
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "vit_read_points")


def fig_training(D, out):
    """The same test at the 17 checkpoints, with the state of the last hidden layer. REPORT.md: Figure 6 (the final report's Figure 5)."""
    al, x = D["along"], tx(D["pct"])
    keys = (("adamw", "adamw"), ("muon", "muon3"), ("sgd", "sgd"))
    fig, axes = plt.subplots(1, 3, figsize=(TEXTW, 2.35))
    ax = axes[0]
    for o, k in keys:
        s = al[k]["un_pl_w"]
        ax.fill_between(x, s["lo"], s["hi"], color=COL[o], alpha=0.18, lw=0)
        ax.plot(x, s["m"], color=COL[o], marker="o", ms=2.5, label=NAME[o])
    u = al["adamw"]["un_pl_w"]["m"][0]
    ax.axhline(u, color=MUTED, lw=0.6, ls=":")
    ax.text(x[-1], u - 1.0, f"untrained: {u:.1f}", ha="right", va="top", fontsize=FS_SMALL, color=MUTED)
    ax.set_title("Never-seen classes (%)", loc="left")
    ax.legend(loc="upper left", handlelength=1.2, borderaxespad=0.2)
    for ax, key, title in ((axes[1], "sat", "Saturated units (%)"),
                           (axes[2], "plrank", "Stable rank")):
        for o, k in keys:
            ax.plot(x, al[k][key]["m"], color=COL[o], marker="o", ms=2.5)
        ax.set_ylim(bottom=0)
        ax.set_title(title, loc="left")
    for ax in axes:
        time_axis(ax)
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "vit_training")


def fig_tests(D, out):
    """Muon minus AdamW test by test, at both read points and in both readings. Report: Figure G1."""
    P = D["pools"]
    at = {n: i for i, n in enumerate(P["names"])}
    y = np.arange(len(TESTS))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 3.5), sharey=True)
    for ax, (layer, title) in zip(axes, (("pre_logits", "At the last hidden layer"), ("gap", "At the encoder output"))):
        for rule, dy, filled, lab in (("white", 0.17, True, "equalized"), ("plain", -0.17, False, "plain")):
            rows = [P[f"muon3_{rule}_{layer}"][at[n]] for n, _ in TESTS]
            ax.errorbar([r[0] for r in rows], y + dy, xerr=[r[1] for r in rows], fmt="o", ms=3.2, color=COL["muon"],
                        mfc=COL["muon"] if filled else "white", mew=0.9, elinewidth=0.9, label=lab)
        ax.axvline(0, color=MUTED, lw=0.7)
        ax.set_xlabel("Muon − AdamW (points)")
        ax.set_title(title, loc="left")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lab for _, lab in TESTS], color=INK)
    axes[1].legend(loc="lower left")
    fig.tight_layout(w_pad=0.8)
    save(fig, out, "vit_tests")


def fig_depth(D, out):
    """Difference from AdamW after each layer of the model. Report: Figure G2."""
    dp = D["depth"]
    x = np.arange(len(dp["layers"]))
    names = ["patch\nemb."] + [str(i) for i in range(1, 13)] + ["enc.\nout", "pre-\ntanh", "last\nhid."]
    assert len(names) == len(x) and dp["layers"][-3:] == ["gap", "pre_act", "pre_logits"]
    fig, axes = plt.subplots(2, 1, figsize=(TEXTW, 3.9), sharex=True, sharey=True)
    for ax, (rule, title) in zip(axes, (("plain", "Plain reading"), ("white", "Equalized reading (whitened)"))):
        ax.axvspan(12.5, 15.5, color=MUTED, alpha=0.08, lw=0)
        ax.axhline(0, color=MUTED, lw=0.7)
        for o, k, dx in (("sgd", "sgd", 0.1), ("muon", "muon3", -0.1)):
            rows = dp[f"d_{k}_{rule}"]
            ax.errorbar(x + dx, [r[0] for r in rows], yerr=[r[1] for r in rows], color=COL[o], lw=1.2, marker="o",
                        ms=3, elinewidth=0.8, label=f"{NAME[o]} − AdamW")
        ax.set_title(title, loc="left")
        ax.set_ylabel("points")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(names)
    axes[1].set_xlabel("read after the patch embedding, after blocks 1 to 12, and in the head (shaded)")
    axes[0].legend(loc="upper left", ncol=2)
    fig.tight_layout(h_pad=0.6)
    save(fig, out, "vit_depth")


def fig_controls(D, out):
    """The 2x2 at one learning rate: what Muon on the blocks adds, and what Muon on the last hidden layer's
    matrix adds. Report: Figure G3."""
    s3 = D["robust"]["s3"]
    rows = (("val", "Trained classes\n(validation top-1)"),
            ("ICL pre_logits plain", "Never-seen classes,\nlast hidden layer, plain"),
            ("ICL pre_logits white", "Never-seen classes,\nlast hidden layer, equalized"))
    kinds = (("blocks_effect_average", 0.17, "o", True, "Muon on the 12 blocks"),
             ("matrix_effect_average", -0.17, "s", False, "Muon on the last hidden layer's matrix"))
    fig, ax = plt.subplots(figsize=(TEXTW, 2.45))
    ax.axvline(0, color=MUTED, lw=0.7)
    for i, (k, _) in enumerate(rows):
        y0 = len(rows) - 1 - i
        for name, dy, mk, filled, lab in kinds:
            e = s3[k][name]
            ax.errorbar([e["m"]], [y0 + dy], xerr=[e["hw"]], fmt=mk, ms=4.5, color=COL["muon"],
                        mfc=COL["muon"] if filled else "white", mew=1.1, elinewidth=1.0, zorder=3,
                        label=lab if i == 0 else None)
            ax.scatter(list(e["s"].values()), [y0 + dy] * len(e["s"]), s=5, color=INK, alpha=0.55, lw=0, zorder=4)
            clear = abs(e["m"]) > e["hw"]
            ax.text(e["m"] + e["hw"] + 0.06, y0 + dy, f"{e['m']:+.2f} ± {e['hw']:.2f}", va="center",
                    fontsize=FS_SMALL, color=INK if clear else MUTED)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for _, lab in rows][::-1], color=INK)
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xlim(-0.75, 2.85)
    ax.set_xlabel("gain from Muon instead of AdamW (points; lr 1e-3, 3 paired seeds)")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, out, "vit_controls")


def fig_updates(D, out):
    """How concentrated the weight updates are: the share of a matrix's change between two checkpoints that
    lies in its strongest singular direction. Report: Figure G4."""
    b, x = D["blocks"], tx(D["pct"][1:])
    series = (("adamw", "adamw", "-", "AdamW 1e-3"), ("sgd", "sgd", "-", "SGD 1.0"),
              ("muon", "muon1", "--", "Muon 1e-3 (AdamW's rate)"), ("muon", "muon3", "-", "Muon 3e-3"))
    fig, axes = plt.subplots(1, 2, figsize=(TEXTW, 2.75), sharey=True)
    for ax, (fam, title) in zip(axes, (("attn", "Attention matrices (4 per block)"), ("mlp", "MLP matrices (2 per block)"))):
        for o, k, ls, lab in series:
            ax.plot(x, b[k][f"u_top_{fam}"], color=COL[o], ls=ls, marker="o", ms=2.5, label=lab)
        ax.axhline(100 / 384, color=MUTED, lw=0.6, ls=":")
        ax.set_yscale("log")
        ax.set_yticks([0.3, 1, 3, 10, 30, 100])
        ax.set_yticklabels(["0.3", "1", "3", "10", "30", "100"])
        ax.minorticks_off()
        ax.set_title(title, loc="left")
        time_axis(ax, [0.5, 1, 4, 10, 40, 100], "stretch of training ending at (%)")
    axes[0].text(x[-1], 100 / 384 * 1.15, "even spread over 384 directions", ha="right", va="bottom",
                 fontsize=FS_SMALL, color=MUTED)
    axes[0].set_ylabel("share in the strongest\ndirection (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0), handlelength=2.0)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.8)
    save(fig, out, "vit_updates")


def fig_fifths(D, out):
    """Trained classes by how many training images they have. Report: Figure G5."""
    q, qd = D["quint"], D["quint_diff"]
    x = np.arange(5)
    fig, ax = plt.subplots(figsize=(TEXTW, 2.5))
    ax.axhline(0, color=MUTED, lw=0.7)
    for o, k, dx in (("muon", "muon3", -0.04), ("sgd", "sgd", 0.04)):
        ax.errorbar(x + dx, [r[0] for r in qd[k]], yerr=[r[1] for r in qd[k]], color=COL[o], marker="o",
                    ms=3.5, capsize=2, elinewidth=0.9, label=f"{NAME[o]} − AdamW")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{a:,}–{c:,}\nAdamW {v:.1f}%" for (a, c), v in zip(q["range"], q["adamw"])])
    ax.set_xlabel("trained classes in fifths by training images per class (rarest to commonest)")
    ax.set_ylabel("difference from AdamW,\nvalidation top-1 (points)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save(fig, out, "vit_rare_classes")


def numbers(D):
    """The end-of-training table quoted in the report, as markdown."""
    sc, ac = D["score"], D["across"]
    mean = lambda v: float(np.mean(v))                                               # noqa: E731
    pm = lambda d, hw: f"{d:+.2f} ± {hw:.2f}"                                         # noqa: E731
    rows = [("Trained classes, validation top-1", "val"), ("Rarest fifth of trained classes", "rare"),
            ("Commonest fifth of trained classes", "common"),
            ("Never-seen, encoder output, plain", "un_gap_p"), ("Never-seen, encoder output, equalized", "un_gap_w"),
            ("Never-seen, last hidden layer, plain", "un_pl_p"), ("Never-seen, last hidden layer, equalized", "un_pl_w")]
    out = ["# ViT study: end-of-training numbers", "",
           "Written by `vit/make_figs.py` from `vit/data/vit_page_data.json`. Accuracy in %, means over five seeds;",
           "differences are seed by seed with 95% Student-t intervals.", "",
           "| Measure | AdamW 1e-3 | Muon 3e-3 | SGD 1.0 | Muon − AdamW | SGD − AdamW |", "|---|---|---|---|---|---|"]
    for lab, k in rows:
        s = sc[k]
        out.append(f"| {lab} | {mean(s['a']):.2f} | {mean(s['m']):.2f} | {mean(s['s']):.2f} | {pm(s['d'], s['hw'])} | "
                   f"{pm(s['ds'], s['hws'])} |")
    out += ["", "Cost of the last hidden layer (last hidden layer minus encoder output, within each run):", "",
            "| Reading | AdamW | Muon | SGD |", "|---|---|---|---|"]
    for r, lab in (("p", "plain"), ("w", "equalized")):
        out.append(f"| {lab} | " + " | ".join(pm(*ac[k][r]) for k in ("adamw", "muon3", "sgd")) + " |")
    out += ["", "Model built without the last hidden layer (five seeds each; read at the encoder output):", "",
            "| Measure | AdamW 1e-3 | Muon 3e-3 | Muon − AdamW |", "|---|---|---|---|"]
    for lab, k in (("Trained classes, validation top-1", "np_val"), ("Rarest fifth of trained classes", "np_rare"),
                   ("Never-seen, plain", "np_p"), ("Never-seen, equalized", "np_w")):
        s = sc[k]
        out.append(f"| {lab} | {mean(s['a']):.2f} | {mean(s['m']):.2f} | {pm(s['d'], s['hw'])} |")
    s3 = D["robust"]["s3"]
    out += ["", "The 2x2 at learning rate 1e-3 (three seeds per cell): gain from Muon instead of AdamW on", "",
            "| Measure | the 12 blocks | the last hidden layer's matrix |", "|---|---|---|"]
    for lab, k in (("Trained classes, validation top-1", "val"), ("Never-seen, last hidden layer, plain", "ICL pre_logits plain"),
                   ("Never-seen, last hidden layer, equalized", "ICL pre_logits white")):
        b, m = s3[k]["blocks_effect_average"], s3[k]["matrix_effect_average"]
        out.append(f"| {lab} | {pm(b['m'], b['hw'])} | {pm(m['m'], m['hw'])} |")
    al = D["along"]
    lead = np.array(al["muon3"]["un_pl_w"]["m"]) - np.array(al["adamw"]["un_pl_w"]["m"])
    i = int(np.argmax(lead))
    out += ["", "During training (last hidden layer, equalized, means of five seeds):", "",
            f"- untrained model: {al['adamw']['un_pl_w']['m'][0]:.1f}%; AdamW after 0.5% of training: "
            f"{al['adamw']['un_pl_w']['m'][1]:.1f}%, after 1%: {al['adamw']['un_pl_w']['m'][2]:.1f}%",
            f"- Muon's lead over AdamW is largest after {D['pct'][i]:g}% of training ({lead[i]:.1f} points) and "
            f"{lead[-1]:.1f} at the end",
            f"- saturated units after 0.5%: AdamW {al['adamw']['sat']['m'][1]:.1f}%, Muon {al['muon3']['sat']['m'][1]:.1f}%, "
            f"SGD {al['sgd']['sat']['m'][1]:.1f}%",
            f"- stable rank of the layer's matrix: start {al['adamw']['plrank']['m'][0]:.0f}; AdamW lowest "
            f"{min(al['adamw']['plrank']['m']):.1f}, end {al['adamw']['plrank']['m'][-1]:.0f}; Muon end "
            f"{al['muon3']['plrank']['m'][-1]:.0f}; SGD end {al['sgd']['plrank']['m'][-1]:.0f}", ""]
    return "\n".join(out)


def main(out):
    with open(DATA) as f:
        D = json.load(f)
    os.makedirs(out, exist_ok=True)
    for fn in (fig_read_points, fig_training, fig_tests, fig_depth, fig_controls, fig_updates, fig_fifths):
        fn(D, out)
    with open(os.path.join(HERE, "numbers.md"), "w") as f:
        f.write(numbers(D))
    print("wrote numbers.md")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figs"))
