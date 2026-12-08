"""Run 6, numbers for the clocks figure (v2 review): per seed, the threshold gap between the
settings that memorise like Muon and those that behave like AdamW, at a matched value of each clock.

Groups (from the end-of-training thresholds in reports/run06_table.md):
  Muon-like:  Muon 0.005, Muon 5 NS steps norm-matched, Muon on MLP only
  AdamW-like: AdamW 3e-4, Adam direction at Muon's step size, Muon 0 and 2 NS steps, Muon on attention only
For every setting and seed, log2 M*(t) is computed at each evaluation (pools 16..256), and each
clock is made monotone with run06_mech.monotone_clock (the logged training loss ticks up in every
series, so the raw arrays cannot be interpolated). Each clock is compared at three points of the
range all eight settings of that seed cover: its far end ("the largest value each clock reaches in
both groups"; for training loss, the lowest loss), its start, and the geometric middle.
  gap        = mean log2 M* of Muon-like settings - mean of AdamW-like settings
  separation = lowest Muon-like setting - highest AdamW-like setting (> 0: the groups do not overlap)
usage: python scripts/run06_clock_gaps.py results/run06_mech reports/run06_clock_gaps.md
"""
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from analyze import load  # noqa: E402
from scripts.run06_mech import LABEL, dfro, monotone_clock, setting  # noqa: E402
from stats import threshold_log2M  # noqa: E402

# Before about step 2,000 the threshold first falls while ICL forms (the dip in the clocks figure),
# so earlier evaluations measure ICL onset, not memorisation; they are left out.
MIN_STEP = 2000
MUON_LIKE = ["muon_base", "muon_ns5fm", "muon_mlp"]
ADAM_LIKE = ["adamw_base", "adamw_fn", "muon_ns0fm", "muon_ns2fm", "muon_attn"]
CLOCKS = {
    "step": (lambda row: max(row["step"], 1), False),
    "path length (attn + MLP)": (lambda row: row["path_attn"] + row["path_mlp"], False),
    "distance from init": (lambda row: dfro(row), False),
    "training loss (running min)": (lambda row: row["train_loss"] if row["train_loss"] is not None else np.nan, True),
}


def curves(d, sd, fx, decreasing):
    ms = sorted(M for (q, M) in d if q == sd)
    rows = [d[(sd, M)]["rows"] for M in ms]
    n = min(len(r) for r in rows)
    xs, ys = [], []
    for i in range(n):
        if rows[0][i]["step"] < MIN_STEP:
            continue
        y = threshold_log2M(ms, [r[i]["alpha_ood"] for r in rows])
        x = np.nanmean([fx(r[i]) for r in rows])   # mean over pools, as in the figure
        if np.isfinite(x) and np.isfinite(y):
            xs.append(x)
            ys.append(y)
    return monotone_clock(xs, ys, decreasing)


def main():
    res, outp = sys.argv[1:3]
    runs = [r for r in load(res) if r["done"] is not None and r["done"]["status"] == "ok"]
    by = defaultdict(dict)
    for r in runs:
        by[setting(r["cfg"])][(r["cfg"]["seed"], r["cfg"]["M"])] = r
    seeds = sorted({k[0] for d in by.values() for k in d})
    out = [__doc__.split("usage:")[0].strip(), ""]
    summary = []
    for cname, (fx, dec) in CLOCKS.items():
        out += [f"## {cname}", "",
                "| seed | point | clock value | gap (doublings) | separation | " + " | ".join(LABEL[s] for s in MUON_LIKE + ADAM_LIKE) + " |",
                "|---|---|---|---|---|" + "---|" * len(MUON_LIKE + ADAM_LIKE)]
        for sd in seeds:
            cv = {s: curves(by[s], sd, fx, dec) for s in MUON_LIKE + ADAM_LIKE}
            lo = max(x.min() for x, _ in cv.values())
            hi = min(x.max() for x, _ in cv.values())
            dropped = []
            if not hi > lo:
                # AdamW 3e-4 never gets as far from initialisation as the others do by step 2,000:
                # compare the other seven and report AdamW's end point on its own.
                x, y = cv.pop("adamw_base")
                dropped = [f"AdamW 3e-4 left out: it ends at {x.max():.4g} with log2 M* {y[-1]:.2f}"]
                lo = max(x.min() for x, _ in cv.values())
                hi = min(x.max() for x, _ in cv.values())
            if not hi > lo:
                summary += [(cname, p, sd, np.nan, np.nan) for p in ("start", "middle", "far end")]
                out.append(f"| {sd} | no common range ({lo:.4g} to {hi:.4g}) | | | |")
                continue
            pts = {"far end": lo if dec else hi, "middle": float(np.sqrt(lo * hi)), "start": hi if dec else lo}
            for pname, xv in pts.items():
                v = {s: float(np.interp(xv, *cv[s])) for s in cv}
                al = [s for s in ADAM_LIKE if s in v]
                gap = np.mean([v[s] for s in MUON_LIKE]) - np.mean([v[s] for s in al])
                sep = min(v[s] for s in MUON_LIKE) - max(v[s] for s in al)
                summary.append((cname, pname, sd, gap, sep))
                out.append(f"| {sd} | {pname} | {xv:.4g} | {gap:+.2f} | {sep:+.2f} | " + " | ".join(f"{v[s]:.2f}" if s in v else "-" for s in MUON_LIKE + ADAM_LIKE) + " |")
            out += [f"| {sd} | {t} |" for t in dropped]
        out.append("")
    out += ["## Summary: gap per seed (separation per seed)", "", "| clock | point | gap, seeds 0 1 2 | separation, seeds 0 1 2 |", "|---|---|---|---|"]
    for cname in CLOCKS:
        for pname in ("start", "middle", "far end"):
            rows = [x for x in summary if x[0] == cname and x[1] == pname]
            out.append(f"| {cname} | {pname} | {' '.join(f'{x[3]:+.2f}' for x in rows)} | {' '.join(f'{x[4]:+.2f}' for x in rows)} |")
    txt = "\n".join(out)
    print(txt)
    open(outp, "w").write(txt + "\n")


if __name__ == "__main__":
    main()
