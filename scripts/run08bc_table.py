"""Table 2 (cipher task, unlimited pool): which settings learn the in-context copy circuit.

Reads Run 8b (16 letters, 24 pairs: AdamW 3e-4 / 1e-3 / 3e-3, Muon 0.005, Muon on MLP only), Run 8c
(8 letters, 16 pairs, plus Muon on attention only on 16 letters) and, if present, Run 8e (16
letters, 1,000-step warm-up then cosine decay to zero at 150,000 steps). A fresh cipher in every
prompt, so only in-context decoding can lower the loss. Per run:
  copy onset     first evaluation at which accuracy on repeated letters of new ciphers passes 0.5
  acc repeated   accuracy on repeated letters (seen earlier in the prompt) of new ciphers, at the end
  gap            cross-entropy minus the optimal in-context decoder's, at the end (nats), on
                 repeated letters, on letters not yet seen in the prompt, and on all letters.
                 WRITEUP_MECHANISM.md and the v1 paper report the not-yet-seen gap.
"End" is the last evaluation.
usage: python scripts/run08bc_table.py results/run08b_calib results/run08c_easy [results/run08e_cosine] > reports/run08bc_table.md
"""
import glob
import json
import os
import sys
from collections import defaultdict

LR = {3e-4: "3e-4", 1e-3: "1e-3", 3e-3: "3e-3", 5e-3: "0.005"}


def label(c):
    o = "AdamW" if c["opt"] == "adamw" else "Muon"
    s = f"{o} {LR.get(c['lr'], c['lr'])}"
    if c["route"] != "all":
        s += {"attn": " on attention only", "mlp": " on MLP only"}[c["route"]]
    if c.get("schedule", "const") != "const":
        s += f", {c['schedule']} to {c['steps'] // 1000}k"
    return s


def main():
    groups = defaultdict(list)
    for d in sys.argv[1:]:
        for f in sorted(glob.glob(os.path.join(d, "*", "metrics.jsonl"))):
            rd = os.path.dirname(f)
            c = json.load(open(os.path.join(rd, "config.json")))
            rows = [json.loads(l) for l in open(f)]
            b = json.load(open(os.path.join(rd, "baselines.json")))
            done = os.path.exists(os.path.join(rd, "done.json"))
            on = next((r["step"] for r in rows if r.get("acc_ood_seen", 0) > 0.5), None)
            L = rows[-1]
            groups[(c["V"], c["K"], label(c))].append(dict(
                seed=c["seed"], onset=on, acc=L["acc_ood_seen"], done=done, step=L["step"], steps=c["steps"],
                gs=L["ce_ood_seen"] - b["ce_icl_ood_seen"], gu=L["ce_ood_unseen"] - b["ce_icl_ood_unseen"], ga=L["ce_ood"] - b["ce_icl_ood"]))
    print(__doc__.split("usage:")[0].strip(), "\n")
    print("| puzzle | setting | learned to copy | copy onset (per seed) | acc repeated (per seed) | gap repeated | gap not yet seen | gap all |")
    print("|---|---|---|---|---|---|---|---|")
    order = sorted(groups, key=lambda k: (-k[0], "Muon" in k[2], k[2]))
    for k in order:
        rs = sorted(groups[k], key=lambda r: r["seed"])
        n_on = sum(r["onset"] is not None for r in rs)
        unfinished = [r for r in rs if not r["done"]]
        tag = f" (running: at step {min(r['step'] for r in unfinished):,} of {rs[0]['steps']:,})" if unfinished else ""
        f = lambda key: " ".join(f"{r[key]:+.2f}" for r in rs)
        ons = ", ".join("never" if r["onset"] is None else f"{r['onset']:,}" for r in rs)
        accs = " ".join(f"{r['acc']:.2f}" for r in rs)
        print(f"| {k[0]} letters, {k[1]} pairs | {k[2]}{tag} | {n_on} of {len(rs)} | "
              f"{ons} | {accs} | {f('gs')} | {f('gu')} | {f('ga')} |")


if __name__ == "__main__":
    main()
