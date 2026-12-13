#!/bin/bash
# Start Run 6b on a GPU once that GPU's Run 8e sweep has finished (v2 review, 2026-12-06/07).
cd "$(dirname "$0")/.."
# The GPU interpreter comes from the uncommitted jobs/site.env (GPU_PY), as in jobs/pack.sh.
[ -f jobs/site.env ] && . jobs/site.env
P=${GPU_PY:-python3}
g=$1
until grep -q "SWEEP DONE" logs/sweep_08e_g$g.log; do sleep 120; done
CUDA_VISIBLE_DEVICES=$g nice -n 10 $P sweep.py tasks/run06b_ns_dose_g$g.txt --parallel 4 --out results/run06b_ns_dose --logdir logs/run06b_g$g > logs/sweep_06b_g$g.log 2>&1
