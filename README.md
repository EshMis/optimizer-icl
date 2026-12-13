# How Optimizers Shape In-Context Learning

Code, run arguments and generated results for our final report in CS 182/282A (Deep Neural
Networks, UC Berkeley, Fall 2026), by Luke Wang, Akshaj Gupta, Carolyn Zhuang and Eshaan Mistry.

A transformer trained on a small pool of regression tasks memorises the pool. Only once the pool
is larger than a task-diversity threshold M* does it learn from the prompt instead (in-context
learning, ICL; Raventós et al. 2023). Prior work ties M* to how fast the memorising and in-context
solutions are learned, which the optimizer controls, yet M* had only been measured with AdamW.
We compare AdamW with Muon, which orthogonalises each weight update, in three settings:

1. in-context linear regression (Runs 1 to 7, this directory);
2. in-context letter-substitution ciphers (Run 8, this directory);
3. a ViT-S/16 whose frozen features are tested on classes it never saw ([`vit/`](vit/README.md)).

## What we found

![alpha and new-task error against pool size, AdamW and Muon](reports/figs/writeup/fig1_pool_size.png)

- At a fixed budget of 30,000 steps, Muon needs about twice the task diversity. AdamW (3e-4)
  switches from memorising to ICL at about 41 tasks and Muon (0.005) at about 80. Across AdamW's
  four stable learning rates (23 to 49 tasks) and Muon's three (77 to 80), Muon is higher in
  every pairing, by 0.65 to 1.78 doublings, in 6 of 6 seeds.
- The gap is mostly speed. Muon memorises about four times faster in steps: stretching its
  training curves by a factor of about 4 (2.9 to 6.7) lays them on AdamW's, and against training
  loss the threshold gap nearly vanishes. In runs ten times longer both thresholds keep rising,
  ICL fades for both, and AdamW catches up.
- With 2,048 or more tasks the two optimizers end within 3% of each other.
- Muon's highest learning rate, 0.02, passes the stability rule we fixed in advance but does not
  fit the smallest pools. Counted literally, it holds the gap in 3 to 5 of 6 seeds depending on
  the AdamW rate (`reports/run05_robustness.md`).

### Why Muon memorises faster (Runs 6 and 7)

![threshold over training against four clocks](reports/figs/run06/threshold_vs_clocks.png)

| Setting (changes only how the attention and MLP matrices are updated) | Threshold M* (tasks) |
|---|---|
| AdamW 3e-4 | 41 |
| Adam's update direction at Muon's step size | 48 |
| Muon with orthogonalisation off (0 Newton-Schulz steps), same step size | 41 |
| Muon with 2 Newton-Schulz steps, same step size | 45 |
| Signum at Muon's step size | 51 |
| Muon with 5 Newton-Schulz steps, same step size | 77 |
| Muon 0.005 | 80 |
| Muon on attention matrices only | 36 |
| Muon on MLP matrices only | 71 |

- **Step length explains at most about a fifth of the gap.** At Muon's step size, Adam's
  direction raises M* by 0.21 doublings and Muon without orthogonalisation by -0.03, against
  0.89 for five Newton-Schulz steps.
- **The threshold rises only with near-full orthogonalisation.** Two Newton-Schulz steps give
  +0.12 doublings and five give +0.89. Signum, which equalises entries rather than singular
  directions, recovers about a third of the gap.
- **The effect comes from the MLP.** Muon on the MLP alone gives +0.78 doublings. Muon on
  attention alone lowers M* by 0.22.
- **The gap holds at every width** from 64 to 512 (0.4M to 25M parameters). Both thresholds grow
  as about width^0.44 and Muon's stays 1.75 to 2.0 times AdamW's. Counting training FLOPs rather
  than steps, Muon reaches thresholds of 32 to 64 tasks 2.2 to 6 times sooner (`scripts/flops.py`).
- Three seeds per setting in Run 6 and two or three per width in Run 7. Every between-group
  difference above has the same sign in every seed.


### A second task: in-context ciphers (Run 8)

A hidden permutation of a 16-letter alphabet; the prompt shows 24 (plain, coded) letter pairs
and the model predicts each coded letter. Repeated letters can be copied from the prompt; new
letters can only be guessed among unused codes. Exact Bayes-optimal decoder and memoriser
play the roles of ridge and dMMSE.

- Learning the task needs attention to find the earlier copy of a letter, and training first
  sits on a plateau. **With Muon on attention, every run learns to copy within about 1,200
  steps**: full Muon at steps 1,008 to 1,155, Muon on attention alone at 600 to 671. No AdamW run
  did within 30,000 steps at learning rates 3e-4, 1e-3 or 3e-3 (0 of 9), and Muon on the MLP
  alone did in 1 of 3, at step 13,800.
- On an easier 8-letter version, AdamW 1e-3 passed the copy criterion in two of three seeds but
  reached only 0.58 accuracy on repeated letters, against 1.00 for every Muon setting.
- With cosine decay over 150,000 steps (Run 8e), one of six AdamW runs learned to copy, at step
  10,500; the Muon control did at step 1,128.
- Because AdamW rarely learns the task, the cipher threshold compares full Muon with Muon on
  attention only, which differ only in the MLP. **Muon on the MLP raises the threshold from 77 to
  217 ciphers** (+1.48 doublings, 3 of 3 seeds), the same mechanism as in regression.

### Unseen classes in a vision transformer (`vit/`)

- ViT-S/16 models trained on 344 Objects365 classes with dogs held out. On five-way, five-shot
  dog breeds, Muon-trained features beat AdamW's by 3.6 to 4.3 points whichever optimizer trains
  the small in-context reader. Assigning each query to the nearest class mean gives 51.7%
  (AdamW), 54.8% (SGD) and 56.3% (Muon).
- In the first 0.5% of training an AdamW update puts about 58% of its size into one singular
  direction, against about 20% for SGD and 2 to 5% for Muon, and 98% of the last hidden layer's
  units saturate. Muon avoids that collapse. Details in [`vit/REPORT.md`](vit/REPORT.md).

## Documents

- The final report is the authority for every claim. The documents below were written as the
  runs came in, so their figure numbers and some of their wording predate it.
- [`WRITEUP.md`](WRITEUP.md): the original experiment in plain language (Runs 1 to 5)
- [`WRITEUP_MECHANISM.md`](WRITEUP_MECHANISM.md): why Muon memorises more, the width scan and the cipher task (Runs 6 to 8)
- [`V2_ANSWERS.md`](V2_ANSWERS.md): the analyses added after peer review
- [`LOG.md`](LOG.md): results, run by run
- [`PLAN.md`](PLAN.md): the design, measurements, primary endpoints, significance test and fallbacks, fixed before the runs
- [`reports/`](reports): the generated tables and figures behind every number

## Where each part of the paper comes from

Section, figure and table numbers follow the final report.

| Paper | Runs | Source |
|---|---|---|
| Table 4 (runs), Table 5 (hyperparameters) | all | `tasks/` (the exact arguments of every run, one per line); defaults in `train.py`, `train_cipher.py` |
| Fig. 1 and Sec. 4.1 (threshold at 30,000 steps) | Run 2 | `scripts/writeup_figs.py` -> `reports/figs/writeup/fig1_pool_size.png`; numbers in `reports/run02_table.md`, `reports/writeup_numbers.md` |
| Fig. 2 (training curves over 300,000 steps), onset and fade ratios | Run 3 | `scripts/fig2_training_curves.py` -> `reports/figs/writeup/fig2_with_training_curves.png`, `reports/fig2_training_curves.txt`; `scripts/run03_dynamics.py` -> `reports/run03_dynamics.md` |
| Sec. 4.2 and Appendix H (speed or a different solution) | Run 3 | `scripts/speed_vs_path.py` -> `reports/speed_vs_path.txt` |
| Table 1 and Fig. 7 (ablation), Signum included | Runs 6 and 7b | `scripts/paper_fig_ablation.py results/run06_mech results/run07b_signum reports/figs/fig_ablation.png > reports/table1_ablation.md` |
| Fig. 3 (threshold against four clocks) and its per-seed gaps | Run 6 | `scripts/run06_mech.py` -> `reports/run06_table.md`, `reports/figs/run06/threshold_vs_clocks_2rows.png`; `scripts/run06_clock_gaps.py` -> `reports/run06_clock_gaps.md` |
| Sec. 4.3 effective ranks, Appendix K | Runs 6 and 7b | `scripts/run06_effrank.py` -> `reports/figs/run06_effrank/effrank_table.md` |
| Sec. 4.4, Fig. 6 and Appendix D (learning rates, weight decay) | Runs 2 and 5 | `scripts/run05_robustness.py` -> `reports/run05_robustness.md`, `reports/figs/run05/threshold_vs_lr.png` |
| Fig. 8 (width) and Appendix I (FLOPs) | Run 7 | `scripts/run07_capacity.py` -> `reports/run07_table.md`, `reports/figs/run07/threshold_vs_width.png`; `scripts/flops.py` -> `reports/flops_table.md` |
| Appendix E (cut-offs 0.3 to 0.7) | Runs 2 and 5 | `scripts/cutoff_sensitivity.py` -> `reports/cutoff_sensitivity.txt` |
| Appendix F (examples needed) | Run 2 | `scripts/examples_needed.py` -> `reports/q3_examples_needed_run02.md` |
| Appendix G (Newton-Schulz map) | none (arithmetic) | `scripts/ns_map.py` -> `reports/ns_map.txt` |
| Appendix C (compute) | all | `reports/writeup_numbers.md` (CPU runs), `V2_ANSWERS.md` (GPU-hours), `reports/cost_table.md` (per-step cost), `vit/REPORT.md` (ViT) |
| Run 4 (SGD with momentum, Signum) | Run 4 | `scripts/compare_opts.py` -> `reports/run04_compare.md` |
| Table 2 (who learns to copy, unlimited pool) | Runs 8b and 8c | per-seed tables in `WRITEUP_MECHANISM.md`; `scripts/run08bc_table.py results/run08b_calib results/run08c_easy results/run08e_cosine` (its printed table is not committed yet) |
| Sec. 5 cosine-schedule runs | Run 8e | task files `tasks/run08e_cosine_g{3,6}.txt`; Muon control in `V2_ANSWERS.md`; same script as Table 2 |
| Fig. 4 and the cipher threshold, 77 -> 217 | Runs 8 and 8d | `scripts/run08_cipher.py` -> `reports/run08_table.md`, `reports/run08d_table.md`, `reports/figs/run08d/cipher_vs_pool_size.png` |
| Sec. 6, Table 3, Fig. 5, Appendix J and Table 11 (ViT) | 48 ViT-S/16 runs (A100 GPUs) | `vit/`: Table 3 from `vit/icl/results/seq-cross/cross.md` (learning rate chosen on the held-out classes); figures from `python vit/make_figs.py`; Table 11 from `vit/V2_NOTES.md`; write-up `vit/REPORT.md` |

Task files for an optional Newton-Schulz dose response (Run 6b: 1, 3 and 4 steps, norm-matched)
and its analysis script (`scripts/run06b_ns_dose.py`) are included but were not run.

### What each optimizer costs per training step (measured)

One training step is one batch of 256 prompts: a forward and backward pass through the model,
then the optimizer update. The table gives each part in absolute units.

- **Time (ms)** is measured on the GPU. The percentage column divides the optimizer update's
  time by the forward and backward time: 12% means the update adds 12% on top of the model's
  own work for that step.
- **GFLOPs** are billions of arithmetic operations, counted by PyTorch's FLOP counter. It
  counts matrix products only, so the element-wise work of SGD, AdamW and Signum reads 0.0
  and appears in their time instead. Muon's update is matrix products, so its FLOPs are real.
- **Optimizer memory (MB)** is the state each optimizer keeps for the attention and MLP
  matrices. **Peak GPU memory (GB)** is the most memory in use at any point in a step:
  parameters, gradients, optimizer state, activations and temporaries.

| Width | Parameters | Optimizer | Forward + backward (ms) | Optimizer update (ms) | Update as % of forward + backward | Forward + backward (GFLOPs) | Optimizer update (GFLOPs) | Optimizer memory (MB) | Peak GPU memory (GB) |
|---|---|---|---|---|---|---|---|---|---|
| 64 | 0.4M | SGD with momentum | 9.3 | 0.30 | 3% | 21 | 0.0 | 2 | 0.30 |
| 64 | 0.4M | AdamW | 9.2 | 0.66 | 7% | 21 | 0.0 | 3 | 0.31 |
| 64 | 0.4M | Signum | 9.2 | 1.21 | 13% | 21 | 0.0 | 2 | 0.30 |
| 64 | 0.4M | Muon | 9.3 | 3.42 | 37% | 21 | 0.6 | 2 | 0.30 |
| 128 | 1.6M | SGD with momentum | 13.0 | 0.12 | 1% | 81 | 0.0 | 6 | 0.60 |
| 128 | 1.6M | AdamW | 13.1 | 0.19 | 1% | 81 | 0.0 | 13 | 0.60 |
| 128 | 1.6M | Signum | 13.1 | 0.36 | 3% | 81 | 0.0 | 6 | 0.60 |
| 128 | 1.6M | Muon | 13.0 | 3.06 | 24% | 81 | 5.0 | 6 | 0.60 |
| 256 | 6.3M | SGD with momentum | 29.7 | 0.40 | 1% | 317 | 0.0 | 25 | 1.20 |
| 256 | 6.3M | AdamW | 29.7 | 0.66 | 2% | 317 | 0.0 | 50 | 1.23 |
| 256 | 6.3M | Signum | 29.8 | 0.69 | 2% | 317 | 0.0 | 25 | 1.20 |
| 256 | 6.3M | Muon | 29.9 | 2.83 | 9% | 317 | 40.3 | 25 | 1.20 |
| 512 | 25.2M | SGD with momentum | 85.1 | 1.59 | 2% | 1,252 | 0.0 | 101 | 2.50 |
| 512 | 25.2M | AdamW | 85.1 | 2.59 | 3% | 1,252 | 0.0 | 201 | 2.60 |
| 512 | 25.2M | Signum | 84.7 | 1.96 | 2% | 1,252 | 0.0 | 101 | 2.50 |
| 512 | 25.2M | Muon | 85.1 | 10.42 | 12% | 1,252 | 322.1 | 101 | 2.50 |

Muon's update takes about 3 ms per step up to width 256, where launching its many small GPU
operations sets the time, and 10 ms at width 512. AdamW's takes 0.2 to 2.6 ms. Muon keeps half
of AdamW's optimizer memory. Median of three measurements on an RTX A6000; full tables with
ranges in `reports/cost_table.md` (`scripts/measure_cost.py`).

## Code

| File | What |
|---|---|
| `icl/data.py` | task pool, prompt sampler, ridge and dMMSE reference predictors |
| `icl/model.py` | GPT-2-style transformer over interleaved (x, y) tokens (Garg et al. 2022 format) |
| `icl/optim.py` | Muon (Keller Jordan's update), routing: block matrices get the optimizer under study, all else AdamW |
| `icl/metrics.py` | everything measured at each evaluation: errors by context length, distance to ridge/dMMSE, memorisation score, attention, weight spectra |
| `train.py` | one training run, writing `metrics.jsonl`, checkpoints, `done.json` |
| `sweep.py` | many runs sharing one GPU |
| `analyze.py`, `stats.py` | per-run table and figures; paired statistics across seeds |
| `scripts/compare_opts.py` | all optimizers in one threshold table (Run 4) |
| `scripts/threshold_over_time.py`, `scripts/run03_dynamics.py` | the threshold during training, the clock test and the fade table (Runs 2 and 3) |
| `scripts/examples_needed.py` | how many in-context examples each model needs (question 3) |
| `scripts/run05_robustness.py`, `scripts/run05_table.py` | learning-rate and weight-decay robustness, by the rules fixed in `PLAN.md` (Run 5) |
| `scripts/writeup_figs.py`, `scripts/writeup_numbers.py`, `scripts/check_writeup.py` | the figures and derived numbers in `WRITEUP.md`, and a check that its numbers match the reports |
| `icl/cipher.py`, `icl/cipher_model.py` | cipher task: pool, sampler, exact in-context decoder and pool memoriser; token-in, softmax-out version of the model |
| `train_cipher.py`, `sweep_cipher.py` | one cipher training run; many cipher runs sharing one GPU |
| `scripts/run06_mech.py` | Run 6: threshold per optimizer variant, and the threshold against four clocks |
| `scripts/measure_cost.py`, `scripts/cost_report.py` | measured FLOPs, time per step and optimizer memory for every optimizer and width, and their tables and figure |
| `scripts/flops.py` | training FLOPs per step, and the threshold against cumulative compute across widths |
| `scripts/run07_capacity.py` | Run 7: threshold against width, and Signum at Muon's step size |
| `scripts/run08_cipher.py` | Run 8: cipher threshold, errors and training curves |
| `scripts/cutoff_sensitivity.py` | the threshold and the paired Muon-AdamW gap at cut-offs 0.3 to 0.7 |
| `scripts/fig2_training_curves.py` | new-task error / ridge and pool-task error / dMMSE over 300k steps (Run 3) |
| `scripts/ns_map.py` | what 0 to 6 Newton-Schulz iterations do to each singular value |
| `tasks/` | the exact arguments of every run, one per line |
| `jobs/` | SGE job scripts (cluster-specific interpreter paths go in an uncommitted `jobs/site.env`) |

Install with `pip install -r requirements.txt`. Quick start (CPU, about a minute):

```bash
python train.py --opt muon --lr 0.02 --M 16 --steps 300 --n_layer 2 --n_embd 64 --device cpu --out results/demo
python analyze.py results/demo --figs reports/figs/demo
```

Follow-up options in `train.py`: `--ns_steps` (Newton-Schulz iterations), `--fro_match` (rescale
every Muon or Signum update to full Muon's Frobenius norm), `--route attn|mlp` (which block
matrices get the optimizer under study), `--opt adamw_fn` (Adam's direction at Muon's step size)
and `--eval_pct`. The cipher task:

```bash
python train_cipher.py --opt muon --lr 0.005 --aux_lr 3e-4 --M 256 --steps 15000 --out results/cipher_demo
```

Runs 6 to 8 were trained on RTX A6000 GPUs, three to six runs sharing a GPU, with 32-bit weights,
activations and optimizer states; Muon's Newton-Schulz iteration runs in bfloat16 on GPU, as in the reference implementation.

## Data, checkpoints and reproduction

Per-run metrics (`metrics.jsonl`, several hundred megabytes per study) and model checkpoints are
not in this repository. Every table and figure under `reports/` was generated from them, and
`tasks/` holds the exact arguments to retrain any run. These run from a fresh clone without them:

```bash
pip install -r requirements.txt
python scripts/ns_map.py              # Appendix G; identical to reports/ns_map.txt
python scripts/check_writeup.py       # ties each number in WRITEUP.md and this README to reports/
bash scripts/smoke.sh results/smoke   # every optimizer for 300 steps on CPU (about 3 minutes): the code path, not the science
python vit/make_figs.py               # the ViT figures and vit/numbers.md, from vit/data/vit_page_data.json
```

## ViT study

The report's vision-transformer part (few-shot learning of never-seen classes in a ViT-S/16 trained with
AdamW, Muon and SGD) is in [`vit/`](vit/README.md): its write-up ([`vit/REPORT.md`](vit/REPORT.md)), figures, the
script that draws them (`python vit/make_figs.py`), the numbers they are drawn from, and the code that trained
and tested the ViTs (`vit/icl/`, with its own `vit/requirements.txt`). That code is a separate package from the
root's `icl/`, so it runs from inside `vit/`: `cd vit && python -m pytest icl/tests`. The per-run read-outs and
checkpoints of that study are not in the repository.

## References

Garg et al. 2022 (arXiv:2208.01066); Raventós et al. 2023 (arXiv:2306.15063); Singh et al.
2023 (arXiv:2311.08360); Carroll et al. 2025 (arXiv:2501.17745); Kirsch et al. 2022
(arXiv:2212.04458); Nguyen and Reddy 2024 (arXiv:2412.00104); Jordan et al. 2024, Muon
(kellerjordan.github.io/posts/muon); Liu et al. 2025 (arXiv:2502.16982); Wang et al. 2025, Muon
in tail-end associative memory (arXiv:2509.26030); Muon in associative memory learning, 2026
(arXiv:2602.05725); The Active Ingredient in Muon's Grokking, 2026 (arXiv:2607.20512).
