# v2 review: answers and status (Akshaj)

Branch `v2-fixes`, off `main` at `f94d53c`. Reviewer numbers follow your note.

## Tasks

**1. AdamW on the cipher task with cosine decay (Run 8e): running, results expected about 02:00 PT Monday.**
`train_cipher.py --schedule cosine` (1,000-step linear warm-up, then cosine to zero at the last
step; the run name gets a `_cosine` suffix, so earlier runs are unaffected). Unlimited pool, 16
letters, 150,000 steps: AdamW 3e-4 and 1e-3 with seeds 0 to 2, and Muon 0.005 seed 0. Task files
are `tasks/run08e_cosine_g{3,6}.txt`, and the results go to `results/run08e_cosine`. The plateau-exit
step and the final accuracy on repeated letters come from
`python scripts/run08bc_table.py results/run08b_calib results/run08c_easy results/run08e_cosine`.
The Muon control learned to copy at step 1,128, the same as on the constant schedule (1,008 to
1,155). The paper has a TODO with both versions of the sentence.

**2. Newton-Schulz dose response (Run 6b): queued.** It starts on the same two A6000s when Run 8e
finishes (`scripts/chain_run06b.sh`) and should finish by about 06:00 PT. There are 45 runs: 1, 3
and 4 steps with `--fro_match`, pools 16 to 256, and 3 seeds. Then
`python scripts/run06b_ns_dose.py results/run06_mech results/run06b_ns_dose reports/figs/run06b`
gives the table and the curve for 0 to 5 steps.

**3. Fig. 5 numbers: `scripts/run06_clock_gaps.py` -> `reports/run06_clock_gaps.md`.**
- *The interpolation bug is real.* The logged training loss (an EMA) ticks up in all 24
  setting x seed series of Run 6, by up to 6.5% of its mean. Distance from initialisation can also
  shrink. `run06_mech.py` now uses the running minimum of the loss (and the running maximum of
  distance) before `np.interp`. The redrawn figure looks almost the same, so the bug did not
  drive the picture.
- *The gap, from step 2,000 on.* Before step 2,000 the threshold dips while ICL forms. The table
  gives log2 M*(Muon-like group) - log2 M*(AdamW-like group) per seed. The Muon-like group is
  Muon 0.005, NS5 norm-matched and Muon on MLP. The AdamW-like group is AdamW, Adam direction,
  NS0, NS2 and Muon on attention. Each clock is read at the furthest value it reaches for all
  settings:

  | clock | gap, seeds 0 1 2 | lowest Muon-like minus highest AdamW-like |
  |---|---|---|
  | step | +0.81 +0.88 +0.91 | +0.64 +0.45 +0.65 (fully apart) |
  | path length | +0.47 +0.58 +0.43 | -0.02 +0.01 -0.12 (touching: AdamW itself sits with the Muon group) |
  | distance from init* | +0.57 +0.73 +0.63 | +0.27 +0.27 +0.17 |
  | training loss | +0.17 +0.13 +0.09 | +0.06 -0.10 -0.07 (overlapping) |

  \*Plain AdamW never gets as far from initialisation as the others do by step 2,000, so this row
  compares the other seven settings. At the end of training AdamW is at distance 47 with log2 M*
  5.2 to 5.5. That is a higher threshold than the Muon-like settings have at that distance.

**4. Effective rank against alpha: `scripts/run06_effrank.py` -> `reports/figs/run06_effrank/`.**
It covers all 3 seeds, 5 pools and 9 settings (Signum from Run 7b included). The seed-0 values match
the v1 table exactly.
- In all 15 pool x seed cells, the three settings that memorise like Muon have a higher MLP
  effective rank (107 to 115) than every other setting, by 12 to 33.
- Within a pool size, the MLP effective rank ranks alpha with Spearman 0.68 to 0.88 (M >= 32).
  At M = 16 it is 0.12, where every setting memorises.
- At 64 tasks, Signum's MLP effective rank is 79, 87 and 83 (mean 83, AdamW 85). So it remains the
  exception, as you planned to say.
- Spectra of the MLP update at 64 tasks, from the final checkpoints (W0 rebuilt from the seed and
  checked against the logged norm), are in `mlp_update_spectra.png`. s_64/s_1 is 0.13 for AdamW,
  0.05 for NS0, 0.11 for NS2, 0.42 for NS5 norm-matched and 0.40 for Muon 0.005. Only 5 steps
  flatten the spectrum.

**5. Scripts committed.**
- Fig. 4 + Table 1: `scripts/paper_fig_ablation.py results/run06_mech results/run07b_signum reports/figs/fig_ablation.png`.
  The script prints Table 1 from the same runs it draws, and Fig. 4 now includes Signum.
  Everything matches v1 except Signum seed 0 (+0.23 here, +0.24 in v1, a rounding difference with
  the Run 7 script).
- Table 2: `scripts/run08bc_table.py`, which reproduces every number in `WRITEUP_MECHANISM.md`.
  Note: the v1 "final gap" column is the cross-entropy gap on letters *not yet seen* in the prompt.
  On repeated letters, which is where copying applies, AdamW's gap is +1.78 to +2.77 nats. The
  script prints both, and so does the revised table.
- Effective-rank table: `reports/figs/run06_effrank/effrank_table.md`.

**6. Induction-head check: not possible without new runs.** `train_cipher.py` saves no
checkpoints. I can add checkpointing and retrain the three settings on the unlimited pool (about
35 GPU-minutes each) if you still want it.

## Questions

1. **GPU-hours.** All runs were on NVIDIA RTX A6000. Wall-clock per GPU, with 3 to 6 runs sharing a
   GPU: Run 6, 16.1; Run 7, 27.1 (7a width 25.1, 7b Signum 2.0); Run 8, 5.6; Run 8b, 2.8; Run 8c,
   2.5; Run 8d, 5.8. Total about 60 GPU-hours, from `SWEEP DONE` lines in `logs/sweep_*.log`. The
   new runs are about 3.6 GPU-hours x 2 for Run 8e and about 8 for Run 6b; I'll send exact numbers.
   (Run 8d is 3.8 times Run 8 because it has 60 runs, plus unlimited pools, at 4 per GPU.)
2. **Precision.** Yes. Weights, activations and optimizer states are fp32, with TF32 turned off
   (`torch.backends.cuda.matmul.allow_tf32 = False` in both trainers). Newton-Schulz runs in
   bf16 on CUDA (`icl/optim.py:14`) and in fp32 on CPU, which covers Runs 1 to 5. There is no
   autocast anywhere.
3. **Cipher setup.**
   - *Vocabulary.* Letters and codes have separate tokens: plain letters 0..V-1 and codes V..2V-1,
     in one embedding of 2V rows (`icl/cipher_model.py`). A prompt is `a1 c1 a2 c2 ... a24 c24`,
     with learned positions. The V-way prediction of c_k is read at the a_k token.
   - *Steps.* Yes. The threshold runs (Runs 8 and 8d) use 15,000 steps, and Table 2 (Runs 8b and
     8c) uses 30,000.
   - *"Fits its own pool".* It is not a filter in the code: `scripts/run08_cipher.py` uses every
     run. It is a check made afterwards. Every pool run of Run 8d (pools 16 to 4,096) ends with
     accuracy on repeated letters of pool ciphers of at least 0.95 (`acc_id_seen`, mean of the
     last 5 evaluations), so no run would have been excluded. The only run below 0.9 is Muon seed
     1 on the unlimited pool (0.77), which does not enter the threshold. Suggested wording: "every
     run that enters the threshold reaches accuracy of at least 0.95 on repeated letters of its
     pool ciphers; this was checked after training and excluded no run."
4. **Table 1's Muon row.** No objection. The 80 row is real Muon 0.005 (not norm-matched), and the
   77 row is 5 Newton-Schulz steps, norm-matched (+0.80, +0.95, +0.93).
5. **"Exactly Muon's step size".** Agreed, and confirmed in the code. `muon_fro_target` is
   sqrt(min(m,n)) * sqrt(max(1, m/n)), the norm of an exactly orthogonal update. Five quintic
   Newton-Schulz steps leave singular values roughly in [0.7, 1.1], and small ones lower. The
   attention ratio (1.43) is larger than the MLP ratio (1.16), which fits attention gradients
   being closer to low-rank. "The step length of an exactly orthogonal update" is right.
6. **Muon on attention only.** Yes. Report it as lowering the threshold by 0.22 doublings in 3 of 3
   seeds, consistent with the cipher result.
7. **Signum.** Agree on both points: "a third" (0.30 of 0.95), and the effective rank as an
   exception (the mean over seeds is 83 against AdamW's 85).
8. **FLOPs.** Use "2.2 to 6x". The 2.2 is width 512 at M* = 64 and is legitimate. The ratio falls
   with width because Newton-Schulz grows from 3% of Muon's FLOPs per step at width 64 to 20% at
   width 512, which may be worth a clause.
9. **Width exponent.** Give both (width^0.45 for AdamW, width^0.43 for Muon). The README now does.
10. **Speed or a different solution.** I agree with the speed reading. I found nothing in Run 6
    that it misses, and Run 6 supports it once the numbers are per seed (task 3 above). At matched
    training loss the gap is 0.09 to 0.17 doublings and the groups overlap. "No clock lines them
    up" was an over-reading of the figure. The one residual worth a sentence is from Run 3: Muon's
    best new-task error is slightly worse than AdamW's, by 0.05 to 0.17 doublings at 256 and 1,024
    tasks in 4 of 4 seeds. That fits memorisation starting while ICL is still improving, not a
    different end point. I've corrected the README and `WRITEUP_MECHANISM.md` accordingly.
11. **AI use.** (Akshaj to confirm the wording.) "We used Claude (Anthropic), through Claude Code,
    to write and debug the training and analysis code, launch and monitor runs, and draft and
    edit the text; all experimental designs, results and claims were checked by the authors."
