# ViT study: notes for v2

These notes answer the v2 task list for the ViT part (Section 6 and Appendix G). They give ready-to-paste
LaTeX where the list asks for text. All numbers come from runs already made; no new training was done for v2.
Every number here is in [REPORT.md](REPORT.md), in the tables under [icl/results/](icl/results/) or
in [data/vit_page_data.json](data/vit_page_data.json), so the paper and the repository agree.

## Tasks 1 to 3: in this branch

1. **Code.** The package that trained and tested the ViTs is now in [`vit/icl/`](icl/), with its 113
   tests, and the write-up is in [`vit/REPORT.md`](REPORT.md). The root README and `vit/README.md` point
   to them, not to the old repository. Run the tests from inside `vit/`: `cd vit && python -m pytest icl/tests`.
2. **Versions.** [`vit/requirements.txt`](requirements.txt) gives the torch the runs used (2.14.0, which
   records itself in every run, and has `torch.optim.Muon`), numpy, matplotlib, Pillow, pyarrow, scipy and
   pytest.
3. **`test_flops.py`.** The analytic count was right; the reference count was short. On a CPU,
   `F.scaled_dot_product_attention` runs a fused kernel that torch's `FlopCounterMode` does not count. The
   294,912 FLOPs that were missing are the two attention products of the test model (98,304 per image)
   for its three test images. That this also equals one image's patch-embedding term is a coincidence.
   The test now counts under `sdpa_kernel(SDPBackend.MATH)`, and the training count is exactly twice the
   analytic one. All 113 tests pass.

## Task 4: material for Section 6

### Whitening ("equalized"; R2, R3, R7)

Each feature reading is fixed before any round starts. Let μ and Σ = V diag(λ) Vᵀ be the mean and
covariance of a layer's features on the validation images of the trained classes. These are 11,529
images of 339 classes, the same set for every test, round and run. The support images of a round are
not used. A feature x becomes:

- plain: (x − μ) / ‖x − μ‖
- equalized: z / ‖z‖, where z = V diag(λ + ε)^(−1/2) Vᵀ (x − μ) and ε = 10⁻³ · mean(λ)

A query goes to the class whose five prepared support features have the nearest mean, by Euclidean
distance.

The only regularizer is ε. It keeps directions the trained classes hardly use from being blown up, and
the result barely depends on it. On seeds 0 to 2, Muon's lead at the last hidden layer is +3.56, +3.60
and +3.45 points for ε = 10⁻⁴, 10⁻³ and 10⁻² times the mean eigenvalue. At the encoder output it is
+1.37, +1.36 and +1.27 points. The plain reading is the "CL2N" normalization of SimpleShot (Wang et al.,
2019, arXiv:1911.04623).

```latex
\paragraph{Reading the features.} We read features in two ways. The \emph{plain} reading centres a
feature $x$ and scales it to unit length, $(x-\mu)/\lVert x-\mu\rVert$. The \emph{equalized} reading
first whitens it: with $\Sigma = V\,\mathrm{diag}(\lambda)\,V^\top$, it uses $z/\lVert z\rVert$, where
$z = V\,\mathrm{diag}(\lambda+\epsilon)^{-1/2}V^\top(x-\mu)$. The mean $\mu$ and covariance $\Sigma$ are
those of the same layer's features on the validation images of the trained classes (11{,}529 images).
This set is the same for every test, round and run; the labelled examples of a round are not used.
The regularizer $\epsilon = 10^{-3}\cdot\overline{\lambda}$ stops directions that the trained classes
hardly use from being blown up. Changing it tenfold either way moves Muon's lead by at most
0.15 points (three seeds). Whitening makes every direction of the feature space count equally, so it shows
information that is present but faint.
```

### The 14 tests

```latex
\paragraph{Never-seen classes.} Objects365's \textit{Dog} class and 20 other classes are held out of
training entirely. The 20 are drawn at random from the classes with at least 1{,}000 boxes of 64 pixels
or more. The model never sees a cut-out labelled with any of them. Photos that contain a dog give no
cut-outs of other classes, so dogs are kept out of the training images. The 20 other held-out classes
can still appear in the background of other cut-outs. Cats, birds and many ImageNet objects appear in
training only as coarse Objects365 classes (\textit{Cat}, \textit{Parrot}, \textit{Goose}, \ldots),
never by breed or species. The 14 tests therefore ask for distinctions the model was never trained to
make. All tests but the last use ImageNet-1k validation images, 35 per class. The tests are: dog breeds
(5, 20 and all 118 at a time), wolves, foxes and their kin (5 and all 12), domestic cats (all 5), the
cat family (5 and all 13), birds (5, 20 and all 59 species), any ImageNet class (5 and 20 at a time),
and the 20 held-out Objects365 classes (all at once, 300 cut-outs each). Each test has 1{,}000 rounds. In each round the frozen model gets five labelled images per class
and 15 query images per class. A query is assigned to the class whose examples have the nearest mean
feature. No weight changes, so a test measures only what the features already separate. The tests
overlap (dog breeds appear at three sizes), so ``13 of 14 tests'' is not 13 independent results.
```

### The plain result next to the equalized one: is it "one tanh layer"?

Short answer: the largest part of the gap is made at that layer, and we should say so. But the layer
does not create a Muon advantage. It costs AdamW more than it costs Muon, and a smaller, clear lead
already exists before it.

Muon minus AdamW in never-seen accuracy, by read point (five paired seeds, ± 95% t-interval). The
two accuracies after each difference are AdamW's and Muon's.

| Read after | Plain | Equalized |
|---|---|---|
| block 1 | −0.69 ± 0.22 | −1.14 ± 0.24 |
| blocks 2 to 10 | between −1.00 and −0.02 | between −0.76 and +0.39 |
| block 11 | +0.99 ± 0.89 | +0.79 ± 0.62 |
| block 12 | −0.99 ± 1.37 | +1.26 ± 0.56 |
| encoder output (mean over patches) | +0.16 ± 0.59 (46.73, 46.89) | **+1.61 ± 0.52** (47.42, 49.04) |
| last hidden layer, before the tanh | +1.12 ± 0.56 (43.91, 45.03) | +1.11 ± 0.43 (47.67, 48.79) |
| last hidden layer, after the tanh | +1.52 ± 0.58 (44.90, 46.42) | +3.70 ± 0.48 (44.51, 48.22) |

What the depth figure (Fig. G2) shows before the head:

- **Plain reading: nothing.** Muon trails AdamW slightly through most blocks. At the encoder output it
  is level (+0.16 ± 0.59).
- **Equalized reading: a lead that starts in the last two blocks.** It is +0.79 ± 0.62 after block 11,
  +1.26 ± 0.56 after block 12 and +1.61 ± 0.52 at the encoder output.
- **The encoder output, equalized, is the best reading for both optimizers.** AdamW scores 47.42 and
  Muon 49.04, higher than at the last hidden layer. So the fairest single comparison is this one, a
  lead of 1.6 points made inside the blocks.
- **The tanh widens the gap by hurting AdamW.** From just before the tanh to just after it, AdamW loses
  3.2 points (47.67 to 44.51, equalized) and Muon loses 0.6 (48.79 to 48.22). Under AdamW, 97.6% of
  that layer's units are saturated after the first 0.5% of training (Fig. 6). That is the rank
  collapse of Sections 4 and 5, in a real model.
- **Controls point the same way.**
  - Muon on that one matrix only, with AdamW on all blocks (three seeds), gains +0.74 ± 0.35 (plain)
    and +1.65 ± 0.59 (equalized). That is half to two thirds of what Muon on the whole model gains at
    the same learning rate.
  - Removing the layer helps AdamW by +3.05 ± 0.38 (plain) and +3.78 ± 0.42 (equalized). Muon's lead
    then shrinks to +0.70 ± 0.58 and +0.90 ± 0.61, still ahead in every seed.
  - On trained classes the gain is made by the blocks, not the layer: +1.70 ± 0.18 against
    +0.29 ± 0.28 (2x2, three seeds).

Suggested answer, in the paper's voice:

```latex
Reviewers asked whether the ViT result rests on one tanh layer. Most of the gap at the last hidden
layer is made there, but not because the layer helps Muon. Under AdamW, 98\% of its units saturate in
the first 0.5\% of training, and passing through the tanh costs AdamW 3.2 points of never-seen
accuracy against 0.6 for Muon (equalized reading). A smaller lead exists before the head: at the
encoder output Muon is ahead by $0.16\pm0.59$ points in the plain reading (level) and by
$1.61\pm0.52$ in the equalized one. That is the best reading point for both optimizers. Across depth
(Fig.~\ref{fig:vit-depth}), the equalized lead appears in the last two blocks ($+0.79\pm0.62$ after
block 11, $+1.26\pm0.56$ after block 12); in the plain reading no block puts Muon ahead. Training only
that layer's matrix with Muon, and every block with AdamW, recovers half to two thirds of Muon's gain
at the layer. Muon's advantage is thus largest where AdamW's updates collapse in rank, as in
Sections 4 and 5, and the 3.7-point figure should be read as an upper end, with 1.6 points at the
encoder output as the lead that does not depend on the head.
```

### G.6 in Section 6 (corrected draft)

Corrections to the draft:

- **Seed.** The three ViTs are the seed-0 runs (AdamW 1e-3, Muon 3e-3, SGD 1.0). Each sequence model
  has five seeds.
- **Learning rate.** The draft's numbers use the sequence model's learning rate chosen on the held-out
  Objects365 classes, which is a test set; the paper should say so.
  - If the rate is chosen on the trained classes instead, the dog accuracies are 45.7 to 48.0% (AdamW
    ViT), 49.4 to 50.6% (Muon ViT) and 48.0 to 49.9% (SGD ViT).
  - The Muon ViT is still ahead of AdamW's, but it then overlaps with SGD's.
- **The learned rule is worse than the fixed one.** On the same three ViTs, nearest class mean scores
  51.7, 56.3 and 54.8% on dog breeds. The learned rule is below it in every pairing. This must be in
  the text, or the paragraph reads as if in-context learning did better.
- **The ± in [cross.md](icl/results/seq-cross/cross.md) is a standard deviation** over the sequence
  model's five seeds, not a 95% interval.
- **"Nothing about a class can be stored" is too strong.** Only the class-to-label mapping is redrawn,
  so the weights cannot store which label a class has. They can still store what distinguishes the
  trained classes.
- **Read point.** The features are read at the last hidden layer.

```latex
As a check closer to in-context learning, we trained a small transformer (four blocks, width 256) to
read five labelled examples of each of five classes, given as frozen ViT features from the last
hidden layer, and to name the label of a new image. Which label a class gets is redrawn for every
sequence, so the weights cannot store a class's label and the answer has to come from the examples.
It is trained on the ViT's trained classes and tested on dog breeds. We used one ViT per optimizer
(seed 0) and trained the small transformer with AdamW, Muon and SGD, five seeds each. Its learning
rate was chosen on the held-out Objects365 classes. On five-way dog breeds it reached 51.6--53.4\%
with the Muon ViT's features, against 48.0--49.1\% with AdamW's and 48.0--49.9\% with SGD's. The
optimizer of the small transformer moved accuracy by at most two points. The learned rule did not beat
the fixed nearest-mean rule on the same features (51.7, 56.3 and 54.8\%), so it is not a better
reader of these features, only a different one. With one ViT per optimizer this is a hint, not a
result: here, how the encoder was trained matters more than how the in-context learner was.
```

### G.5 as an appendix paragraph

The "share in the strongest direction" is σ₁² / ‖ΔW‖²_F of a matrix's change ΔW between two
neighbouring checkpoints, which is one over its stable rank. The values are means over the 12 blocks'
matrices and over seeds. The first stretch, 0 to 0.5% of training, is about 540 steps.

| Share in the strongest direction (%) | first 0.5% (attention / MLP) | last 10% (attention / MLP) |
|---|---|---|
| AdamW 1e-3 | 58.5 / 57.3 | 4.0 / 3.5 |
| SGD 1.0 | 19.7 / 19.8 | 4.5 / 3.2 |
| Muon 1e-3 (AdamW's rate) | 4.5 / 3.2 | 1.2 / 0.8 |
| Muon 3e-3 | 2.7 / 2.1 | 1.2 / 0.7 |
| even spread over 384 directions | 0.26 | 0.26 |

```latex
\paragraph{How concentrated the updates are.} For each weight matrix we measured how much of its
change between two neighbouring checkpoints lies in its strongest singular direction,
$\sigma_1^2/\lVert\Delta W\rVert_F^2$, the inverse of the update's stable rank
(Fig.~\ref{fig:vit-updates}). In the first 0.5\% of training, an AdamW update puts 57\% of its size
into one direction in the MLP matrices and 58\% in the attention matrices. Under SGD the share is
about 20\%. Under Muon it is 3\% and 5\% at AdamW's learning rate and 2\% and 3\% at Muon's own. An
even spread over 384 directions would give 0.26\%. AdamW's updates spread out as training goes on but
stay three to five times more concentrated than Muon's to the end (3.5--4.0\% against 0.7--1.2\% in
the last 10\%). This is the low-rank update of Section 4, seen in a ViT trained on real images. The
same early stretch is when AdamW saturates the last hidden layer.
```

## Task 5: figures

- **Size.** All seven ViT figures are now drawn at their printed size, 5.5 in wide (the text width of a
  one-column page). Text is 7 to 8.5 pt with no overlaps; files are `figs/*.pdf` with embedded TrueType
  fonts. Include them at `width=\textwidth` (or `\linewidth` inside a full-width figure).
- **Two-column layout.** If the v2 template is two-column, use `figure*`. Shrinking a figure to one
  3.25 in column would bring the text down to about 4 to 5 pt.
- **Labels and `\ref`s.** Placing Fig. 7 in Section 6 and adding a `\ref` for every ViT figure happen
  in the LaTeX source. The labels used above are `fig:vit-depth` and `fig:vit-updates`; rename them to
  match.

## Answers to the questions

1. **G.6 seeds.** Seed 0 for all three ViTs. It was not repeated, and v2 adds no training, so the paper
   should say "one ViT per optimizer (seed 0)". Each sequence model has five seeds.
2. **Muon implementation.**
   - **Same iteration.** PyTorch's `torch.optim.Muon` uses the same Newton–Schulz iteration as
     `icl/optim.py`: coefficients (3.4445, −4.7750, 2.0315), five steps, momentum 0.95 with Nesterov.
   - **Different scale.**
     - Our ViT runs use `adjust_lr_fn="match_rms_adamw"`, recorded in every run. It scales the step
       by 0.2·√max(rows, cols), which puts Muon's learning rate on AdamW's scale.
     - PyTorch's default ("original") is √max(1, rows/cols), the same as `icl/optim.py`.
     - For the ViT's 384 × 384 attention matrices and its first MLP matrix (1536 × 384), the two
       scalings differ by a factor of about 3.9. For the second MLP matrix (384 × 1536) they differ
       by about 7.8.
     - So Muon learning rates are not comparable between the regression and ViT parts.
   - **One sentence for Methods:** "The ViT runs use PyTorch's \texttt{torch.optim.Muon} (same
     Newton–Schulz iteration) with the update scaled by $0.2\sqrt{\max(m,n)}$ to match AdamW's update
     RMS, rather than $\sqrt{\max(1,m/n)}$."
3. **Learning-rate choice.** Each rate is the one with the best validation top-1 on the trained
   classes, in a one-seed sweep (seed 0), at the last checkpoint every run of that sweep reached.
   Few-shot accuracy played no part. This is now written in REPORT.md (G.1) and in `icl/summary.py`
   (`best_runs`). One caveat for the text: SGD's best rate, 1.0, was also the highest tried.
4. **Error bars.** Not in every caption, because the figures differ:

   | Item | What its error marks are |
   |---|---|
   | Table 2, Figs. 5, G1, G2, G5 | 95% Student-t intervals over five paired seeds (4 degrees of freedom) |
   | Fig. 6 | the band is the range over the five seeds, not an interval |
   | Fig. G3 (2x2) | 95% intervals over three paired seeds |
   | Fig. G4 | means only, no bars (five seeds; three for Muon at 1e-3) |
   | G.6 numbers | ± is a standard deviation over the sequence model's five seeds |

5. **Compute.** Two numbers, depending on what the appendix counts:
   - The 48 training runs, sweeps included, took about **630** A100 GPU-hours by the runs' own logs.
   - Everything took about **690**, by the cluster's job accounting, which also counts the few-shot
     tests and read-outs.
   - Wording for the appendix: "about 690 A100 GPU-hours in all, about 630 of them for the 48
     training runs".
