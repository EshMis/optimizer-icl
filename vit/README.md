# ViT study: does the optimizer change few-shot learning of never-seen classes?

This folder holds the figures of the report's vision-transformer part (Section 6 and Appendix G), the script
that draws them, and the numbers they are drawn from. The regression and cipher experiments are in the rest of
the repository. The code that trained and tested the ViTs, and the full write-up of this part, are at
https://github.com/Lukewangw/optimzerforicl.

## What was done

A ViT-S/16 (12 blocks of width 384, 21.9M weights; the big_vision plain-ViT recipe) was trained from scratch
to classify 344 long-tailed Objects365 classes from 1.2 million cut-out images, for 90 epochs (107,859 steps of
1,024 images), with AdamW at 1e-3, Muon at 3e-3 and SGD at 1.0, five paired seeds each. Within a seed every
optimizer starts from the same weights and sees the same images in the same order. In a Muon run, Muon trains
the 72 matrices inside the blocks and the matrix of the last hidden layer; AdamW trains the rest.

The dog class and 20 other classes were held out of training. After training the model is frozen and given 14
five-shot tests on classes it was never trained to tell apart (dog breeds, wolves, foxes and kin, cat breeds, the cat
family, bird species, ImageNet classes, the held-out Objects365 classes): five labeled images per class, then a
new image, which goes to the class with the nearest mean feature vector. No weights change. Features are read
at the encoder output (mean over patches after block 12) and after the last hidden layer (a linear map and a
tanh, which is what the classifier reads), either as they are (plain) or whitened (equalized).

Control runs locate the difference in the model: a model built without the last hidden layer (five seeds each
under AdamW and Muon), a 2x2 at learning rate 1e-3 of who trains the 12 blocks and who trains the last hidden
layer's matrix (three seeds per cell), and single runs with Muon on one kind of matrix only or with a change of
optimizer after 10% of training. 48 training runs in all, including the learning-rate sweeps: about 630 A100
GPU-hours of training by the runs' own logs, about 690 with the few-shot tests and read-outs by the cluster's
accounting.

## Results in brief

Accuracy in %, means over five seeds; differences are seed by seed with 95% Student-t intervals. The full table
is [numbers.md](numbers.md), written by the figure script.

| Measure | AdamW 1e-3 | Muon 3e-3 | SGD 1.0 | Muon − AdamW | SGD − AdamW |
|---|---|---|---|---|---|
| Trained classes, validation top-1 | 71.44 | 73.62 | 69.61 | +2.17 ± 0.38 | −1.83 ± 0.65 |
| Rarest fifth of trained classes | 34.89 | 42.43 | 30.82 | +7.54 ± 1.70 | −4.07 ± 2.23 |
| Never-seen, encoder output, plain | 46.73 | 46.89 | 45.91 | +0.16 ± 0.59 | −0.82 ± 0.48 |
| Never-seen, encoder output, equalized | 47.42 | 49.03 | 46.76 | +1.61 ± 0.52 | −0.66 ± 0.75 |
| Never-seen, last hidden layer, plain | 44.90 | 46.42 | 45.52 | +1.52 ± 0.58 | +0.62 ± 0.41 |
| Never-seen, last hidden layer, equalized | 44.51 | 48.21 | 44.22 | +3.70 ± 0.48 | −0.29 ± 0.72 |

1. **Half or more of Muon's lead on never-seen classes is made in one layer.** Crossing the last hidden layer
   costs AdamW 1.83 (plain) and 2.91 (equalized) points and Muon 0.47 and 0.82. The layer costs AdamW more by
   1.37 ± 0.15 and 2.09 ± 0.47 points, with the same sign in five of five seeds. An exact two-sided
   permutation test over every split of the ten runs' values into two groups of five gives p = 0.008, the
   smallest it can give (2 of 252 splits). That is 90% (plain) and 56% (equalized) of Muon's lead where the classifier
   reads; the rest is already there at the encoder output.
2. **Under AdamW that layer saturates in the first 0.5% of training.** 97.6% of its units are pinned by the
   tanh, the stable rank of its matrix falls from 98 to 10, and few-shot accuracy read there falls below the
   untrained model's (16.3% against 19.2%) in five of five AdamW seeds, in none of the Muon or SGD seeds.
3. **Which matrices Muon has to train depends on the measure** (2x2 at learning rate 1e-3, three seeds per
   cell). On trained classes the blocks carry the gain (+1.70 ± 0.18; the last matrix +0.29 ± 0.28). On
   never-seen classes at the last hidden layer the layer's own matrix has the clear effect (+0.82 ± 0.23 plain,
   +1.68 ± 0.52 equalized); the blocks' effect is not established (+0.57 ± 1.01, +0.88 ± 1.00).
4. **In a model built without that layer Muon's lead is small.** +0.70 ± 0.58 (plain) and +0.90 ± 0.61
   (equalized), ahead in every seed.
5. **SGD does not settle whether few-shot accuracy follows accuracy on trained classes.** It is 1.8 points
   below AdamW on trained classes; on never-seen classes it is ahead or behind depending on the read-out.

Limits: one model, one dataset, and a few-shot test on frozen features, which is not in-context learning
inside the transformer. The 2x2 has three seeds per cell; the runs with Muon on one kind of matrix only and the
optimizer swaps are one run each.
Why the last hidden layer suffers under AdamW when the blocks do not is not explained.

## Figures

| File in `figs/` (.png and .pdf) | Report | What it shows |
|---|---|---|
| `vit_read_points` | Figure 5 | Never-seen classes at the end of training, seed by seed, at the encoder output, at the last hidden layer and in the model built without that layer; plain and equalized |
| `vit_training` | Figure 6 | The same test at the 17 checkpoints, with the share of saturated units and the stable rank of the last hidden layer's matrix |
| `vit_tests` | Figure G1 | Muon − AdamW for each of the 14 tests, at both read points, in both readings |
| `vit_depth` | Figure G2 | Muon − AdamW and SGD − AdamW read after every layer of the model |
| `vit_controls` | Figure G3 | The 2x2 at learning rate 1e-3: what Muon on the blocks adds and what Muon on the last matrix adds |
| `vit_updates` | Figure G4 | Share of each weight update in its strongest singular direction, for attention and MLP matrices |
| `vit_rare_classes` | Figure G5 | Trained-class accuracy by class frequency: Muon − AdamW and SGD − AdamW per fifth |

## Regenerating them

```bash
python vit/make_figs.py            # writes vit/figs/*.png, *.pdf and vit/numbers.md
```

It needs only `numpy` and `matplotlib` and reads `vit/data/vit_page_data.json`. Every plotted value and every
number in `numbers.md` comes from that file; none is typed into the script. Colors and plot style are those of
`scripts/writeup_figs.py`.

## What is here and what is not

- **Here:** the figures, `make_figs.py`, `numbers.md`, and `data/vit_page_data.json`: per-seed end-of-training
  values, means and seed ranges at the 17 checkpoints, and the per-test, per-layer and control-run differences
  with their intervals. `extract_data.py` records how the data file was taken from the study's results page.
- **Elsewhere:** the training, evaluation and analysis code of the ViT study and its write-up, at
  https://github.com/Lukewangw/optimzerforicl. The data file was computed from the per-run read-outs by the
  analysis scripts there.
- **Not public:** the per-run read-outs (156 MB), the model checkpoints and the images.
