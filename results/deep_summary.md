# CNN-LSTM — blocked 5-fold CV on the train portion

Produced by Task 10 on an RTX 5090 (torch 2.11.0+cu128, sm_120). Commands:

```
python -m emg_pipeline.train_deep --subject harshith --mode blocked --seeds 5
python -m emg_pipeline.train_deep --subject omar     --mode blocked --seeds 5
```

**No `--final-test` was run.** `results/` contains no `*_TEST.json`. Every
number is cross-validation on the 80 % train portion; `folds()` is handed the
per-row `split` column and raises if a sealed trial reaches it.

Each configuration trains `seeds x 5 folds` independent models. Mean and sd are
over all of those runs, so the CNN-LSTM sd mixes fold-to-fold and seed-to-seed
variation, while the classical sd in `classical_summary.md` is over 5 folds
only. The deep sd is the wider quantity by construction; do not read the two
columns as directly comparable spreads.

---

## Headline: CNN-LSTM vs the best classical model

| subject | model | acc % | macro-F1 | precision | recall | s |
|---|---|---:|---:|---:|---:|---:|
| Harshith | **CNN-LSTM (5 seeds x 5 folds)** | **75.5 ± 4.7** | 0.738 | 0.755 | 0.755 | 152 |
| Harshith | riemann + LDA(9)→SVM (best of Task 8) | 74.4 ± 3.5 | 0.742 | 0.759 | 0.745 | 2 |
| Omar | CNN-LSTM (5 seeds x 5 folds) | 89.4 ± 6.1 | 0.893 | 0.904 | 0.895 | 86 |
| Omar | **riemann + LDA(9)→SVM (best of Task 8)** | **90.0 ± 4.9** | 0.899 | 0.908 | 0.900 | 1 |

**The deep model is not clearly better.** On Harshith it leads by 1.1 points,
on Omar it trails by 0.6, and both gaps are far inside the run-to-run spread —
Harshith's own 3-seed and 5-seed CNN-LSTM runs differ by 1.4 points from the
seed count alone (76.9 vs 75.5). What it does cost is time: 152 s against 2 s
for the Riemannian pipeline, a factor of 76, for no reliable accuracy.

Per-fold wall clock, 5 seeds each:

| subject | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | total |
|---|---:|---:|---:|---:|---:|---:|
| Harshith | 37 s | 31 s | 27 s | 27 s | 29 s | 152 s |
| Omar | 20 s | 14 s | 15 s | 18 s | 18 s | 86 s |

Fold 0 is the slowest on both subjects because it absorbs CUDA context and
cuDNN autotune; the per-seed times inside it fall from 11 s to 5-7 s.

## Ablation — Harshith, 3 seeds each

Every row differs from the baseline in exactly one thing. The baseline is the
unmodified configuration re-run at 3 seeds, not the 5-seed headline, so the
seed count is not confounded with the change under test.

| # | configuration | acc % | Δ vs baseline | macro-F1 | s |
|---|---|---:|---:|---:|---:|
| — | baseline: augment on, pool=mean, epoch [0.0, 1.5] | 76.9 ± 3.8 | — | 0.753 | 95 |
| 1 | no augmentation | 75.4 ± 5.3 | -1.5 | 0.743 | 82 |
| 2 | pool='last' | 68.8 ± 7.1 | -8.1 | 0.671 | 106 |
| 3 | pool='attn' | 76.6 ± 4.2 | -0.3 | 0.751 | 100 |
| 4 | epoch window [0.2, 1.2] (250 samples) | 77.0 ± 4.8 | +0.1 | 0.760 | 92 |

Reading the rows:

1. **Augmentation buys 1.5 points** and, more visibly, steadies the model:
   sd 5.3 without it against 3.8 with. Small effect, right sign, worth
   keeping — but on 794
   training trials it is not the thing standing between this model and a
   better one.
2. **`pool='last'` is the one change that clearly hurts: -8.1 points**, with the
   widest spread of any row (sd 7.1). Collapsing 93 time steps to the two
   endpoint states throws away most of what the BiLSTM computed. Note this is
   the *fair* version of last-pooling — `h_n` from both directions, not
   `seq[:, -1]` (see docs/BATCH_QUESTIONS.md Q9.1) — so the deficit is real,
   not an artefact of a crippled variant.
3. **`pool='attn'` changes nothing: -0.3 points** on 129 extra parameters. A
   learned softmax over time lands within noise of a flat average, which says
   the discriminative signal is spread across the window rather than
   concentrated in a moment the attention could find.
4. **Cutting the epoch to the burst window costs nothing: +0.1 points** on
   a third fewer samples and the same 994 trials. The first 200 ms and last
   300 ms of the epoch carry no information the model was using. Worth
   remembering for the fusion model, where sequence length is the expensive
   axis — but not worth changing `C.EPOCH` over on a 0.1-point difference.

Nothing here beats the baseline by more than its own sd. The honest summary is
that **the CNN-LSTM's architecture choices are not what limits it** — the
dataset is.

## Total GPU time

713 s (11.9 min) across all seven runs: 152 s + 86 s for the two
headline runs, 474 s for the five ablation runs. Well inside the
2-hour budget. Building `cache_burst/` for ablation 4 is CPU work and not
counted.

`config.py` `EPOCH` is back to `(0.0, 1.5)`; it was modified only for the
single `build_cache` call that produced `cache_burst/`, and `git diff` on
config.py is empty.

## The caveat that outranks everything above

`docs/DATA_AUDIT.md` and `results/classical_summary.md`: every digit is its own
recording session, and per-channel DC offsets alone identify the session with
**100 %** accuracy. A rest window with no cue in it still scores 37.2 %. So
every number in this file sits on top of a session-identity floor, and none of
them is a silent-speech decoding accuracy. Swapping a Riemannian tangent space
for a CNN-LSTM does not touch that; only interleaved recordings will.
