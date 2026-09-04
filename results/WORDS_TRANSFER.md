# Digit-pretrained vs from-scratch CNN-LSTM on the word data

Rendered by `scripts/words_transfer_report.py` from `results/WORDS_TRANSFER.json`
(450 training runs, already complete — nothing was retrained to produce this).

## 1. What was compared

Three arms of the same `cnn_lstm.CNNLSTM`, on identical folds, identical seeds and
identical augmentation, so every comparison is **paired**:

| arm | `Branch` initialised from | trains | idea |
|---|---|---|---|
| `scratch` | random | everything | what `train_deep.py` does today |
| `finetune` | digit checkpoint | everything | pretrained, then adapted |
| `frozen` | digit checkpoint | head only | digit features used as-is |

The classification head is reinitialised in **every** arm — digit class identities
carry no meaning for words, so transferring `head.*` would transfer noise. In the
`frozen` arm the `Branch` is kept in `eval()` during training, so its BatchNorm running
statistics stay at their digit values and its dropout is off; it was verified
bit-identical after a real optimiser step. `frozen` trains 8 906 of the 100 266
parameters, so part of its deficit below is capacity, not transfer quality.

**Protocol.** Blocked 5-fold CV on the TRAIN portion only, 5 seeds per
fold, up to 100 epochs with early stopping on validation macro-F1
(patience 20), AdamW + cosine + label smoothing, device `cuda`. Validation
is the last 15 % in time of each session in the training fold. `Normalizer` is fit on
the training rows of each fold alone. Every arm went through
`dataset.folds(..., split=)`, so the sealed word split took no part; `--final-test` was
never invoked.

**Pretraining source.** `results/cnn_lstm_harshith.pt`, trained on Harshith **digit**
trials only. No word trial contributed to it. For `harshith_words` this is transfer
across task; for `b_words` it is transfer across task **and** subject.

## 2. Read this first — what these numbers are not

Every word session in this dataset contains exactly one word, so "which word" and
"which session" are the same question. The confound control in `results/WORDS_PILOT.md`
measured the size of that: the raw electrode DC offset alone — a quantity containing no
muscle activity whatsoever — identifies the word **98.0 %** of the time for Harshith and
**98.3 %** for B.

**All three arms sit on that same confound.** Every accuracy in this report is inflated
by session identity, and none of them may be quoted as word-decoding performance —
not the scratch baseline, not the pretrained one. What survives the confound is the
**difference between arms**: the three arms see exactly the same trials in exactly the
same folds, so the session fingerprint is equally available to all of them and cancels
in the comparison. Only the between-arm deltas below are interpretable, and even they
carry one caveat — a pretrained filter bank could in principle make it *easier* to lock
onto the session fingerprint rather than onto articulation, which this design cannot
separate. The test that settles it is interleaved recordings.

## 3. Three-arm comparison

Accuracy %, mean ± sd over seeds × folds. Chance is 10.0 % (10 words).

### Harshith — `harshith_words`

| train data | trials/fold | `scratch` | `finetune` | `frozen` |
|---|---|---|---|---|
| 25 % | 107 | 33.3 ± 9.7 | 41.7 ± 8.0 | 25.2 ± 5.0 |
| 50 % | 203 | 55.3 ± 6.7 | 57.8 ± 10.3 | 29.4 ± 4.5 |
| 100 % | 395 | 69.5 ± 8.6 | 72.8 ± 6.4 | 36.5 ± 3.8 |

Macro-F1 over the same runs:

| train data | `scratch` | `finetune` | `frozen` |
|---|---|---|---|
| 25 % | 0.282 ± 0.112 | 0.376 ± 0.086 | 0.217 ± 0.058 |
| 50 % | 0.518 ± 0.074 | 0.555 ± 0.108 | 0.272 ± 0.049 |
| 100 % | 0.674 ± 0.096 | 0.709 ± 0.076 | 0.348 ± 0.044 |

### B — `b_words`

| train data | trials/fold | `scratch` | `finetune` | `frozen` |
|---|---|---|---|---|
| 25 % | 133 | 42.8 ± 7.2 | 48.0 ± 4.5 | 37.8 ± 6.3 |
| 50 % | 265 | 57.8 ± 7.4 | 62.6 ± 5.6 | 48.7 ± 4.1 |
| 100 % | 521 | 77.9 ± 4.2 | 78.8 ± 4.5 | 53.4 ± 3.6 |

Macro-F1 over the same runs:

| train data | `scratch` | `finetune` | `frozen` |
|---|---|---|---|
| 25 % | 0.382 ± 0.079 | 0.448 ± 0.054 | 0.336 ± 0.074 |
| 50 % | 0.553 ± 0.084 | 0.612 ± 0.061 | 0.461 ± 0.045 |
| 100 % | 0.775 ± 0.045 | 0.784 ± 0.048 | 0.520 ± 0.033 |

## 4. Paired comparison against the scratch baseline

Each pretrained run is matched to the scratch run on the **same fold and the same
seed**, and the difference is taken within that pair. `delta` is the mean paired
difference in accuracy points; `sd` is the spread of those per-pair differences — the
honest measure of how consistent the effect is. `wins` counts pairs where the arm beat
scratch. `p` is a two-sided paired t-test.

### Harshith

| comparison | train data | delta (pts) | sd of pair deltas | wins | t | p |
|---|---|---|---|---|---|---|
| `finetune` vs `scratch` | 25 % | **+8.4** | 10.4 | 19/25 | +4.00 | **0.000522** |
| `finetune` vs `scratch` | 50 % | +2.5 | 14.3 | 15/25 | +0.86 | 0.4 |
| `finetune` vs `scratch` | 100 % | +3.3 | 8.5 | 17/25 | +1.94 | 0.0645 |
| `frozen` vs `scratch` | 25 % | **-8.1** | 9.3 | 5/25 | -4.37 | **0.000204** |
| `frozen` vs `scratch` | 50 % | **-25.9** | 8.5 | 0/25 | -15.25 | **7.56e-14** |
| `frozen` vs `scratch` | 100 % | **-33.1** | 8.9 | 0/25 | -18.58 | **9.41e-16** |

### B

| comparison | train data | delta (pts) | sd of pair deltas | wins | t | p |
|---|---|---|---|---|---|---|
| `finetune` vs `scratch` | 25 % | **+5.2** | 8.4 | 20/25 | +3.10 | **0.00485** |
| `finetune` vs `scratch` | 50 % | **+4.8** | 6.8 | 19/25 | +3.53 | **0.00169** |
| `finetune` vs `scratch` | 100 % | +0.8 | 5.1 | 15/25 | +0.82 | 0.419 |
| `frozen` vs `scratch` | 25 % | **-5.0** | 10.6 | 8/25 | -2.35 | **0.0274** |
| `frozen` vs `scratch` | 50 % | **-9.1** | 8.5 | 4/25 | -5.34 | **1.76e-05** |
| `frozen` vs `scratch` | 100 % | **-24.6** | 4.1 | 0/25 | -29.86 | **1.72e-20** |

Bold marks p < 0.05. Note how large the pair-delta sd is relative to the mean: the
effect is a shift in a noisy distribution, not a clean separation, which is why the
`wins` column matters as much as the mean.

## 5. The data-fraction curve

This is where the result lives. Accuracy against the amount of word training data:

**Harshith**

```
  data  arm          acc
   25%  scratch    33.3%  ████
   25%  finetune   41.7%  █████████
   25%  frozen     25.2%  █

   50%  scratch    55.3%  ████████████████
   50%  finetune   57.8%  █████████████████
   50%  frozen     29.4%  ██

  100%  scratch    69.5%  ███████████████████████
  100%  finetune   72.8%  █████████████████████████
  100%  frozen     36.5%  ██████

```
**B**

```
  data  arm          acc
   25%  scratch    42.8%  █████████
   25%  finetune   48.0%  ████████████
   25%  frozen     37.8%  ███████

   50%  scratch    57.8%  █████████████████
   50%  finetune   62.6%  ████████████████████
   50%  frozen     48.7%  ████████████

  100%  scratch    77.9%  ████████████████████████████
  100%  finetune   78.8%  ████████████████████████████
  100%  frozen     53.4%  ███████████████

```

**Pretraining buys the most when word data is scarcest, and the advantage decays as
data accumulates.** The paired deltas trace it directly:

| train data | Harshith | B |
|---|---|---|
| 25 % | **+8.4 pts** (p=0.00052) | **+5.2 pts** (p=0.0048) |
| 50 % | +2.5 pts (p=0.4) | **+4.8 pts** (p=0.0017) |
| 100 % | +3.3 pts (p=0.064) | +0.8 pts (p=0.42) |

That is the classic transfer-learning shape: the pretrained filter bank is a head start
the model stops needing once it has enough of its own data. At full data the gain is
+3.3 pts (Harshith, p = 0.064) and +0.8 pts (B, p = 0.42) — neither significant.

Two further readings:

- **It transfers across subjects, not just across tasks.** B's arms were initialised
  from *Harshith's* digit checkpoint — different task and different person — and still
  gained +5.2 and +4.8 pts at the 25 % and 50 % points, both significant. Whatever the
  conv stack learned about facial EMG is not specific to one person's digits.
- **Frozen digit features are not enough.** `frozen` loses to `scratch` at every
  fraction for both subjects, by up to 33 points, and wins 0/25 pairs at full data. The
  backbone has to adapt; digit features alone do not encode words. Some of that gap is
  the 11× smaller trainable parameter count, so read it as "insufficient", not as a
  clean measure of feature quality.

## 6. Summary

Initialising the CNN-LSTM from a digit-trained `Branch` gives a real but shrinking
advantage on the word task: about
+8.4 points for Harshith and
+5.2 points for B at a quarter of the
training data, falling to nothing by the time the full set is available. Using the digit
features frozen is clearly worse than training from scratch. Because all three arms
share the one-word-per-session confound in equal measure, these between-arm differences
are the only quantities in this report that mean anything; the absolute accuracies are
not word-decoding performance and should not be quoted as such. The finding worth
carrying forward is the low-data gain, and it needs re-testing on interleaved
recordings before it can be trusted.

---

*Source run:* `python scripts/words_transfer.py --seeds 5 --fracs 0.25 0.5 1.0`  
*This report:* `python scripts/words_transfer_report.py` (reads the JSON, retrains nothing)