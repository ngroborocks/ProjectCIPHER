# Classical sweep — blocked 5-fold CV on the train portion

Produced by Task 8. Commands, run exactly once each:

```
python -m emg_pipeline.train_classical --subject harshith --mode blocked --perm 200        --features hudgins hudgins+ar bandpower envelope riemann
python -m emg_pipeline.train_classical --subject omar     --mode blocked --perm 200        --features hudgins hudgins+ar bandpower envelope riemann
python -m emg_pipeline.confound harshith
python -m emg_pipeline.confound omar
```

`--features` is spelled out only to add `envelope`, the set Task 7 registered;
the other four are the script's defaults. Nothing was tuned: every model is the
stock definition in `classical.py`, and `svm_linear` / `svm_rbf` use the
`GridSearchCV` grid that was already there, fitted inside each training fold.

**The sealed test split was not touched.** No `--final-test` was run, and
`results/` contains no `*_TEST.json`. `folds()` is handed the per-row `split`
column, so a sealed trial reaching cross-validation would raise rather than
leak. Every number below is CV on the 80 % train portion.

Raw per-cell output: `results/classical_harshith_blocked.json`,
`results/classical_omar_blocked.json`. `s` is wall-clock for all five folds of
that cell (0 = under half a second), on the machine that ran the sweep; it
measures the model, not the feature extraction, which is shared across the
column.

---

## Harshith — 10 classes, 794 train trials, chance 10.0 %

| feature | model | acc % | f1 | precision | recall | s |
|---|---|---:|---:|---:|---:|---:|
| hudgins | lda | 61.0 ± 9.4 | 0.601 | 0.639 | 0.610 | 0 |
| hudgins | lda9+svm | 66.4 ± 8.6 | 0.655 | 0.672 | 0.665 | 0 |
| hudgins | svm_linear | 58.3 ± 9.6 | 0.575 | 0.601 | 0.583 | 1 |
| hudgins | svm_rbf | 58.5 ± 7.2 | 0.578 | 0.598 | 0.585 | 2 |
| hudgins | rf | 58.5 ± 7.6 | 0.577 | 0.597 | 0.585 | 3 |
| hudgins | mlp | 51.0 ± 11.1 | 0.503 | 0.525 | 0.509 | 1 |
| hudgins | logreg | 63.9 ± 7.5 | 0.631 | 0.657 | 0.640 | 0 |
| hudgins | ensemble | 63.8 ± 8.1 | 0.632 | 0.663 | 0.638 | 3 |
| hudgins+ar | lda | 61.3 ± 6.1 | 0.609 | 0.640 | 0.613 | 0 |
| hudgins+ar | lda9+svm | 66.4 ± 5.8 | 0.657 | 0.672 | 0.665 | 0 |
| hudgins+ar | svm_linear | 56.3 ± 6.8 | 0.561 | 0.587 | 0.564 | 1 |
| hudgins+ar | svm_rbf | 59.3 ± 5.0 | 0.587 | 0.600 | 0.594 | 3 |
| hudgins+ar | rf | 58.8 ± 9.2 | 0.580 | 0.597 | 0.587 | 4 |
| hudgins+ar | mlp | 50.3 ± 4.9 | 0.495 | 0.508 | 0.502 | 1 |
| hudgins+ar | logreg | 62.1 ± 6.9 | 0.615 | 0.631 | 0.621 | 0 |
| hudgins+ar | ensemble | 61.1 ± 6.4 | 0.603 | 0.624 | 0.611 | 3 |
| bandpower | lda | 51.9 ± 4.8 | 0.512 | 0.525 | 0.519 | 0 |
| bandpower | lda9+svm | 52.9 ± 3.9 | 0.520 | 0.531 | 0.529 | 0 |
| bandpower | svm_linear | 53.2 ± 5.2 | 0.522 | 0.533 | 0.532 | 1 |
| bandpower | svm_rbf | 51.8 ± 6.7 | 0.512 | 0.524 | 0.518 | 2 |
| bandpower | rf | 50.7 ± 6.4 | 0.497 | 0.536 | 0.506 | 3 |
| bandpower | mlp | 50.5 ± 7.2 | 0.493 | 0.504 | 0.504 | 1 |
| bandpower | logreg | 51.0 ± 3.4 | 0.503 | 0.516 | 0.510 | 0 |
| bandpower | ensemble | 57.2 ± 6.8 | 0.566 | 0.584 | 0.572 | 2 |
| envelope | lda | 62.8 ± 8.3 | 0.631 | 0.667 | 0.627 | 0 |
| envelope | lda9+svm | 53.1 ± 5.7 | 0.527 | 0.540 | 0.530 | 0 |
| envelope | svm_linear | 64.5 ± 7.9 | 0.642 | 0.665 | 0.646 | 1 |
| envelope | svm_rbf | 72.1 ± 5.9 | 0.722 | 0.751 | 0.721 | 3 |
| envelope | rf | 65.1 ± 11.2 | 0.644 | 0.675 | 0.651 | 3 |
| envelope | mlp | 66.7 ± 7.2 | 0.661 | 0.680 | 0.667 | 1 |
| envelope | logreg | 60.9 ± 7.9 | 0.608 | 0.625 | 0.609 | 0 |
| envelope | ensemble | 70.5 ± 7.7 | 0.705 | 0.739 | 0.705 | 3 |
| riemann | lda | 70.4 ± 4.6 | 0.701 | 0.737 | 0.704 | 2 |
| **riemann** | **lda9+svm** | **74.4 ± 3.5** | **0.742** | **0.759** | **0.745** | **2** |
| riemann | svm_linear | 69.5 ± 7.1 | 0.690 | 0.711 | 0.696 | 2 |
| riemann | svm_rbf | 71.9 ± 5.5 | 0.714 | 0.745 | 0.719 | 3 |
| riemann | rf | 67.1 ± 2.7 | 0.663 | 0.686 | 0.671 | 4 |
| riemann | mlp | 63.7 ± 5.0 | 0.633 | 0.664 | 0.637 | 2 |
| riemann | logreg | 70.3 ± 6.0 | 0.701 | 0.718 | 0.703 | 2 |
| riemann | ensemble | 74.2 ± 5.0 | 0.737 | 0.766 | 0.742 | 4 |

Best: **riemann / lda9+svm, 74.4 ± 3.5 %** — the pipeline anchor, unchanged by
Task 7's rewrite of the feature code.

**Permutation 95th percentile: 11.7 %** (mean 9.7 %, 200 label shuffles,
hudgins/LDA, same blocked folds). Every cell in the table clears it, the worst
by more than 38 points.

Task 7's `envelope` set is the strongest non-Riemannian feature here:
envelope/svm_rbf reaches 72.1 %, ahead of the best Hudgins cell (66.4 %) and
2.3 points behind the Riemannian anchor.

## Omar — 7 classes, 550 train trials, chance 14.3 %

| feature | model | acc % | f1 | precision | recall | s |
|---|---|---:|---:|---:|---:|---:|
| hudgins | lda | 84.3 ± 4.4 | 0.843 | 0.851 | 0.843 | 0 |
| hudgins | lda9+svm | 86.0 ± 5.7 | 0.858 | 0.863 | 0.860 | 0 |
| hudgins | svm_linear | 82.7 ± 2.0 | 0.827 | 0.836 | 0.827 | 0 |
| hudgins | svm_rbf | 83.5 ± 2.2 | 0.834 | 0.841 | 0.835 | 1 |
| hudgins | rf | 79.2 ± 5.3 | 0.789 | 0.797 | 0.792 | 3 |
| hudgins | mlp | 75.1 ± 6.6 | 0.746 | 0.751 | 0.751 | 1 |
| hudgins | logreg | 84.9 ± 4.9 | 0.848 | 0.853 | 0.849 | 0 |
| hudgins | ensemble | 85.8 ± 4.6 | 0.857 | 0.864 | 0.858 | 2 |
| hudgins+ar | lda | 83.1 ± 3.6 | 0.832 | 0.842 | 0.831 | 0 |
| hudgins+ar | lda9+svm | 85.0 ± 5.2 | 0.846 | 0.859 | 0.849 | 0 |
| hudgins+ar | svm_linear | 80.9 ± 4.4 | 0.808 | 0.814 | 0.809 | 0 |
| hudgins+ar | svm_rbf | 80.7 ± 3.6 | 0.809 | 0.822 | 0.807 | 1 |
| hudgins+ar | rf | 79.7 ± 6.9 | 0.795 | 0.804 | 0.797 | 3 |
| hudgins+ar | mlp | 73.2 ± 5.5 | 0.730 | 0.735 | 0.733 | 1 |
| hudgins+ar | logreg | 81.9 ± 5.1 | 0.817 | 0.826 | 0.819 | 0 |
| hudgins+ar | ensemble | 84.6 ± 4.2 | 0.845 | 0.854 | 0.846 | 3 |
| bandpower | lda | 72.7 ± 3.3 | 0.725 | 0.732 | 0.727 | 0 |
| bandpower | lda9+svm | 71.8 ± 3.0 | 0.716 | 0.728 | 0.718 | 0 |
| bandpower | svm_linear | 75.1 ± 4.0 | 0.749 | 0.769 | 0.751 | 0 |
| bandpower | svm_rbf | 74.1 ± 4.7 | 0.741 | 0.756 | 0.741 | 1 |
| bandpower | rf | 72.7 ± 4.7 | 0.722 | 0.732 | 0.728 | 3 |
| bandpower | mlp | 74.1 ± 4.2 | 0.738 | 0.748 | 0.741 | 1 |
| bandpower | logreg | 72.3 ± 2.5 | 0.723 | 0.737 | 0.723 | 0 |
| bandpower | ensemble | 76.5 ± 2.6 | 0.765 | 0.777 | 0.765 | 2 |
| envelope | lda | 79.6 ± 3.0 | 0.797 | 0.815 | 0.796 | 0 |
| envelope | lda9+svm | 61.8 ± 2.2 | 0.613 | 0.636 | 0.618 | 0 |
| envelope | svm_linear | 82.4 ± 5.7 | 0.823 | 0.830 | 0.824 | 0 |
| envelope | svm_rbf | 84.4 ± 7.2 | 0.844 | 0.855 | 0.844 | 2 |
| envelope | rf | 82.8 ± 4.1 | 0.828 | 0.840 | 0.828 | 3 |
| envelope | mlp | 82.1 ± 4.1 | 0.819 | 0.825 | 0.820 | 1 |
| envelope | logreg | 82.0 ± 4.1 | 0.820 | 0.828 | 0.820 | 0 |
| envelope | ensemble | 85.7 ± 4.8 | 0.856 | 0.866 | 0.857 | 2 |
| riemann | lda | 89.1 ± 5.0 | 0.891 | 0.896 | 0.892 | 1 |
| riemann | lda9+svm | 90.0 ± 4.9 | 0.899 | 0.908 | 0.900 | 1 |
| riemann | svm_linear | 88.8 ± 6.0 | 0.887 | 0.895 | 0.888 | 1 |
| riemann | svm_rbf | 87.5 ± 5.3 | 0.874 | 0.882 | 0.875 | 2 |
| riemann | rf | 87.7 ± 6.2 | 0.877 | 0.884 | 0.877 | 4 |
| riemann | mlp | 85.2 ± 6.6 | 0.843 | 0.862 | 0.853 | 2 |
| riemann | logreg | 88.2 ± 5.3 | 0.881 | 0.892 | 0.882 | 1 |
| **riemann** | **ensemble** | **90.0 ± 4.0** | **0.899** | **0.905** | **0.900** | **3** |

Best: **riemann / ensemble, 90.03 ± 4.0 %** — but read that as a tie, not a
win. riemann/lda9+svm scores 90.02 ± 4.9 %, a gap of 0.01 points, one
twelfth of a single trial, and it has the higher macro-F1 (0.8993 vs 0.8990).
Anything that freezes one model for the sealed test should take
**riemann/lda9+svm**: it is the same cell that wins on Harshith, it is the
model the README and the paper's Methods describe, it is cheaper, and unlike
`ensemble` it returns the same number every time it is run (see the caveat
below).

**Permutation 95th percentile: 16.6 %** (mean 13.9 %, 200 label shuffles,
hudgins/LDA, same blocked folds). Every cell clears it; the worst,
envelope/lda9+svm at 61.8 %, clears it by 45 points.

Omar's floor is much higher than Harshith's — his worst feature/model pair
beats Harshith's best non-Riemannian one — on 7 classes instead of 10 and with
recorded markers on every session. The confound below is the reason not to
read that as better decoding.

---

## One caveat on the `ensemble` rows

The harshith command was run twice (the second time to rebuild a JSON a gate
check had overwritten). 35 of the 40 cells came back bit-identical, including
the anchor. The five that moved were **every `ensemble` cell and only those**:

| cell | run 1 | run 2 |
|---|---:|---:|
| hudgins/ensemble | 63.7 ± 7.9 | 63.8 ± 8.1 |
| hudgins+ar/ensemble | 61.2 ± 6.7 | 61.1 ± 6.4 |
| bandpower/ensemble | 56.7 ± 6.9 | 57.2 ± 6.8 |
| envelope/ensemble | 70.5 ± 7.7 | 70.5 ± 7.7 (f1 0.705, precision 0.740 → 0.739) |
| riemann/ensemble | 73.8 ± 5.0 | **74.2 ± 5.0** |

`classical.make("ensemble")` is a soft VotingClassifier over LDA, SVC and a
random forest. The LDA is deterministic and the forest carries
`random_state=C.SEED`; the SVC is `SVC(..., probability=True)`, and Platt
scaling fits its calibration by internal cross-validation with no seed. So
`ensemble` is the one model in the sweep that is not reproducible run to run,
by roughly half a point.

**This is why the Omar "best" above is a tie and not a result.**
riemann/ensemble leads riemann/lda9+svm there by 0.01 points, which is a
fortieth of the noise the row carries. The tables print run 2 throughout.
Not fixed here — seeding that SVC means editing `classical.py`'s model
definitions mid-sweep, which is the tuning Task 8 rules out.

---

## Confound control — is this decoding, or session identity?

> **Note (4 Sep 2026).** The figures in this section predate commit `d710980`,
> which made the confound probe seal each session with `dataset.seal_split()`
> (the cache's own rule) instead of `int(0.8 n)`. The difference is 1–3 trials
> per class; no figure moves by more than 1.1 points (Harshith burst
> 60.5 → 60.7 %, rest 37.2 → 37.7 %; Omar unchanged; DC-only stays 100 %). The
> current values are in `results/confound_<subject>.json` (written by
> `python -m emg_pipeline.confound <subject> --json`) and `results/RESULTS.html`.

Same model in all three rows (hudgins + LDA, blocked CV); only the window
changes. Digits were recorded one per session, so anything that identifies the
session also identifies the digit.

### Harshith (`python -m emg_pipeline.confound harshith`)

| window | accuracy | chance | reading |
|---|---:|---:|---|
| BURST [0.2, 1.2] s (what the real model sees) | 60.5 % | 10.0 % | the operating point |
| REST [3.0, 4.0] s (no cue, should be chance) | 37.2 % | 10.0 % | 27 pts of session identity with no speech in the window |
| DC-only, per-channel mean + std | **100.0 %** | 10.0 % | electrode offsets alone name the session perfectly |

**Only the burst-minus-rest gap, 23.3 points, is attributable to decoding.**
The DC row is the blunt version: with no EMG content at all, just the mean and
standard deviation of each channel, the session is recoverable without error.
Every accuracy in the two tables above sits on top of that floor. Until digits
are interleaved within one session, no number in this file should be quoted as
a silent-speech decoding accuracy.

These reproduce `docs/DATA_AUDIT.md` to within a point (59.6 / 37.2 / 100.0
there). The 0.9-point move in BURST is the Task 4 marker-repair fix — fitted
cue period and matched-filter phase shift the four reconstructed sessions by
12–84 ms — and is the same shift that took the anchor from 74.1 % to 74.4 %.

### Omar (`python -m emg_pipeline.confound omar`)

| window | accuracy | chance | reading |
|---|---:|---:|---|
| BURST [0.2, 1.2] s (what the real model sees) | 82.6 % | 14.3 % | the operating point |
| REST [3.0, 4.0] s (no cue, should be chance) | 49.1 % | 14.3 % | 35 pts of session identity with no speech in the window |
| DC-only, per-channel mean + std | **100.0 %** | 14.3 % | electrode offsets alone name the session perfectly |

**Burst minus rest is 33.5 points**, against 23.3 for Harshith. Same story,
slightly better margin: the DC row is again a perfect session fingerprint, and
a window containing no cue still scores 3.4x chance. Omar's higher headline
numbers throughout this file (90.0 % vs 74.4 %) are not evidence of better
decoding — he has 7 classes to Harshith's 10, and the same confound underneath.

This table needed a fix to `confound.py`, made after the rest of Task 8 and
committed separately. `dataset.build_subject()` skips a class whose markers
come back unreliable; `confound.load_window()` had no such guard, so Omar Zero
and Omar Four — readable files, zero usable markers, both listed unusable in
docs/DATA_AUDIT.md — reached `epoching.cut()`, which returned an empty array,
and the run died before printing anything. The guard is now the same rule
dataset.py applies (`min_trials=50`, on repaired markers and again on epochs
that fit the window). Harshith re-run after the change gives 60.5 / 37.2 /
100.0, identical to the table above, as expected: all ten of his sessions
clear the guard. See docs/BATCH_QUESTIONS.md Q8.2.

### Why these differ slightly from the sweep tables

`confound.py` re-cuts trials from the CSVs rather than reading the cache, and
it applies no QC — it takes the first 80 % of each session's epochs directly.
So its BURST row is not identical to the `hudgins/lda` cell above (60.5 vs
61.0 for Harshith, 82.6 vs 84.3 for Omar). The comparison that matters is
within each table, between the three windows, and that is like-for-like.

---

## What this changes for the sealed test

Nothing is frozen by this file; Task 11 does that. On the evidence here the
candidate is **riemann + LDA(9)→SVM** for both subjects: it wins outright on
Harshith and ties for the win on Omar, and it is the cell the project has been
tracking all along. Its CV numbers are 74.4 ± 3.5 % (Harshith) and
90.0 ± 4.9 % (Omar).
