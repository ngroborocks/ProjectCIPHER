# FINAL — sealed test, run once

Task 11. Everything below was decided *before* the test split was touched:
the feature/model pair comes from `results/classical_summary.md` (Task 8), the
CNN-LSTM configuration from `results/deep_summary.md` (Task 10). Nothing was
tuned, re-run, or re-selected after seeing a test number.

## Frozen configuration

| family | frozen choice | where it was chosen |
|---|---|---|
| classical | `riemann` features + `lda9+svm` (LDA→9 dims, then RBF SVM) | Task 8: best cell on Harshith (74.4 %), tied best on Omar (90.02 vs 90.03 for `ensemble`, taken over it because `ensemble` is not reproducible run to run) |
| deep | CNN-LSTM, `C.EPOCH = (0.0, 1.5)`, `pool='mean'`, augmentation on | Task 10: the baseline; no ablation beat it by more than its own sd |

## Commands, each run exactly once

```
python -m emg_pipeline.train_classical --subject harshith --final-test --feature riemann --model lda9+svm --features riemann --models lda9+svm
python -m emg_pipeline.train_classical --subject omar     --final-test --feature riemann --model lda9+svm --features riemann --models lda9+svm
python -m emg_pipeline.train_deep      --subject harshith --final-test
python -m emg_pipeline.train_deep      --subject omar     --final-test
```

Two notes on exactly what was executed, so the commands can be reproduced:

* `--features riemann --models lda9+svm` was appended to the classical
  commands. `train_classical.py` runs its CV sweep *before* the `--final-test`
  block regardless, and without those flags it would have re-run all 40
  feature×model cells and overwritten Task 8's JSON — including the `ensemble`
  cells, which return a different number every run. The flags restrict only
  that CV loop. **The sealed-test evaluation is driven solely by
  `--feature`/`--model` and is identical either way.** No configuration other
  than `riemann`/`lda9+svm` was evaluated on the test split.
* Both scripts also rewrite their `*_blocked.json` on a `--final-test` run.
  Those four files were copied aside beforehand and restored afterwards, so
  `results/classical_<subject>_blocked.json` and
  `results/cnn_lstm_<subject>_blocked.json` still hold the Task 8 (40-cell) and
  Task 10 (5-seed) artifacts that the two summary documents cite. Verified
  after restore: 41 keys / 74.4 ± 3.5 % and 90.0 ± 4.9 % classical, `seeds=5` /
  75.5 ± 4.7 % and 89.4 ± 6.1 % deep.

Test split: last 20 % in time of every session, sealed by `dataset.py`, never
read by CV, hyper-parameter search, model selection or feature choice.
Harshith 200 trials (20 per class × 10 classes), Omar 140 (20 × 7).

---

## CV vs sealed test

CV columns are the numbers reported in Task 8 / Task 10, on the 80 % train
portion. Test columns are the single sealed-set evaluation.

| subject | family | CV acc % | test acc % | Δ | CV macro-F1 | test macro-F1 | chance |
|---|---|---:|---:|---:|---:|---:|---:|
| Harshith | riemann + LDA(9)→SVM | 74.4 ± 3.5 | **72.5** | −1.9 | 0.742 | 0.725 | 10.0 % |
| Harshith | CNN-LSTM | 75.5 ± 4.7 | **80.0** | +4.5 | 0.738 | 0.792 | 10.0 % |
| Omar | riemann + LDA(9)→SVM | 90.0 ± 4.9 | **87.9** | −2.1 | 0.899 | 0.879 | 14.3 % |
| Omar | CNN-LSTM | 89.4 ± 6.1 | **91.4** | +2.0 | 0.893 | 0.914 | 14.3 % |

**No run fell more than 10 points below its CV number.** The largest shortfall
is 2.1 points (Omar, classical), well inside a single CV standard deviation on
every row. The two deep rows came out *above* CV, also inside one sd.

Read the Δ column as noise, not as a result. Each test cell is one draw of
200 (Harshith) or 140 (Omar) trials; the binomial standard error alone is
±3.2 and ±2.8 points, which covers all four deviations. The CNN-LSTM's +4.5 on
Harshith in particular is a single model from a single seed, against a CV mean
over 25 model fits — `deep_summary.md` already records 1.4 points of movement
from seed count alone.

Because the sealed block is temporally *after* the training blocks, these
numbers also bound within-session drift over the recording: it does not
visibly degrade any of the four models.

### CV side-effect numbers from the final-test runs

The `train_deep --final-test` runs re-ran blocked CV at the default 3 seeds
before evaluating the test set. Recorded here for completeness; they are not
the frozen CV numbers (Task 10 used 5 seeds) and were not used for any choice:
Harshith 77.2 ± 4.0 %, Omar 90.1 ± 6.5 %. The classical runs reproduced their
Task 8 cells exactly: 74.4 ± 3.5 % and 90.0 ± 4.9 %.

---

## Confusion matrices, sealed test

Rows = true, columns = predicted. Exactly 20 trials per row.
Raw JSON: `results/classical_<subject>_TEST.json`,
`results/cnn_lstm_<subject>_TEST.json`.

### Harshith — riemann + LDA(9)→SVM, 72.5 %

```
         Zer  One  Two  Thr  Fou  Fiv  Six  Sev  Eig  Nin
  Zero     12    0    0    1    0    0    6    0    1    0
  One       1   14    2    3    0    0    0    0    0    0
  Two       0    1   14    2    3    0    0    0    0    0
  Three     1    0    5   12    2    0    0    0    0    0
  Four      0    0    0    0   19    1    0    0    0    0
  Five      0    0    0    0    0   18    0    1    1    0
  Six       0    0    2    2    0    0   15    0    1    0
  Seven     0    0    0    0    0    0    1   18    0    1
  Eight     0    1    0    0    0    0    3    0   12    4
  Nine      0    0    0    0    0    0    3    2    4   11
```

Four, Five and Seven are near-perfect (18–19 of 20). The errors concentrate in
two neighbourhoods: One/Two/Three/Four leak into each other, and
Eight/Nine/Six form a second cluster (Nine 11/20, Eight 12/20). Zero loses 6
trials to Six.

### Harshith — CNN-LSTM, 80.0 %

```
         Zer  One  Two  Thr  Fou  Fiv  Six  Sev  Eig  Nin
  Zero     18    0    0    0    0    0    2    0    0    0
  One       1   19    0    0    0    0    0    0    0    0
  Two       0    0   17    0    3    0    0    0    0    0
  Three     0    0    1   19    0    0    0    0    0    0
  Four      0    0    1    0   19    0    0    0    0    0
  Five      0    0    0    0    1   19    0    0    0    0
  Six       0    7    0    1    0    0   10    0    0    2
  Seven     0    0    0    0    0    0    0   20    0    0
  Eight     0    0    0    0    0    0    2    0   13    5
  Nine      0    0    0    0    0    0    3    0   11    6
```

Sharper than the classical model on seven classes (Seven 20/20, five more at
19/20) and worse on three. All of its loss sits in Six (10/20, seven trials to
One) and the Eight/Nine pair, where Nine collapses to 6/20 with 11 trials
called Eight. The same Eight↔Nine confusion is the dominant off-diagonal block
in this model's CV matrix, so it is a property of the model on this data, not
an artefact of the test draw.

### Omar — riemann + LDA(9)→SVM, 87.9 %

```
         One  Two  Thr  Fiv  Six  Sev  Nin
  One      19    1    0    0    0    0    0
  Two       2   17    1    0    0    0    0
  Three     2    0   18    0    0    0    0
  Five      0    0    0   18    0    2    0
  Six       0    0    0    2   16    2    0
  Seven     0    0    0    3    2   15    0
  Nine      0    0    0    0    0    0   20
```

Two clean blocks with no leakage between them: {One, Two, Three} and
{Five, Six, Seven}. Nine is perfect; Seven is the weakest at 15/20.

### Omar — CNN-LSTM, 91.4 %

```
         One  Two  Thr  Fiv  Six  Sev  Nin
  One      20    0    0    0    0    0    0
  Two       0   15    5    0    0    0    0
  Three     0    0   20    0    0    0    0
  Five      0    0    0   18    1    1    0
  Six       0    0    0    0   20    0    0
  Seven     0    0    0    3    0   17    0
  Nine      0    0    0    0    0    2   18
```

Three classes perfect (One, Three, Six). Almost all remaining error is
Two→Three (5 of 20); the same block structure as the classical matrix.

---

## The caveat that outranks every number above

These are **not silent-speech decoding accuracies**, and nothing in this file
changes that. From `docs/DATA_AUDIT.md` and `results/classical_summary.md`:
every digit was recorded in its own session, so anything that identifies the
session also identifies the label. The confound control (hudgins + LDA, same
folds) reads:

> **Note (4 Sep 2026).** These confound figures predate commit `d710980`,
> which made the probe seal each session with `dataset.seal_split()` (the
> cache's own rule) instead of `int(0.8 n)`. The difference is 1–3 trials per
> class; no figure moves by more than 1.1 points (Harshith burst 60.5 → 60.7 %,
> rest 37.2 → 37.7 %; Omar unchanged; DC-only stays 100 %). The current values
> are in `results/confound_<subject>.json` and `results/RESULTS.html`.

| window | Harshith | Omar |
|---|---:|---:|
| BURST [0.2, 1.2] s — the operating point | 60.5 % | 82.6 % |
| REST [3.0, 4.0] s — no cue in the window | 37.2 % | 49.1 % |
| DC-only, per-channel mean + std | **100.0 %** | **100.0 %** |

Per-channel DC offsets alone name the session without error. Only the
burst-minus-rest gap — **23.3 points (Harshith), 33.5 points (Omar)** — is
attributable to decoding. The sealed test does not break this: the test block
is the tail of the *same* sessions, so it carries the same electrode offsets
as the training block and inherits the same floor. A held-out split controls
for overfitting, which it shows there is little of; it cannot control for a
confound present in both halves.

The fix is recording, not modelling: interleaved-digit sessions, then re-run
Tasks 8 and 10 with `--mode session` and confirm the REST row falls to chance
(Task 12). Also still outstanding: Omar Zero / Four / Eight (unusable files), a
rest/no-speech class, and any EEG.

## Frozen

The sealed test has now been used. `results/` holds exactly four `*_TEST.json`
files, one per subject per model family, and no module was edited during or
after this task. Any further modelling work needs a new recording session, not
a new run on this split.
