# ProjectCIPHER — EMG silent-speech decoding pipeline

Decodes what was silently articulated — a digit (0–9) or one of ten words —
from 8-channel facial surface EMG (OpenBCI Cyton at 250 Hz, BrainFlow CSV).
Every stage is a separate module so that the same code can later become the
EMG arm of an EMG + EEG fusion model.

## Start here (for a reviewer)

Read, in this order: this file → `docs/HOW_IT_WORKS.md` (the plain-language
walkthrough) → `results/V_INTERLEAVED.md` (the only result free of the
session confound) → `results/FINAL.md` (the sealed digit test). Then run the
test suite and the two invariants below; they are the contract every commit
keeps.

```bash
python -m pytest tests -q                                   # 110 tests
python scripts/build_cache.py harshith                      # -> 994 trials
python -m emg_pipeline.train_classical --subject harshith --features riemann --models lda9+svm
                                                            # -> 74.4 +/- 3.5 % (anchor: 74.2 +/- 3 pts)
```

## Current state (September 2026)

- **Digits, two subjects (Harshith, Omar).** Pipeline complete, sealed test
  spent once (`results/FINAL.md`): 72.5 % / 80.0 % on Harshith and 87.9 % /
  91.4 % on Omar for the Riemannian classical model / CNN-LSTM. **These are not
  decoding accuracies.** Each digit was recorded in its own session, and a
  probe that sees only the per-channel DC offset scores 100 %.
- **Word pilot, one word per session (Harshith, B).** Same confound, measured:
  DC-only reaches 98 %. Within-subject numbers are upper bounds; the
  cross-subject transfer (20–25 % on ten words, chance 10 %) is the only
  meaningful figure. The word test splits are sealed and unspent.
- **Interleaved words, subject V (the design fix).** All ten words shuffled
  inside every one of ten sessions. The confound is gone by construction:
  DC-only falls to 27–30 %, the rest window sits at chance, and holding out a
  whole unseen session costs the CNN-LSTM 0.6 points (88.2 % blocked →
  87.6 % session, 10 classes). This is the result to build on.
- **Digit → word transfer.** Initialising the CNN-LSTM from the digit
  checkpoint helps when word data is scarce (+8 / +5 points at 25 % of the
  data) and stops mattering at full data. Needs re-testing on interleaved
  recordings.
- **Cross-subject transfer** is at or barely above chance in every direction.
  The decoder is subject-specific.

## The datasets

All raw data lives under `$CIPHER_DATA`, one folder per tree, named exactly as
in `config.SUBJECTS`. Never committed. `manifest.csv` holds a SHA-256 per raw
file (`python scripts/hash_manifest.py --verify`).

| key | tree | design | trials (train + sealed) | labels from | builder |
|---|---|---|---|---|---|
| `harshith` | `Harshith_Recording` | 10 digits, **one digit per session**, 100 cues each | 994 (794 + 200) | folder name; four sessions' cue grids reconstructed from the EMG envelope | `scripts/build_cache.py` |
| `omar` | `Omar_recoding_edited` | 7 usable digits, one per session (Zero / Four / Eight unusable) | 690 (550 + 140) | folder name | `scripts/build_cache.py` |
| `harshith_words` | `Harshith_Words` | 10 words, **one word per session**, ~75 cues each | 723 (577 + 146) | sidecar `.cues.json` per session | `scripts/build_words_cache.py` |
| `b_words` | `B_Words` | 10 words, one per session, 100 cues each | 937 (750 + 187) | sidecar `.cues.json` | `scripts/build_words_cache.py` |
| `v_words` | `V_Words` | 10 words **interleaved** in every session, 10 sessions × 100 cues, jittered cue interval | 976 (781 + 195) | sidecar label per cue, cross-checked against the marker code | `scripts/build_interleaved_cache.py` |

Every cache shares one `.npz` schema (`X, y, session, order, split, meta` plus
the pre-QC `qc_*` audit arrays; see `dataset.py`). The sealed split is the last
20 % of every session in time, applied by the one function
`dataset.seal_split()`. `dataset.folds(..., split=)` raises if a sealed row
reaches cross-validation. Cue times always come from `marker_repair.repair()`;
sidecars supply labels and operator flags, never timing.

## Setup

```bash
git clone https://github.com/ngroborocks/ProjectCIPHER.git && cd ProjectCIPHER
py -3.12 -m venv .venv && .venv\Scripts\activate           # 3.12: cu128 wheels exist for it
pip install -r requirements.txt
pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
set CIPHER_DATA=C:\path\to\root       # holds the five trees above and nothing else
python -c "import torch; print(torch.cuda.is_available())"  # must be True for train_deep
```

`docs/SETUP_NOTES.md` explains the two traps: an unpinned torch install leaves
a CPU-only build, and a data root that also contains the hand-edited decoy
trees audits 50 files instead of 25.

## Run order

```bash
# digits
python scripts/audit_data.py                                # every CSV: usable? markers? noise?
python scripts/build_cache.py                               # harshith + omar -> cache/*.npz
python -m emg_pipeline.train_classical --subject harshith --mode blocked --perm 200
python -m emg_pipeline.confound harshith                    # burst / rest / DC-only probe
python -m emg_pipeline.train_deep --subject harshith --mode blocked --seeds 5
python scripts/plot_dropped.py                              # every QC rejection, as a PNG

# word pilot (one word per session)
python scripts/build_words_cache.py harshith_words b_words
python scripts/verify_words_cache.py                        # corruption / duplication / provenance
python scripts/words_pilot.py --perm 200 && python scripts/words_report.py
python scripts/words_transfer.py --seeds 5 && python scripts/words_transfer_report.py

# interleaved words (the honest protocol: --mode session)
python scripts/build_interleaved_cache.py v_words
python scripts/verify_interleaved_cache.py                  # asserts session and word are independent
python -m emg_pipeline.train_classical --subject v_words --mode session --perm 200
python -m emg_pipeline.train_deep --subject v_words --mode session --seeds 5
python scripts/interleaved_pilot.py && python scripts/interleaved_report.py

# ONLY ONCE, at the very end (already spent for the digit subjects; unspent for words):
python -m emg_pipeline.train_classical --subject <s> --final-test --feature riemann --model lda9+svm
python -m emg_pipeline.train_deep --subject <s> --final-test
```

`--mode blocked` is temporal 5-fold CV within each session; `--mode session`
is GroupKFold on the recording, which is only meaningful once classes are
interleaved across sessions.

## Modules (`emg_pipeline/`, in pipeline order)

| # | file | role |
|---|---|---|
| 1 | `config.py` | every constant; nothing else hard-codes sample rates, band edges, windows, class names |
| 2 | `io_brainflow.py` | CSV → `Recording`; splits the marker column into cues and operator control codes; rejects fragments |
| 3 | `filters.py` | DC → notch 60 → notch 120 → 20–110 Hz Butterworth SOS, zero-phase, on the continuous recording |
| 4 | `marker_repair.py` | validates recorded cue markers segment by segment (pauses respected); reconstructs the cue grid from the EMG envelope when a session has none |
| 5 | `epoching.py` | markers → `(n, 8, 375)` windows [0, 1.5 s] |
| 6 | `qc.py` | drops trials: amplitude outlier, flat channel, double press (relative to the session's own cue period and jitter), packet drop inside |
| 7 | `dataset.py` | builds the digit cache; `seal_split()`, `folds()` with the structural seal guard, `Normalizer` (train statistics only) |
| 8 | `features.py` | Hudgins TD, AR(4), band power, envelope, Riemannian tangent space |
| 9 | `classical.py` / `train_classical.py` | LDA, LDA(9)→SVM, linear/RBF SVM, RF, MLP, LogReg, soft ensemble; the CV sweep and the one sealed test |
| 10 | `evaluate.py` / `confound.py` | accuracy, macro P/R/F1, confusion matrix, permutation chance; burst vs rest vs DC-only probe |
| 11 | `cnn_lstm.py` | `Branch` (3×Conv1d → BiLSTM → pool) + head; `out_dim` exposed for fusion |
| 12 | `train_deep.py` | AdamW + cosine + label smoothing, augmentation, early stop on validation F1, seeds × folds |

## Scripts (`scripts/`)

| script | role |
|---|---|
| `audit_data.py` | usability table for every CSV; `--force` scores marker reconstruction against real markers |
| `build_cache.py` | digit caches via `dataset.build_subject()` |
| `build_words_cache.py` / `verify_words_cache.py` | one-word-per-session caches with a per-cue drop ledger; read-only integrity audit |
| `build_interleaved_cache.py` / `verify_interleaved_cache.py` | interleaved caches, labels cross-checked sidecar vs marker code; asserts session and word are independent |
| `words_pilot.py` → `words_report.py` | pilot sweep, confound probe, cross-subject transfer → `results/WORDS_PILOT.{json,md}` |
| `interleaved_pilot.py` → `interleaved_report.py` | confound probe, leave-one-session-out, transfer → `results/V_INTERLEAVED.{json,md}` |
| `words_transfer.py` → `words_transfer_report.py` | digit-pretrained vs scratch CNN-LSTM → `results/WORDS_TRANSFER.{json,md}` |
| `plot_dropped.py` | one PNG per QC-rejected trial, cross-checked against the cache's `qc_reason` |
| `hash_manifest.py` | regenerate or verify `manifest.csv` over the raw trees |
| `code_reference.py` | regenerates `docs/CODE_REFERENCE.md` from the source tree with `ast`; never imports what it documents |
| `results_page.py` | renders `results/RESULTS.html`, the ten-minute reviewer brief, from `results/*.json` |
| `recorder.py` | the cued recorder for new sessions: interleaved cue list, marker codes, sidecar JSON, pause / resume / ignore |

## What each `results/*.md` contains

`results/` is git-ignored except for these reports and the four
`*_TEST.json` files; everything else there is regenerable from the commands
above.

| file | what it is | read it for |
|---|---|---|
| `classical_summary.md` | 40-cell feature × model sweep, both digit subjects, blocked CV, permutation chance | why `riemann + lda9+svm` was frozen; the digit confound table |
| `deep_summary.md` | CNN-LSTM 5 seeds × 5 folds on digits, plus the ablation (augmentation, pooling, epoch window) | the deep model is not clearly better than the classical one, and costs 76× the time |
| `FINAL.md` | the sealed digit test, run once, with confusion matrices | CV vs test agreement; the caveat that these are session-confounded |
| `WORDS_PILOT.md` | one-word-per-session pilot: cache ledger, sweep, confound probe, cross-subject transfer, per-word channels | the 98 % DC-only result that motivated the interleaved recording |
| `WORDS_TRANSFER.md` | digit-pretrained vs scratch vs frozen CNN-LSTM on the word pilot, paired over folds and seeds | pretraining helps at low data and not at full data |
| `RESULTS.html` | self-contained ten-minute brief: confound first, then V, transfer, confusion matrix, limitations; every number pulled from the JSONs | send this to a reviewer |
| `V_INTERLEAVED.md` | the interleaved subject: confound probes against the pilot, blocked vs session mode, leave-one-session-out, transfer | **the headline result**: session identity no longer predicts the word |

## Rules the code enforces

- Filters run on the continuous recording, never on epochs.
- Markers come from `marker_repair.repair()`; control codes (pause, resume,
  ignore) can never become trials.
- The last 20 % of every session is sealed at build time; `folds()` refuses
  sealed rows; normalisation and the Riemannian reference use training folds
  only.
- `--final-test` is a one-shot; for the digit subjects it has been used.
- `python scripts/build_cache.py harshith` must give 994 trials (Omar 690) and
  the riemann anchor must stay within ±3 points of 74.2 %.

## Documentation

`docs/HOW_IT_WORKS.md` (walkthrough), `docs/DATA_AUDIT.md` (every file's
verdict and the marker-reconstruction validation), `docs/SETUP_NOTES.md`,
`docs/ELECTRODE_PLACEMENT.md` (the channel standard; do not renumber),
`docs/LITERATURE_NOTES.md`, `docs/CLAUDE_CODE_PROMPTS.md` (the task-by-task
build log with acceptance checklists), `docs/CODE_REFERENCE.md` (every file,
signature, docstring, constant and CLI flag, generated from the source by
`python scripts/code_reference.py`; rerun it after any change).
