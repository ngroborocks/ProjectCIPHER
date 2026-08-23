# ProjectCIPHER — EMG silent-speech decoding pipeline

Decodes which digit (0–9) was silently articulated from 8-channel facial sEMG
(OpenBCI Cyton @ 250 Hz, BrainFlow CSV). Designed so each module drops into
a future EMG + EEG fusion model unchanged.

## Setup
```bash
cd ~/Desktop
git clone https://github.com/ngroborocks/ProjectCIPHER.git
cd ProjectCIPHER
# (copy the contents of this package into the repo root)
python -m venv .venv && .venv\Scripts\activate        # Windows
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 5090
set CIPHER_DATA=C:\Users\<you>\Desktop\Recordingsall   # folder holding Harshith_Recording/ and Omar_recoding_edited/
```

## Run order
```bash
python scripts/audit_data.py                           # every CSV: usable? markers? noise?
python scripts/build_cache.py                          # -> cache/<subject>.npz with sealed 20% test split
python -m emg_pipeline.train_classical --subject harshith --mode blocked --perm 200
python -m emg_pipeline.confound harshith               # is it decoding or session identity?
python -m emg_pipeline.cnn_lstm                        # shape/param self-test
python -m emg_pipeline.train_deep --subject harshith --mode blocked --seeds 5
# ONLY ONCE, at the very end:
python -m emg_pipeline.train_classical --subject harshith --final-test --feature riemann --model lda9+svm
python -m emg_pipeline.train_deep --subject harshith --final-test
```

## Modules (build / review order)
| # | file | role |
|---|---|---|
| 1 | `config.py` | every constant; nothing else hard-codes numbers |
| 2 | `io_brainflow.py` | CSV → `Recording` (signals, markers, packet drops, est. rate); rejects fragments |
| 3 | `filters.py` | DC → notch 60 → notch 120 → 20–110 Hz Butterworth SOS, all `sosfiltfilt` |
| 4 | `marker_repair.py` | validates markers; reconstructs the 5 s cue grid from the EMG envelope when missing |
| 5 | `epoching.py` | markers → `(n, 8, 375)` windows [0, 1.5 s] |
| 6 | `qc.py` | drops trials: peak > 5× median peak, flat channel, double-press, packet drop inside |
| 7 | `dataset.py` | builds `.npz`; seals last 20% of each session as test; `Normalizer` (train stats); `folds()` |
| 8 | `features.py` | Hudgins TD, AR(4), bandpower, Riemannian tangent space |
| 9 | `classical.py` / `train_classical.py` | LDA, LDA(9)→SVM, linear/RBF SVM, RF, MLP, LogReg, soft ensemble |
| 10 | `evaluate.py` / `confound.py` | acc / macro P-R-F1 / CM, permutation chance, burst-vs-rest-vs-DC control |
| 11 | `cnn_lstm.py` | `Branch` (3×Conv1d → BiLSTM → mean-pool) + head; `out_dim` exposed for fusion |
| 12 | `train_deep.py` | AdamW + cosine + label smoothing, augmentation, early stop on val-F1, seeds × folds |

## Current numbers (blocked 5-fold CV on the 80% train portion; test split untouched)
| subject | classes | riemann + LDA(9)→SVM | hudgins + LDA | permutation chance (95th) |
|---|---|---|---|---|
| Harshith | 10 | **74.2 ± 3.6%** | 60.5% | 11.9% |
| Omar | 7 | **90.0 ± 4.9%** | 84.3% | — |

**Read before quoting these.** Confound control (Harshith, hudgins+LDA): burst window 59.6%, rest window 37.2%, DC-only **100%**. Every digit is its own session, so the classifier can identify the session perfectly from electrode offsets alone. The ~22-point burst-minus-rest gap is the only part attributable to decoding. Re-record with digits interleaved in one session, then run the same commands with `--mode session`.

See `docs/DATA_AUDIT.md`, `docs/LITERATURE_NOTES.md`, `docs/CLAUDE_CODE_PROMPTS.md`.
