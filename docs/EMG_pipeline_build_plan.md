# EMG Silent-Digit Pipeline — Module-by-Module Build Plan

Target layout (one package, every script imports from it):

```
emg_pipeline/
├── config.py          # all constants in one place
├── io_brainflow.py    # read BrainFlow CSV → (signals, markers, meta)
├── filters.py         # notch / bandpass / DC removal / envelope
├── epoching.py        # marker → trial windows
├── qc.py              # trial rejection
├── dataset.py         # build + cache .npz; GroupKFold splits
├── features.py        # Hudgins TD, Riemannian, bandpower
├── classical.py       # LDA, SVM, RF, MLP, LogReg, ensemble
├── cnn_lstm.py        # the deep model
├── train_deep.py      # training loop, augmentation, early stopping
├── evaluate.py        # metrics, confusion matrix, permutation test
└── confound.py        # rest-window / DC-only controls (port of existing)
```

Existing code to reuse: `common.discover_files`, `common._count_markers`, `train_baseline.emg_features`, `train_baseline.blocked_folds`, `confound_control.py` logic. Everything else is new.

---

## Module 1 — `config.py`

```python
SR          = 250            # Cyton sample rate
N_CH        = 8
EMG_COLS    = list(range(1, 9))
TS_COL, MARK_COL = 22, 23
BAND        = (20.0, 110.0)  # Hz
NOTCHES     = (60.0, 120.0)  # mains + first harmonic (120 < Nyquist 125)
NOTCH_Q     = 30
EPOCH       = (0.0, 1.5)     # s relative to marker; model finds onset itself
BURST       = (0.2, 1.2)     # s; used for Hudgins features + confound checks
CLASSES     = ["Zero",...,"Nine"]
```

One file, imported everywhere, so a filter change propagates to every model.

---

## Module 2 — `io_brainflow.py`

Reads one BrainFlow-RAW CSV and returns a typed record.

- Use `pandas.read_csv(path, sep="\t", header=None).values` (≈3× faster than `np.loadtxt` on the 33 MB files).
- Return `signals (8, N)` float64 µV, `marker_idx (M,)` sample indices where col 23 ≠ 0, `packet_drops` = count of `np.diff(col0) % 256 != 1`, `timestamps`.
- Sanity asserts: 24 columns, N > 60·SR, marker inter-interval median ≈ 5 s. Log and skip files that fail (this automatically drops Omar Zero/Four/Eight fragments).

---

## Module 3 — `filters.py` — how each filter works

All filters operate on the **continuous** recording before epoching. Filtering after epoching creates edge transients inside every trial.

### 3a. DC removal
`x -= x.mean(axis=1, keepdims=True)`. The Cyton ADS1299 outputs the electrode half-cell potential as a DC offset of tens of mV (you measured 7–76 mV). EMG information is entirely AC, so the mean is discarded. The bandpass would remove it anyway, but subtracting first avoids large-number filter start-up transients.

### 3b. Mains notch (60 Hz and 120 Hz)
`scipy.signal.iirnotch(w0=f0/(SR/2), Q=30)` → second-order IIR with a zero pair on the unit circle at 60 Hz and a pole pair just inside it. Bandwidth ≈ f0/Q = 2 Hz, so it removes 59–61 Hz and leaves everything else. Your raw files have 60 Hz power 10–20× the EMG band, so this is mandatory. At 250 Hz sampling the 120 Hz harmonic is still below Nyquist (125 Hz) and is *not* removed by the existing code — add a second notch at 120 Hz. Apply each with `sosfiltfilt` (see 3d).

Why a notch and not just the bandpass: 60 Hz sits in the middle of your 20–110 Hz passband, so the bandpass cannot touch it.

### 3c. Bandpass 20–110 Hz (4th-order Butterworth)
`sos = butter(4, [20, 110], btype="band", fs=SR, output="sos")`.
- **Low edge 20 Hz** removes motion artifact, electrode drift, and ECG (all < 20 Hz). Facial EMG has little power below 20 Hz.
- **High edge 110 Hz** is a compromise: real sEMG extends to 300–500 Hz but Nyquist is 125 Hz. 110 leaves a guard band below the anti-aliasing roll-off.
- **Butterworth** = maximally flat passband, no ripple, so amplitude features (MAV/RMS) are not distorted across the band.
- **Order 4** → 24 dB/octave roll-off; higher orders ring, lower orders let motion artifact through.
- **`output="sos"`** (second-order sections) instead of `(b, a)`: a 4th-order bandpass is an 8th-order transfer function whose `(b, a)` polynomial coefficients are numerically ill-conditioned in float64 at this ratio of band edge to sample rate. SOS cascades four biquads and is stable. The paper already says "cascaded into second-order sections" — the code should match.

### 3d. Zero-phase application (`sosfiltfilt`)
Runs the filter forward, then backward over the reversed output. Phase shifts cancel, so the EMG burst onset stays at the true time (important because the burst is only ~1 s and the marker is the alignment reference). Cost: the effective order doubles (8th-order magnitude response) and it cannot run in real time — fine for offline training. For a future online decoder use `sosfilt` with a known group delay.

### 3e. Optional: envelope (for features/plots only, not for the CNN input)
Rectify `|x|` → low-pass 2nd-order Butterworth at 10 Hz → sosfiltfilt. Gives the smooth "muscle activation" curve used for onset detection and QC. Do not feed this to the CNN; the CNN learns its own envelope.

### Order of operations
```
raw → DC remove → notch 60 → notch 120 → bandpass 20–110 → (epoch) 
```

---

## Module 4 — `epoching.py`

- Input: filtered `(8, N)`, `marker_idx`.
- Output: `X (n_trials, 8, T)` with `T = int((EPOCH[1]-EPOCH[0]) * SR) = 375`, plus `trial_idx` and `onset_sample`.
- Drop any marker whose window runs off the end of the file.
- Also return a **rest** window `[3.0, 4.0] s` per trial for the confound check.
- Keep trials in acquisition order; `dataset.py` needs that for block assignment.

---

## Module 5 — `qc.py` (currently absent)

Per trial, flag and drop if any of:
1. `max |x| > 5 × session MAD` on any channel (electrode pop / cable tug).
2. Channel flat: `std < 0.5 µV` (lost contact).
3. Packet drop inside the window.
4. Marker interval to previous < 4.5 s (double-press).
Log the rejection count per file; expect 1–4 %. Anything above 10 % means a hardware problem, not a QC tuning problem.

---

## Module 6 — `dataset.py`

- Runs modules 2–5 over every file, writes **one `.npz` per subject**:
  `X (N,8,375) float32, y (N,) int64, session (N,) int64, trial_in_session (N,), subject str`.
  Loading the cache takes < 1 s versus ~2 min of CSV parsing, so every model trains on identical trials.
- **Normalization**: per-channel z-score using statistics of the *training fold only*, applied inside the CV loop. Remove the per-epoch z-score that `common.py` does now — it deletes the amplitude difference between a strong and weak articulation, which is exactly the class information for EMG.
- **Splits** (`get_folds(session, y, mode)`):
  - `"blocked"` — temporal fifths within each class (existing; required while digit == session).
  - `"session"` — `sklearn.model_selection.GroupKFold` on `session`. Use this once interleaved data exists. Same function signature, one flag.
- Returns train/val/test: split the training fold's last temporal 15 % off as validation for early stopping.

---

## Module 7 — `features.py`

| Feature set | Output dim | Source |
|---|---|---|
| Hudgins TD (MAV, RMS, log-WL, ZC, SSC) on burst window | 8×5 = 40 | port `emg_features` |
| + AR(4) coefficients per channel | +32 | new; standard EMG addition |
| Riemannian: OAS covariance → tangent space | 36 | port; `pyriemann` |
| Log bandpower 20–40, 40–60, 60–80, 80–110 Hz | 32 | replace the EEG bands in current code |

ZC and SSC need a small dead-zone threshold (e.g. 0.01 × channel std) or they count noise crossings.

---

## Module 8 — `classical.py`

Each is `make_pipeline(StandardScaler(), model)`:
- LDA (shrinkage `"auto"`) — fast reference.
- Linear SVM (`C` grid 0.1–10) and RBF SVM (`C`, `gamma` grid) via `GridSearchCV` on the training fold.
- Random forest (500 trees, `max_features="sqrt"`).
- MLP (`hidden=(128,64)`, early stopping).
- Logistic regression on Riemannian tangent features.
- Soft-voting ensemble of the top-3 by validation F1.

This is the set the paper's Methodology describes and the current code does not contain. Optional: the paper's "9 discriminant components" = `LDA(n_components=9)` as a transformer before SVM; include it as one variant so the claim is testable.

---

## Module 9 — `evaluate.py`

- `accuracy, precision_macro, recall_macro, f1_macro, confusion_matrix` per fold; report mean ± sd.
- **Permutation test**: shuffle `y` 200×, rerun the fastest model, report the 95th percentile as the empirical chance line. With blocked CV on session-confounded data this line will be well above 10 % — that number goes in the paper.
- Confound check (port `confound_control.py`): burst window vs rest window vs DC-only, same model, same folds.

---

## Module 10 — `cnn_lstm.py`

Input `(B, 8, 375)` z-scored with train-fold stats.

```
Conv1d(8→32, k=7, pad=3) → BN → ELU             # 32 learned spatio-temporal filters
Conv1d(32→64, k=5, pad=2) → BN → ELU
MaxPool1d(2) → Dropout(0.3)                      # 375 → 187
Conv1d(64→64, k=3, pad=1) → BN → ELU
MaxPool1d(2) → Dropout(0.3)                      # 187 → 93 timesteps, each 64-dim, ≈43 ms per step
permute → (B, 93, 64)
BiLSTM(64 → 64 hidden)                           # → (B, 93, 128)
mean over time → (B, 128) → Dropout(0.4)
Linear(128→64) → ELU → Dropout(0.4) → Linear(64→10)
```

≈ 95 k parameters. The CNN stack is a learned filter bank + envelope detector; the BiLSTM integrates how the 8-channel activation pattern unfolds over the 1.5 s (onset order of lips vs jaw vs submental is what distinguishes, e.g., "two" from "three").

Keep `use_branch` flag and `out_dim` attribute so the same class later becomes one branch of the EMG+EEG fusion model without changes.

---

## Module 11 — `train_deep.py`

- Loss `CrossEntropyLoss(label_smoothing=0.1)`.
- `AdamW(lr=1e-3, weight_decay=1e-2)`, `CosineAnnealingLR` over 100 epochs, batch 32.
- Augmentation on the fly (GPU tensors): random shift ±10 samples, Gaussian noise σ = 0.05, channel dropout p = 0.1, amplitude scale U(0.8, 1.2).
- Early stopping on validation macro-F1, patience 20.
- Loop: `for fold in folds: for seed in range(5): train → test`. Save `(fold, seed, metrics, confusion)` to JSON; `evaluate.py` aggregates.
- Mixed precision (`torch.autocast`) is unnecessary at this size; keep FP32 for reproducibility.

---

## Build order

1. `config` → `io_brainflow` → `filters` → `epoching` → `qc` → `dataset` (produce the `.npz`, inspect a few trials visually).
2. `features` + `classical` + `evaluate` — reproduce the existing 69 % Hudgins number on Harshith as a regression check, then run the full classifier set and the permutation test.
3. `cnn_lstm` + `train_deep` — first with `blocked` folds on current data, then rerun unchanged on interleaved data.
4. Only after 3 is stable: add the EEG branch and fusion head.

---

## Training time on an RTX 5090

The model is tiny; the GPU is almost idle. Numbers below assume the `.npz` cache (CSV parsing is a one-time ~2 min).

| Dataset | Trials | Batches/epoch | Time/epoch | 100 epochs | 5 folds × 5 seeds |
|---|---|---|---|---|---|
| Harshith now | ~1 000 (800 train) | 25 | ~0.1 s | ~10 s | **~4–5 min** |
| Both subjects | ~1 700 | 43 | ~0.15 s | ~15 s | ~7 min |
| Planned 10-word interleaved set, 50 subjects × 1 000 | 50 000 | 1 560 | ~4 s | ~7 min | ~3 h (or ~10 min if 1 fold × 1 seed) |

Per-epoch time at this scale is dominated by Python loop overhead and the LSTM's sequential kernel, not compute, so a 5090 will not be noticeably faster than a 4090 or even a laptop GPU; the win comes when you scale trials or add the EEG branch. Hyperparameter search (e.g. 30 configs × 5 folds) on the current data: ~30–60 min. The classical models in Module 8 run in seconds each; the RBF-SVM grid and the 200-shuffle permutation test are the slowest at ~2–5 min on CPU.

Practical note: the 5090 (Blackwell, sm_120) needs PyTorch ≥ 2.7 built against CUDA 12.8. Older wheels will import fine but fall back to CPU or error on the first kernel launch; check `torch.cuda.get_arch_list()` includes `sm_120`.
