# Silent-Speech EMG/EEG Project — Review, CNN-LSTM Spec, and Data Audit

## 1. What the existing pipeline actually does

### 1.1 Acquisition (`cyton_marker_logger.py`)
- OpenBCI Cyton, 8 channels, 250 Hz, BrainFlow native CSV (tab-separated, 24 columns).
- Column map: `0` packet counter · `1–8` EMG channels (µV) · `9–11` accelerometer · `22` Unix timestamp · `23` marker channel.
- Markers are software-inserted (`board.insert_marker(1.0)`), all code `1.0`, every 5.00 s. Jitter is small (IMI measured 4.92–5.04 s) but not sample-locked.
- The "Omar_recoding" and "Omar_recoding_edited" copies of the script are byte-identical.

### 1.2 The model code (`digit_eeg_model/`) — this is the EMG classifier
Despite the folder name there is **no EEG classifier here**. The README says "Decode which digit … from 8-channel OpenBCI Cyton **EMG**."

| Stage | What it does |
|---|---|
| File discovery | For each digit folder, picks the CSV with the most markers |
| Filtering (continuous, per file) | 4th-order Butterworth 20–110 Hz `filtfilt`, then 60 Hz IIR notch (Q=30) `filtfilt` |
| Epoching | `[marker + 0.2 s, marker + 1.2 s]` → 250 samples × 8 ch. Chosen because the EMG burst peaks ~0.36 s post-cue and decays by ~1.2 s |
| Per-epoch normalisation | `scipy.signal.detrend` + per-channel z-score |
| Features / models | (a) Hudgins TD features (MAV, RMS, log-WL, ZC, SSC) → StandardScaler → LDA; (b) OAS covariance → Riemannian tangent space → LogReg; (c) Welch bandpower (5 bands) → LDA; (d) EEGNet (PyTorch) |
| Evaluation | Stratified 5-fold (leaky) and "blocked" 5-fold (temporal fifths within each digit) |
| Reported (Harshith, blocked) | Hudgins+LDA **69.0%**, Riemannian **63.9%**, bandpower 44.5% |
| Confound control | Rest window [3–4 s] still gives **55.5%**; DC mean/std alone gives **50%** → ≈ 45–55 points of the accuracy is session identity |

### 1.3 Mismatch with the paper's Methodology section
The draft says: *features → 9 discriminant-analysis components → SVM / Random Forest / NN / ensemble → SVM selected.* None of the uploaded code does this. Either
- that text describes a script that wasn't uploaded, or
- it must be rewritten to describe the Hudgins/Riemannian/EEGNet pipeline that actually exists.
Also "968 trials, 94–96 per digit" matches neither Harshith (999) nor Omar (~699 usable). Reconcile before submission.

---

## 2. Muscles / electrode sites (8 bipolar pairs + BIAS)

| # | Muscle | Role in articulation | Surface-recordable? |
|---|---|---|---|
| 1 | Zygomaticus major | Lip-corner retraction (/i/, smiles) | Yes |
| 2 | Risorius | Lip-corner lateral pull | Yes (small, variable) |
| 3 | Depressor anguli oris | Lip-corner depression | Yes |
| 4 | Levator labii superioris | Upper-lip raise | Yes |
| 5 | Depressor labii inferioris | Lower-lip depression (/f/, /v/) | Yes |
| 6 | Masseter | Jaw closing | Yes (strong signal) |
| 7 | Anterior belly of digastric | Jaw opening / hyoid elevation | Yes (submental) |
| 8 | Stylohyoid | Hyoid elevation | **No — deep, posterior.** A surface pair here records the suprahyoid/submental complex generally. Rename to "submental / suprahyoid" in the paper. |

Missing from the set and worth considering: **orbicularis oris** (lip closure — bilabials /p/ /b/ /m/ are half your digit set), **mentalis**, **mylohyoid**, and a **laryngeal/neck** site (tongue root, voicing). Gaddy & Klein and the AlterEgo work both use orbicularis oris and a mylohyoid/submental site.

---

## 3. Data audit (all `*_edited` files)

### 3.1 Per-file summary
| Subject / digit | Samples | Dur (s) | Markers | IMI (s) | DC offset range (µV) | 60 Hz ratio* | Burst/baseline† | Verdict |
|---|---|---|---|---|---|---|---|---|
| Harshith Zero | 126 094 | 504 | 100 | 5.00 | −45 k … 3 k | 13.7 | 1.57 | OK |
| Harshith One | 125 610 | 502 | 99 | 5.00 | −36 k … 2 k | 20.0 | 2.00 | OK |
| Harshith Two | 126 471 | 506 | 100 | 5.00 | −31 k … 3 k | 14.3 | 1.89 | OK (reconstructed markers) |
| Harshith Three | 126 067 | 504 | 100 | 5.00 | −28 k … 4 k | 18.8 | 1.99 | OK (reconstructed markers) |
| Harshith Four | 126 588 | 506 | 100 | 5.00 | −27 k … 5 k | 13.2 | 2.37 | OK (reconstructed markers) |
| Harshith Five | 126 405 | 506 | 100 | 5.00 | −30 k … 4 k | 13.3 | 2.19 | OK (reconstructed markers) |
| Harshith Six | 126 049 | 504 | 100 | 5.00 | −32 k … 10 k | 9.4 | 1.82 | OK |
| Harshith Seven | 126 207 | 505 | 100 | 5.00 | −31 k … 11 k | 10.4 | 1.87 | OK |
| Harshith Eight | 125 848 | 503 | 100 | 4.92–5.00 | −34 k … 13 k | 6.8 | 1.74 | OK |
| Harshith Nine | 126 101 | 504 | 100 | 5.00 | −36 k … 14 k | 10.8 | 1.64 | OK |
| Omar Zero (0 & 1) | 19 552 / 3 297 | 1628 / 13 | 2 / 1 | — | 10 k … 40 k | 18 | — | **Unusable** (stream dropped; 1628 s of timestamp for 19 k samples) |
| Omar One | 125 319 | 501 | 99 | 5.00 | 6 k … 32 k | 19.9 | 1.95 | OK |
| Omar Two | 125 341 | 501 | 100 | 5.00 | 4 k … 30 k | 20.2 | 1.88 | OK |
| Omar Three | 126 909 | 508 | 100 | 5.00 | 15 k … 57 k | 0.8 | 2.25 | OK, but high DC |
| Omar Four (0,1,2) | 17 926 / 3 004 / 2 856 | 94 / 18 / 12 | 17 / 2 / 2 | 1.6–6.4 | 12 k … **76 k** | 14 | 1.33 | **Unusable** (near rail, irregular markers) |
| Omar Four/Five (0) | 65 596 | 263 | 50 | 5.00 | 8 k … **74 k** | 9.9 | 1.51 | Half session, near rail; ambiguous label (folder "Four/Five") |
| Omar Five | 125 466 | 502 | 100 | 5.00 | −7 k … 5 k | 19.8 | 1.57 | OK |
| Omar Six | 125 564 | 502 | 100 | 5.00–5.04 | −8 k … 11 k | 19.8 | 1.52 | OK |
| Omar Seven | 125 612 | 502 | 100 | 5.00 | −10 k … 11 k | 19.8 | 1.58 | OK |
| Omar Eight | 2 647 | 11 | 25 | 0.06–0.61 | −11 k … 5 k | 15 | 0.81 | **Unusable** (11 s, marker key mashed) |
| Omar Nine | 125 275 | 501 | 100 | 4.94–5.01 | −16 k … 5 k | 18.3 | 1.59 | OK |

\* mean 60 Hz PSD ÷ mean 20–100 Hz PSD, raw signal, first 60 s. >1 means mains dominates the EMG band.
† mean rectified filtered envelope [+0.2, +1.2 s] ÷ [−0.5, −0.1 s], averaged over trials. >1 = real cue-locked activity.

Usable trial count: **Harshith 999 (10 classes)**, **Omar ~699 (7 classes)**. Harshith Two/Three/Four/Five markers are a reconstructed 5 s grid, so their labels are approximate.

### 3.2 Problems and fixes (priority order)

1. **Digit = session confound (critical).** Every digit is its own recording. Your own `confound_control.py` shows 55% on a rest window where chance is 10%. **No accuracy from this dataset can be reported as decoding accuracy.** Fix: interleave all 10 digits (pseudo-random order, e.g. 10 blocks × 10 digits × 10 reps) inside one recording, and do not touch the electrodes between digits. The pipeline is already written to handle this unchanged.
2. **60 Hz contamination.** On most files 60 Hz is 10–20× the EMG band before filtering. A Q=30 notch removes it but the harmonic at 120 Hz is *below* Nyquist (125 Hz) and is not notched. Add a 120 Hz notch, and fix the source: battery-only laptop, no chargers nearby, good BIAS/SRB contact, twisted lead pairs, skin prep (alcohol + abrasive gel), check impedance <10 kΩ before starting.
3. **DC offsets of 30–76 mV (Omar Three/Four).** The Cyton ADS1299 rails at ±187 mV with gain 24; at 76 mV you are losing headroom and the electrode is half-floating. Same fix: impedance check before every session.
4. **Marker validity.** Software markers with ~10 ms jitter are fine for 1 s windows, but Harshith 2/3/4/5 have *reconstructed* markers (no spike to anchor). Either re-record those four or report them as approximate. Going forward, have the stimulus program call `insert_marker` directly (the script already has a comment showing where), rather than a human pressing keys.
5. **Recording hygiene.** Several Omar sessions were restarted (`_0`, `_1`, `_2`) and one folder is named `Four/Five`. Adopt a fixed naming scheme `subject_date_session_block.csv` and log the digit sequence to a sidecar JSON; never encode the label in a folder name.
6. **Sampling rate vs. EMG band.** 250 Hz caps usable EMG at ~110 Hz; facial EMG has meaningful power up to 300–500 Hz. If the Cyton supports it for your setup, record at 500 Hz (BrainFlow allows `board.config_board("~4")` for Cyton = 500 Hz with fewer channels, or use Cyton+Daisy at 125 Hz — worse). Otherwise state the limitation explicitly in the paper.
7. **Trial QC.** No automatic rejection exists. Add: drop epochs where any channel has |amplitude| > 5 × session MAD, or where the packet counter skips (found none in good files, but check per session).
8. **EEG side.** Nothing exists yet. The paper claims a 14-channel saline EEG at "60 Hz" — the Emotiv EPOC family samples at 128 Hz (256 Hz on EPOC X). Check the device and fix the number.

---

## 4. Per-modality classifiers (what to build first, before fusion)

Keep these as the reference points the fusion model must beat.

**EMG branch (exists):** filter → burst epoch → Hudgins-TD + LDA and Riemannian + LogReg. Keep both; also add a linear SVM (RBF SVM is fine too) so the paper's "SVM was best" claim can actually be tested.

**EEG branch (to build):** 
- Filter 1–40 Hz (or 4–40), notch 60, `filtfilt`. Re-reference to common average.
- Epoch [−0.2, +1.5 s] around cue, baseline-correct with the pre-cue 200 ms.
- Features: (a) filter-bank CSP (4–8, 8–13, 13–30 Hz) + LDA, (b) Riemannian + LogReg, (c) EEGNet. Expect 15–30% on 10-class; that is normal and is the point of the comparison.

**Evaluation (both):** session-grouped CV (`GroupKFold` on session id) once interleaved data exists; report accuracy, macro-F1, precision, recall, confusion matrix, and a permutation test (shuffle labels 200×) for chance level.

---

## 5. CNN-LSTM fusion model — full specification

### 5.1 Idea
A 1-D CNN extracts short-time spatial-spectral features from the raw multichannel signal (like a learned filter bank); an LSTM then models how those features evolve across the trial (onset → burst → decay); the final hidden state is classified. For fusion, run one CNN-LSTM branch per modality, concatenate the two trial embeddings, and classify jointly ("late/intermediate fusion"). Ablations = train with each branch alone, and with one branch zeroed out.

### 5.2 Inputs
| Modality | Shape per trial `(C, T)` | Window | Preprocessing |
|---|---|---|---|
| EMG | `(8, 250)` at 250 Hz | [+0.2, +1.2 s] (or [0, 1.5 s] = 375 samples to let the model find onset) | 20–110 bandpass, 60+120 notch, per-channel z-score using **training-set** statistics (not per-epoch — per-epoch z-score removes amplitude information the model needs) |
| EEG | `(14, 192)` at 128 Hz | [0, 1.5 s] | 1–40 bandpass, notch, CAR, per-channel z-score (train stats) |

Both modalities should cover the same time span so the LSTMs see aligned sequences. If EEG and EMG are recorded in separate sessions (as now), fusion is only meaningful at the *class-embedding* level, not trial level — which is a reason to record them simultaneously (Cyton for EMG + Emotiv for EEG, both marked by the same stimulus program).

### 5.3 Architecture (single branch)

```
Input (B, C, T)
│
├─ Conv1d(C → 32, k=7, pad=3)  → BatchNorm1d → ELU         # learned spatial+temporal filters
├─ Conv1d(32 → 64, k=5, pad=2) → BatchNorm1d → ELU
├─ MaxPool1d(2)                                              # T → T/2
├─ Dropout(0.3)
├─ Conv1d(64 → 64, k=3, pad=1) → BatchNorm1d → ELU
├─ MaxPool1d(2)                                              # T → T/4   (EMG: 250→62 steps; EEG: 192→48)
├─ Dropout(0.3)
│
├─ permute → (B, T/4, 64)                                    # time-major for LSTM
├─ LSTM(input=64, hidden=64, layers=1, bidirectional=True)   # 2 layers if data > 2k trials
├─ take last timestep of forward + first of backward → (B, 128)
│   (or mean-pool over time; try both)
├─ Dropout(0.4)
└─ Embedding (B, 128)
```

Parameter count ≈ 60 k per branch — appropriate for ~1 k trials.

### 5.4 Fusion head

```
emg_emb (B,128) ─┐
                 ├─ concat → (B,256) → Linear(256→64) → ELU → Dropout(0.4) → Linear(64→n_classes)
eeg_emb (B,128) ─┘
```

Optional improvement: learned gating `α = sigmoid(Linear(256→1))`, `fused = α·emg + (1−α)·eeg`; the mean α over the test set is itself a reportable "modality contribution" number.

### 5.5 Ablation plan (this is the paper's actual contribution)
| Run | EMG branch | EEG branch | Purpose |
|---|---|---|---|
| A | trained | off | EMG-only CNN-LSTM |
| B | off | trained | EEG-only CNN-LSTM |
| C | trained | trained | fusion |
| D | C, test-time EEG zeroed | | does fusion rely on EEG? |
| E | C, test-time EMG zeroed | | does fusion rely on EMG? |
Plus the classical baselines from §4. Report mean ± std over folds, and a paired test across folds for C vs A.

### 5.6 Training protocol
- Loss: cross-entropy with label smoothing 0.1.
- Optimiser: AdamW, lr 1e-3, weight decay 1e-2, cosine schedule, 100 epochs, batch 32.
- Early stopping on validation macro-F1 (validation = 1 held-out block inside the training folds; never the test fold).
- Augmentation (important at this data size): random time shift ±40 ms, Gaussian noise σ=0.05 of channel std, random channel dropout (p=0.1 per channel), amplitude scale 0.8–1.2.
- Seeds: run 5 seeds per fold; report mean.
- CV: `GroupKFold(5)` by session/block so train and test never share a session.

### 5.7 PyTorch skeleton

```python
import torch, torch.nn as nn

class Branch(nn.Module):
    def __init__(self, n_ch, hidden=64, p=0.3):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(n_ch, 32, 7, padding=3), nn.BatchNorm1d(32), nn.ELU(),
            nn.Conv1d(32, 64, 5, padding=2),   nn.BatchNorm1d(64), nn.ELU(),
            nn.MaxPool1d(2), nn.Dropout(p),
            nn.Conv1d(64, 64, 3, padding=1),   nn.BatchNorm1d(64), nn.ELU(),
            nn.MaxPool1d(2), nn.Dropout(p),
        )
        self.lstm = nn.LSTM(64, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.4)
        self.out_dim = 2 * hidden

    def forward(self, x):                    # x: (B, C, T)
        h = self.cnn(x).permute(0, 2, 1)     # (B, T', 64)
        seq, _ = self.lstm(h)                # (B, T', 2H)
        emb = seq.mean(1)                    # temporal mean-pool (try seq[:, -1] too)
        return self.drop(emb)

class FusionNet(nn.Module):
    def __init__(self, n_emg=8, n_eeg=14, n_classes=10, use_emg=True, use_eeg=True):
        super().__init__()
        self.use_emg, self.use_eeg = use_emg, use_eeg
        self.emg = Branch(n_emg) if use_emg else None
        self.eeg = Branch(n_eeg) if use_eeg else None
        d = (self.emg.out_dim if use_emg else 0) + (self.eeg.out_dim if use_eeg else 0)
        self.head = nn.Sequential(nn.Linear(d, 64), nn.ELU(), nn.Dropout(0.4),
                                  nn.Linear(64, n_classes))

    def forward(self, emg=None, eeg=None):
        embs = []
        if self.use_emg: embs.append(self.emg(emg))
        if self.use_eeg: embs.append(self.eeg(eeg))
        return self.head(torch.cat(embs, 1))
```

Training loop: standard; `model = FusionNet(use_eeg=False)` gives run A, etc. For runs D/E, pass `torch.zeros_like(eeg)` at test time to a model trained with both.

### 5.8 Data loader contract
```
X_emg : float32 (N, 8, T_emg)   z-scored with train-fold stats
X_eeg : float32 (N, 14, T_eeg)  or None
y     : int64   (N,)
groups: int64   (N,)            session/block id for GroupKFold
```
Build this once as an `.npz` per subject so all models read identical trials.

---

## 6. Paper-text fixes spotted while reading
- Word list has "pain" twice and "eat"/"food" overlap: *yes, no, help, pain, eat, drink, wash, toilet, food, pain*. Replace one.
- Participants section says 50 participants × 100 reps; Data-collection says 50 reps; Model section says 10 sessions × 100 trials. Pick one and make every section agree. Current data is 2 subjects.
- "EEG records data at 60 Hz" — verify; Emotiv EPOC = 128 Hz. 60 Hz is the mains frequency you notch out.
- Methodology describes LDA→SVM; code is Hudgins/Riemannian/EEGNet. Align.
- "fourth-order Butterworth 20–100 Hz … cascaded into second-order sections … then forward-backward" — the code uses `butter` + `filtfilt` in (b,a) form, 20–110 Hz. Say 110 or change the code.
- Background B: "60 Hz" typo aside, add the Emotiv sampling-rate citation; "resolutely supported" → "robustly"; fix "Electroencelphalogram" in Index Terms, "converational", "miniscule", "rescourses", "eiththe".
- Citations are a mix of [Willett]-style and [1]-style; unify.
- Add the confound finding to Discussion: it is a real, publishable observation (session fingerprint ≈ 50% on a 10-class task) and it motivates the interleaved protocol.
