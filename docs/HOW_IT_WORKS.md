# How ProjectCIPHER Works — a complete walkthrough

This document explains every stage of the pipeline in plain language: what the
signal is, what each module does to it, why it does it that way, and what the
numbers at the end mean. Read it top to bottom once and the codebase should
hold no mysteries. File references are to `emg_pipeline/`.

---

## 0. The one-paragraph version

When you silently mouth a word, the muscles of your face and jaw still fire in
the pattern of that word, just weakly. Eight electrode pairs on the face pick
up those electrical firings (EMG) as eight voltage traces, 250 numbers per
second each. The pipeline cleans those traces (filters), cuts out the 1.5
seconds after each cue (epoching), throws away broken pieces (QC), and hands
each 8×375 block of numbers to a classifier that learns which digit produces
which pattern. Everything else in the repo exists to make sure that when the
classifier scores 74%, the 74% means what we claim it means.

---

## 1. The signal itself

**What an electrode records.** A muscle contracts when motor neurons fire its
fibers. Each firing produces a tiny voltage wave (~µV to mV) that propagates
to the skin. A surface electrode pair measures the voltage *difference*
between two nearby points, so it mostly sees the muscle directly under it.
Subvocal articulation produces bursts of maybe 20–200 µV — roughly 1.5–2.5×
the resting noise in our recordings (`docs/DATA_AUDIT.md`, "burst" column).

**The eight sites** (and what they do when you speak):
| ch | site | speech role |
|---|---|---|
| 1 | Zygomaticus major | pulls lip corner up/back (vowels like /i/) |
| 2 | Risorius | pulls lip corner sideways |
| 3 | Depressor anguli oris | pulls lip corner down |
| 4 | Levator labii superioris | raises upper lip |
| 5 | Depressor labii inferioris | lowers bottom lip (/f/, /v/) |
| 6 | Masseter | closes the jaw |
| 7 | Anterior digastric | opens the jaw (submental, under chin) |
| 8 | "Stylohyoid" site | really the suprahyoid/submental complex — tongue-floor and hyoid movement |

Different digits use different muscle *sequences* — "one" starts with a lip
narrowing, "two" with the tongue tip, "six" with a jaw-closing fricative — and
that sequence-of-activations is the information every model downstream is
trying to read.

**The numbers on disk.** The OpenBCI Cyton digitizes each channel 250 times a
second and BrainFlow writes a tab-separated CSV: column 0 is a packet counter
(0–255, wrapping), columns 1–8 are the microvolt values, column 22 is a
timestamp, column 23 is the cue marker. One 500-second session ≈ 125,000 rows.

---

## 2. `config.py` — the single source of truth

Every constant lives here: sample rate (250), band edges (20–110 Hz), notch
frequencies (60, 120), epoch window (0–1.5 s), QC thresholds, class names,
test fraction (0.20), and the measured cue period (5.0015 s — see §5).
Nothing else in the package hard-codes a number. This is why one change
propagates everywhere and why the test suite can pin behavior.

---

## 3. `io_brainflow.py` — reading a recording honestly

`read_brainflow_csv()` turns a CSV into a `Recording` object and refuses
files that would poison downstream stages:

- **Fragments** (< 60 s) are rejected — these are the stubs left when a
  stream crashed and restarted.
- **Leading all-zero rows** are trimmed. BrainFlow writes a zero first row;
  after DC removal that row becomes a huge artificial spike (we measured a
  20,583 µV phantom that had been silently creating a fake trial in Eight).
- **Packet drops** are counted from the hardware counter (`diff % 256 != 1`),
  *not* from timestamps — the host clock jitters by up to 70 ms while the
  hardware counter is exact.

`label_from_path()` maps a file to its digit from the deepest class-named
folder, so `Four/Five/...` reads as Five.

**Why it matters:** every corrupted Omar session was caught here, not three
stages later as a mysterious accuracy artifact.

---

## 4. `filters.py` — cleaning the traces

The raw signal is EMG + three contaminants, each removed by a dedicated stage,
always in this order, always on the whole recording (filtering a cut-out epoch
smears artificial ripples from its edges into the data):

1. **DC removal** — subtract each channel's mean. Electrodes sit at a chemical
   half-cell potential of tens of millivolts; the EMG rides on top of it as a
   tiny AC wiggle. (This offset is also a per-session fingerprint — see §10.)
2. **60 Hz notch** — wall power radiates a 60 Hz field that the body picks up
   like an antenna; in our recordings it was 7–20× stronger than the EMG
   itself. A notch is a filter that deletes one narrow frequency: Q=30 gives
   a 2 Hz-wide bite at 60 Hz and leaves neighbors alone.
3. **120 Hz notch** — mains contamination isn't a pure sine; its first
   harmonic at 120 Hz is still below Nyquist (125 Hz = the highest frequency
   250 Hz sampling can represent), so it needs its own notch.
4. **20–110 Hz bandpass (Butterworth, order 4, SOS form)** — keeps the band
   where facial EMG lives. Below 20 Hz is motion artifact, electrode drift,
   and heartbeat; above 110 Hz is too close to Nyquist to trust. "Butterworth"
   = maximally flat in the passband, so amplitudes aren't distorted; "SOS" =
   the filter is applied as a cascade of small stable sections instead of one
   numerically fragile polynomial.

Everything is applied with `sosfiltfilt` — the filter runs forward, then
backward, so the phase shifts cancel and the burst stays exactly where it
happened in time (test: an impulse comes out perfectly symmetric, asymmetry
1.6e-15).

`envelope()` rectifies and low-passes the result into a smooth "how active is
the muscle right now" curve — used by marker repair and QC plots, never fed
to models.

**Verified by:** `tests/test_filters.py` — 60/120 Hz down 104/183 dB, the
40 Hz EMG band untouched (0.03 dB), zero-phase proven.

---

## 5. `marker_repair.py` — trusting the labels

A trial's label is only as good as knowing *when* the cue happened. Four
Harshith sessions recorded zero markers. This module recovers them from the
data itself:

- The stimulus program cues on a fixed grid, so all markers in a session are
  described by two numbers: **period** and **phase**.
- **Period**: least-squares fit across sessions that do have markers revealed
  the true interval is 5.0015 s, not 5.000 — the stimulus timer runs 0.03%
  slow against the Cyton clock. Ignoring that walks the grid 164 ms off
  target by cue 100.
- **Phase**: fold the EMG envelope over the period — 100 repetitions of
  "burst, rest" stack into one average cycle — then slide a mean-subtracted
  burst template along it; the best match is the cue time.
- **Validation**: on the six sessions with real markers, blind reconstruction
  lands within 44 ms worst-case (mean 21 ms) of the truth. For a 1.5 s window
  that error is negligible.
- **Refusals**: if the file has packet drops or a broken sample rate, the
  grid assumption is invalid and the module returns "unreliable" rather than
  guessing (Omar Zero/Four).

---

## 6. `epoching.py` + `qc.py` — cutting trials and discarding broken ones

`cut()` slices the filtered recording into `(trial, 8, 375)` blocks: 1.5 s
starting at each marker. The window starts *at* the cue (not at the burst)
so models can also learn reaction-time/onset shape.

`trial_mask()` then rejects trials where:
- any channel's **peak exceeds 5× the median trial peak** for that session —
  a relative rule, because a genuine burst is legitimately 10–50× the resting
  floor, so an absolute threshold would delete real speech;
- a channel is **flat** (std < 0.5 µV — the electrode fell off);
- markers arrive **< 4.5 s apart** (double-fire);
- a **packet drop** falls inside the window.

Total damage across both subjects: 14 of 1,698 trials (0.8%), all amplitude,
each one plotted and visually confirmed in `results/qc/`. Every rejection
reason for every trial (kept or dropped) is stored in the cache, so the
exclusions are auditable forever.

---

## 7. `dataset.py` — the cache and the rules of evidence

`build_subject()` runs §3–6 over every file and writes one `.npz` per subject
containing the trials, labels, session ids, within-session order, QC audit
trail, and provenance metadata. Every model reads this identical cache, so
comparisons are apples-to-apples and a full rebuild is reproducible from raw
CSVs in one command.

Three rules of evidence are enforced *structurally* here:

- **The sealed test split.** The last 20% (in time) of every session is
  marked `test` at cache-build time. `folds()` raises an exception if any
  sealed row is ever handed to cross-validation. The sealed set was evaluated
  exactly once (Task 11) after all decisions were frozen — that is why the
  final numbers are trustworthy.
- **Normalization uses training statistics only.** `Normalizer` z-scores each
  channel with the mean/std of the *training fold*, then applies those same
  numbers to validation/test. Computing them on everything would leak
  information; computing them per-epoch (the old code's mistake) erases the
  amplitude differences that carry class information.
- **Fold modes match the data's structure.** `blocked` = temporal fifths
  within each session (the best possible honesty when each digit is its own
  session); `session` = GroupKFold on session id (the real protocol, waiting
  on interleaved recordings).

---

## 8. The classical models — `features.py` + `classical.py`

Classical ML can't eat 3,000 raw numbers per trial; it needs each trial
summarized into a short descriptive vector first.

- **Hudgins time-domain set** (the 1993 standard for EMG): per channel, mean
  absolute value and RMS (how strong), waveform length (how wiggly), zero
  crossings and slope-sign changes (how fast it wiggles). 40 numbers/trial.
- **AR(4)**: coefficients of a tiny "predict the next sample from the last
  four" model per channel — a compact spectral shape descriptor. +32.
- **Bandpower**: log power in four sub-bands of 20–110 Hz. 32.
- **Riemannian tangent space** (the best): compute the 8×8 covariance matrix
  of each trial — which channels are active and *which move together*, i.e.
  muscle coordination — then map these matrices into a flat space where
  ordinary classifiers work, using geometry that respects what covariance
  matrices are. 36 numbers/trial. Coordination between articulators is
  exactly what distinguishes digits, which is why this wins.

The classifiers (`classical.py`) are standard scikit-learn: LDA, SVMs, random
forest, MLP, logistic regression, a soft-voting ensemble, and the paper's
"LDA to 9 components → SVM" made testable. Winner across the board:
**Riemannian + LDA(9)→SVM** — 74.4% Harshith (10 classes), 90.0% Omar (7).

---

## 9. The deep model — `cnn_lstm.py` + `train_deep.py`

The CNN-LSTM skips hand-made features and learns its own, in two stages that
mirror the physiology:

- **CNN (3 conv layers):** slides small learned patterns across all 8
  channels simultaneously. Layer 1's 32 filters learn things like "burst
  starting on the jaw channels" or "50–80 Hz activity on the lip channels" —
  a learned filter bank. Pooling steps compress 375 time steps to 93, each
  now a 64-number description of a 72 ms window of muscle activity
  (the conv stack's receptive field), one every 16 ms.
- **BiLSTM:** reads that 93-step sequence in both directions, tracking how
  the activation pattern *unfolds* — lips-then-jaw vs jaw-then-lips is the
  difference between digits. Its outputs are averaged into one 128-number
  trial embedding, and a small classifier head maps that to 10 digits.

~100k parameters, deliberately small for ~800 training trials. Training
(`train_deep.py`): AdamW, cosine schedule, label smoothing, early stopping on
validation F1, and augmentation (time shifts, noise, channel dropout,
amplitude scaling) that teaches invariance to exactly the nuisances real
sessions have. The augmentation is likely why the CNN-LSTM *gained* on the
sealed test (+4.5 Harshith) while the drift-sensitive covariance features
lost a little.

The `Branch` class exposes its embedding size so a second branch (EEG) can be
concatenated later — the fusion model is already architecturally provided for.

---

## 10. The confound — why we don't fully believe our own accuracy

Every digit was recorded as its own session. That means "which digit?" and
"which recording session?" are the same question, and a classifier can answer
the second one using things that have nothing to do with speech: each
session's unique electrode DC offsets, impedance, noise floor.

`confound.py` measures this directly, three ways, same model, same folds:

| window | Harshith | Omar | chance |
|---|---|---|---|
| burst (real trials) | 60.5% | 82.6% | 10 / 14.3% |
| **rest** (no speech at all) | 37.2% | 49.1% | " |
| **DC offsets only** | **100%** | **100%** | " |

A window with no speech in it still classifies at 3–4× chance, and the DC
fingerprint alone is perfect. Therefore only the **burst-minus-rest gap**
(23.3 pts Harshith, 33.5 Omar) is defensible evidence of decoding. This is
stated in `results/FINAL.md` and must be stated in the paper. The fix is not
in software — it's re-recording with all digits interleaved in each session,
which is what Task 12 is waiting for.

---

## 11. Evaluation — `evaluate.py`, `train_classical.py`, `results/`

- Metrics: accuracy, macro precision/recall/F1, confusion matrices, reported
  as mean ± sd over 5 folds (and 5 seeds for the deep model).
- **Permutation test**: shuffle the labels 200 times and re-run the whole CV;
  the 95th percentile of those scores (11.7% Harshith, 16.6% Omar) is the
  empirical "could be luck" line. Every real result clears it by ≥ 38 points.
- **Sealed test, run once:** Harshith 80.0% (CNN-LSTM) / 72.5% (classical);
  Omar 91.4% / 87.9%. All within ~2–5 points of CV → the models are not
  overfit to the CV loop. They still stand on the session floor of §10.

---

## 12. The tests — what 63 green checkmarks actually guarantee

`tests/` pins, among other things: the filter attenuations and zero-phase
property; fragment/zero-row/packet-wrap handling; marker reconstruction error
against ground truth; QC behavior on synthetic artifacts; that the sealed
split is the temporal tail of every session; that CV structurally cannot see
it; that normalization stats don't move; that vectorized features equal their
reference implementations to 1e-6; and the deep model's shapes, parameter
count, and EEG-input readiness; and, since Task 13, that the recorder's cue
list is balanced and never repeats three times, its jitter stays inside
period ± jitter, and its sidecar labels round-trip against the markers the
board actually received. `pytest` in the repo root re-proves all of it in
well under a minute.

---

## 13. Glossary

**EMG** — voltage from muscle activity. **Epoch/trial** — one cut-out window
of signal around one cue. **Marker** — the recorded timestamp of a cue.
**Notch filter** — deletes one narrow frequency. **Bandpass** — keeps one
range of frequencies. **Nyquist** — half the sample rate; the highest
representable frequency. **Zero-phase (filtfilt)** — filtering that doesn't
shift events in time. **DC offset** — a constant voltage an electrode sits
at. **Covariance matrix** — which channels are strong and which co-activate.
**Riemannian tangent space** — a mathematically correct way to flatten
covariance matrices for ordinary classifiers. **Fold / cross-validation** —
rotating which slice of data is held out, to estimate generalization.
**Sealed test set** — data untouched by every decision, spent on one final
measurement. **Permutation test** — re-running with shuffled labels to find
the score luck alone achieves. **Session confound** — when class identity is
entangled with recording-session identity. **LDA** — classifier drawing
straight boundaries; also a supervised dimensionality reducer. **SVM** —
classifier maximizing the margin between classes. **CNN** — network learning
local patterns via sliding filters. **LSTM** — network reading a sequence in
order with memory. **Augmentation** — training on perturbed copies so the
model ignores nuisances.
