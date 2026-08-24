# Code reference — every Python file in the repo

Generated 24 Aug 2026 by reading the source, not the prose. Where this file and
`docs/HOW_IT_WORKS.md` disagreed, the code won and the disagreement is listed
under [Doc drift](#doc-drift) at the bottom rather than quietly reconciled.

Covers all **28** files reported by `git ls-files "*.py"`: 15 in
`emg_pipeline/`, 4 in `scripts/`, 9 in `tests/`.

- [Data flow](#data-flow)
- [File inventory](#file-inventory)
- [`emg_pipeline/`](#emg_pipeline)
- [`scripts/`](#scripts)
- [`tests/`](#tests)
- [Every config constant](#every-config-constant)
- [Marker codes](#marker-codes)
- [Cache `.npz` keys](#cache-npz-keys)
- [`results/` artifacts](#results-artifacts)
- [Every CLI command](#every-cli-command)
- [Doc drift](#doc-drift)

---

## Data flow

```
   $CIPHER_DATA/<Subject>_Recording*/**/*.csv        scripts/recorder.py  (new sessions)
   (BrainFlow-RAW, 24 tab-separated columns)         writes CSV + <stem>.cues.json sidecar
                     |                                            |
                     |<-------------------------------------------+
                     v
   io_brainflow.read_brainflow_csv(path, min_seconds=60)
   -> Recording(signals (8,N) uV, markers (M,) sample idx, timestamps,
                packet_drops, sr_est, packet_drop_idx, notes)
   rejects: <24 cols, <60 s; trims leading all-zero-EMG rows
                     |
   dataset.discover(root): per class label, the longest CSV that reads cleanly
   (label comes from the deepest class-named FOLDER -- io_brainflow.label_from_path)
                     |
                     v
   filters.emg_filter(rec.signals)          <-- ALWAYS on the continuous record
   remove_dc -> notch 60 -> notch 120 -> Butterworth 20-110 Hz order 4 (SOS)
   every stage sosfiltfilt => zero phase, bursts do not move in time
                     |
   marker_repair.repair(rec)
   recorded markers if validate_markers() passes, else a grid rebuilt from
   (period, phase): period least-squares-fitted from this session's markers or
   the C.CUE_PERIOD_S prior; phase = matched filter on the folded envelope
   returns "recorded" | "reconstructed" | "low_confidence" | "unreliable"
                     |
                     v
   epoching.cut(xf, markers, C.EPOCH)  ->  (n, 8, 375)  = [0, 1.5 s] after cue
                     |
   qc.trial_mask(...)  ->  keep (n,) bool, counts dict, reason (n,) str
   amplitude > 5x median peak | flat channel | IMI < 4.5 s | packet drop inside
                     |
                     v
   dataset.build_subject(name)  ->  cache/<subject>.npz
   X y session order split | qc_keep qc_reason qc_session qc_order | meta
                     |
       split == "test": LAST 20 % in time of EVERY session
       |                                              \
       |  SEALED. Read only by --final-test.           \  split == "train"
       |                                                v
       |                            dataset.folds(y, session, order, mode, split=)
       |                            blocked (temporal fifths) | session (GroupKFold)
       |                            raises ValueError if a sealed row is handed in
       |                                                |
       |                        +-----------------------+-----------------------+
       |                        |                                               |
       |            features.FEATURE_SETS / features.Riemann          dataset.Normalizer
       |            classical.make(name, n_classes)                   cnn_lstm.CNNLSTM
       |            emg_pipeline.train_classical                      emg_pipeline.train_deep
       |                        |                                               |
       |                        +-----------------------+-----------------------+
       |                                                |
       +----------------------------------------------->+
                                                        v
                        evaluate.metrics / summarize / permutation_chance /
                        print_cm / save   ->   results/*.json, *.md, *.pt

   confound.py runs OUTSIDE this path: it re-reads the CSVs, re-cuts BURST /
   REST / DC-only windows, applies NO QC, and keeps the first 80 % of each
   session's epochs itself. That is why its BURST row is close to, but not the
   same as, the hudgins/lda cell of the sweep.
```

---

## File inventory

| # | file | role | direct tests |
|---|---|---|---|
| 1 | `emg_pipeline/__init__.py` | package docstring only | — |
| 2 | `emg_pipeline/config.py` | every constant | (read by all) |
| 3 | `emg_pipeline/io_brainflow.py` | CSV -> `Recording` | `test_io.py` |
| 4 | `emg_pipeline/filters.py` | the filter chain | `test_filters.py` |
| 5 | `emg_pipeline/marker_repair.py` | validate / rebuild the cue grid | `test_marker_repair.py` |
| 6 | `emg_pipeline/epoching.py` | markers -> windows | none (indirect) |
| 7 | `emg_pipeline/qc.py` | trial rejection + reasons | `test_qc.py` |
| 8 | `emg_pipeline/dataset.py` | cache, sealed split, folds, normalizer | `test_dataset.py` |
| 9 | `emg_pipeline/features.py` | Hudgins / AR / bandpower / envelope / Riemann | `test_features.py` |
| 10 | `emg_pipeline/classical.py` | sklearn model factory | none |
| 11 | `emg_pipeline/train_classical.py` | classical sweep + sealed test | none |
| 12 | `emg_pipeline/evaluate.py` | metrics, permutation chance | none |
| 13 | `emg_pipeline/confound.py` | burst vs rest vs DC control | none |
| 14 | `emg_pipeline/cnn_lstm.py` | `Branch` + `CNNLSTM` | `test_cnn_lstm.py` |
| 15 | `emg_pipeline/train_deep.py` | deep training loop | none |
| 16 | `scripts/audit_data.py` | per-CSV usability table | none |
| 17 | `scripts/build_cache.py` | build one `.npz` per subject | none |
| 18 | `scripts/plot_dropped.py` | draw every QC rejection | none |
| 19 | `scripts/recorder.py` | cued recording (Cyton/BrainFlow) | `test_recorder.py` |
| 20 | `tests/__init__.py` | empty package marker | — |
| 21 | `tests/test_io.py` | 6 tests, synthetic CSVs | — |
| 22 | `tests/test_filters.py` | 5 tests, synthetic tones | — |
| 23 | `tests/test_marker_repair.py` | 16 tests, real data + synthetic | — |
| 24 | `tests/test_qc.py` | 5 tests / 8 cases | — |
| 25 | `tests/test_dataset.py` | 5 tests, needs the cache | — |
| 26 | `tests/test_features.py` | 5 tests, needs the cache | — |
| 27 | `tests/test_cnn_lstm.py` | 10 tests, needs torch | — |
| 28 | `tests/test_recorder.py` | 6 tests, `FakeBoard` | — |

Six package modules have **no direct test file**: `epoching.py`, `classical.py`,
`evaluate.py`, `train_classical.py`, `train_deep.py`, `confound.py`. They are
exercised only through the modules that call them.

---

## `emg_pipeline/`

### 1. `emg_pipeline/__init__.py`

One docstring line, `"""ProjectCIPHER EMG silent-speech decoding pipeline."""`.
No imports, no re-exports: every module is imported by its full path, so
importing the package costs nothing and there is no import-order trap.

---

### 2. `emg_pipeline/config.py`

**Purpose.** The only place a number lives. Sits at the root of the data flow:
every other file imports it as `from . import config as C` and reads constants
off it, so a change to a band edge or a window propagates everywhere and the
test suite can pin behaviour to it. No functions, no classes — module-level
constants only, plus three environment-variable overrides.

**Public surface.** 35 constants; see [Every config constant](#every-config-constant)
for the full table with values and readers. Three are computed rather than
typed: `CLASS_IDX` (from `CLASSES`), `EPOCH_LEN` = 375, `BURST_LEN` = 250.
Three read the environment: `DATA_ROOT` (`$CIPHER_DATA`), `CACHE_DIR`
(`$CIPHER_CACHE`), `RESULTS_DIR` (`$CIPHER_RESULTS`).

**Why it exists.** Two of the three defects in `docs/DATA_AUDIT.md` were
constants that had been typed into more than one place and then diverged (the
5.000 s cue grid, the 58–62 Hz mains window). Centralising them makes the
divergence impossible and makes an ablation a one-line environment change
(`CIPHER_CACHE=cache_burst` is how the burst-window deep ablation was run).

**Config constants read:** all of them, by definition.

**Tests:** no dedicated file. Every test module imports it and asserts against
it rather than against literals, which is what keeps the constants honest.

**Sharp edges.** `DATA_ROOT` is resolved at import time, so setting
`CIPHER_DATA` after `emg_pipeline` is imported has no effect. `MARKER_CODES` is
the only mutable object in the file (a dict) — treat it as read-only.

---

### 3. `emg_pipeline/io_brainflow.py`

**Purpose.** The gate between disk and everything else: turns one BrainFlow-RAW
tab CSV into a typed `Recording` and refuses files that would silently poison a
later stage. First stage of the data flow; everything downstream assumes a
`Recording` is well-formed.

#### `Recording` (dataclass)
Fields: `path`, `signals` (8, N) float64 µV, `markers` (M,) sample indices of
nonzero marker rows, `timestamps` (N,), `packet_drops` int, `sr_est` float,
`packet_drop_idx` (K,) int, `notes` list. Properties: `n` = number of samples,
`duration_s` = `n / C.SR`.
*What:* one recording, already split into the columns the pipeline cares about.
*Why:* the marker column is stored as **indices**, not as a boolean mask or raw
values, because every consumer wants "where were the cues" and nobody
downstream should be re-deriving that from column 23 (a CLAUDE.md hard rule).
`duration_s` deliberately uses the nominal rate, not `sr_est`, so a session with
a broken host clock still reports a comparable duration.

#### `read_brainflow_csv(path, min_seconds=60.0) -> Recording`
*Takes:* a path and a minimum length. *Returns:* a `Recording`. *Raises:*
`ValueError` for fewer than `C.N_COLS` columns or a file shorter than
`min_seconds`.
*What:* parses the CSV (`sep="\t"`, `comment="%"` so OpenBCI GUI headers are
skipped, `dropna(how="all")` so a trailing blank line is not an all-NaN row),
trims leading rows where all 8 EXG channels are exactly 0, then slices out
signals, markers, timestamps, and counts packet drops.
*Why:* three specific failures. (a) Leading all-zero rows are amplifier
settling; `remove_dc()` later turns each into an impulse the size of the
channel's DC offset, which rings through the notches — so they are cut before
anything indexes samples. (b) Packet drops are counted from the hardware
counter, `(np.diff(pkt) % 256) != 1`, **not** from timestamps, because the host
clock jitters while the counter is exact. (c) The `min_seconds` guard rejects
the stubs left by a crashed stream, which is how every unusable Omar file was
caught at read time instead of surfacing as an accuracy mystery.

#### `label_from_path(path) -> str | None`
*Takes:* a path. *Returns:* the **deepest** path component that is in
`C.CLASSES`, or `None`.
*What:* recovers a class label from the folder tree.
*Why:* deepest-wins so an ambiguous `Four/Five/...` folder reads as `Five`.
This is also the function that makes labelling fragile — see sharp edges.

**Config constants read:** `N_COLS`, `EMG_COLS`, `PKT_COL`, `TS_COL`,
`MARK_COL`, `SR`, `CLASSES`.

**Tests (`tests/test_io.py`, 6):** `test_valid_file_parses` (shape, dtype,
marker count, `sr_est`, GUI header + trailing blank line),
`test_wrong_column_count_raises`, `test_fragment_raises`,
`test_packet_wrap_is_not_a_drop` (255->0 is legal),
`test_skipped_packet_is_a_drop`, `test_leading_zero_rows_are_dropped`.

**Sharp edges.**
- `label_from_path` returns `None` for any file not under a class-named folder
  — which is exactly what `scripts/recorder.py` now produces. `dataset.discover()`
  skips such files entirely, so **interleaved sessions are invisible to the
  cache builder until Task 12 teaches it to read the sidecar**.
- `sr_est` is `NaN` when the timestamp span is zero; callers must use
  `np.isfinite` (both `marker_repair` and `repair`'s reliability guard do).
- `markers` carries indices only. Marker *values* are not retained, so the
  recorder's control codes (>= 90) are indistinguishable from cues at this
  layer; `scripts/recorder.py` re-reads the marker column itself for its
  cross-check.

---

### 4. `emg_pipeline/filters.py`

**Purpose.** Cleans a whole recording, always before epoching. Stage two of the
data flow, and the only place filter design happens.

#### `remove_dc(x)`
*Takes/returns:* array, last axis is time. Subtracts the per-channel mean.
*Why:* electrodes sit at a half-cell potential of tens of mV; the EMG is a µV
wiggle on top. That offset is also the per-session fingerprint the confound
control exploits.

#### `notch(x, f0, q=C.NOTCH_Q)`
*Takes:* signal, centre frequency, Q. *Returns:* filtered copy.
*What:* `iirnotch` then `tf2sos`, applied with `sosfiltfilt`.
*Why:* `iirnotch` returns 2nd-order `(b, a)`; converting to SOS keeps every
stage of the chain in one representation and avoids the numerically fragile
polynomial form. `Q=30` at 60 Hz is a 2 Hz-wide bite — narrow enough to leave
the EMG band alone.

#### `bandpass(x, band=C.BAND, order=C.BAND_ORDER)`
Butterworth, `output="sos"`, `sosfiltfilt`.
*Why:* Butterworth is maximally flat in the passband so amplitudes (which carry
class information) are not distorted; SOS instead of `(b, a)` because a
4th-order bandpass as a single polynomial is numerically unstable.

#### `emg_filter(x)`
*Takes:* `(channels, samples)`. *Returns:* filtered float64 copy.
*What:* the whole chain — DC, notch 60, notch 120, bandpass — in that order.
*Why:* this is the one function the pipeline calls; the order is fixed here so
no caller can reorder it. Notches run before the bandpass so mains is gone
before the passband edges shape anything.

#### `envelope(x_filtered, lp=C.ENV_LP)`
Rectify, then 2nd-order Butterworth low-pass at `C.ENV_LP`, zero-phase.
*Why:* a smooth "how active is this muscle now" curve for marker repair, QC and
plots. Never fed to a model — it throws away the frequency content the models
use.

#### `mains_ratio(x, seconds=60)`
*Returns:* per-channel 60 Hz power / 20–100 Hz power over the first `seconds`.
*Why:* a diagnostic that must work on raw **and** filtered signals, so the
numerator window is `±C.MAINS_METRIC_HALF_BW` (0.5 Hz) — narrow enough to sit
inside the notch. The old ±2 Hz window averaged in shoulder bins the notch
barely touches and floored the metric near 0.3 no matter how clean the signal.

#### `plot_chain(rec, out=None, nperseg=2048)`
*Returns:* the written path (default `results/filter_check.png`). Raw vs
filtered Welch PSD for one `Recording`. Diagnostic only; matplotlib is imported
lazily so the module stays importable without a display stack.

**Config constants read:** `NOTCH_Q`, `NOTCHES`, `BAND`, `BAND_ORDER`, `SR`,
`ENV_LP`, `MAINS_METRIC_HALF_BW`, `RESULTS_DIR`, `CLASSES`.

**Tests (`tests/test_filters.py`, 5)** — 60 s of white noise with four planted
tones, Welch at `nperseg=4096`: `test_mains_and_harmonic_attenuated`
(> 40 dB required; measured 104.3 / 183.4 dB), `test_passband_tone_survives`
(40 Hz loses 0.03 dB), `test_drift_attenuated` (5 Hz down 101 dB),
`test_output_is_zero_mean`, `test_impulse_response_is_symmetric` (zero-phase;
measured asymmetry 1.6e-15).

**Sharp edges.** `sosfiltfilt` doubles the effective filter order and needs a
signal several times longer than the filter's transient — fine for a whole
recording, wrong for a 375-sample epoch, which is why filtering an epoch is a
CLAUDE.md hard rule violation. `mains_ratio` only looks at the first 60 s.

---

### 5. `emg_pipeline/marker_repair.py`

**Purpose.** Decides *when* each cue happened, which is the whole basis of a
trial's label. Sits between filtering and epoching. Four Harshith sessions
recorded no markers at all; this module reconstructs their grid from the EMG
itself and validates the ones that were recorded.

Module constants: `TEMPLATE_ON` = 0.20 s, `TEMPLATE_OFF` = 1.20 s (the burst
template window, in samples), `BIAS_SAMPLES` = 0 (residual lag correction; it
was 10 samples before the matched-filter fix).

#### `period_from_markers(rec) -> float | None`
*Takes:* a `Recording`. *Returns:* cue period in samples, or `None`.
*What:* least-squares fit of marker index against sample index; rejects the fit
if there are fewer than `C.PERIOD_FIT_MIN_MARKERS` markers, if the RMS residual
exceeds `C.PERIOD_FIT_MAX_RESID_S`, or if the slope lands more than
`C.PERIOD_FIT_TOL_FRAC` from the prior.
*Why:* recorded markers are program-emitted and sit on a straight line to a
0.4-sample RMS residual, so the slope **is** the interval — no constant assumed.
The three rejections are what separate a program grid from keypresses.

#### `estimate_period(rec, use_markers=True) -> float`
Fitted period if available, else `C.CUE_PERIOD_S * _sample_rate(rec)`.
*Why:* `use_markers=False` forces the prior — the path a marker-less session
actually takes — so tests can grade reconstruction without letting the estimate
see the answer.

#### `fold_envelope(rec, period) -> (fold, P)`
Median-normalised envelope averaged over one cue period, channel-meaned.
*Why:* ~100 repetitions of "burst, rest" stack into one clean cycle. Cycle
starts are rounded from a float multiple of the period so a non-integer
interval does not accumulate drift across the record.

#### `estimate_phase(rec, period) -> (phase, confidence)`
FFT cross-correlation of the fold against a **mean-subtracted** boxcar
template; confidence is burst-window mean over whole-period mean.
*Why:* mean subtraction makes it a proper matched filter. Correlated against a
raw boxcar the match is dominated by the fold's DC level, so its peak tracked
burst *duration* (which varies ~0.5 s between digits) instead of burst onset
(stable to 0.1 s).

#### `grid_markers(n_samples, period, phase) -> ndarray[int]`
`np.arange(phase, n - period, period).round()`.
*Why:* generating from a float `arange` and rounding once per element, rather
than accumulating an integer step, is what keeps 100 cues from walking off by
164 ms.

#### `validate_markers(rec) -> dict`
Keys: `ok`, `n`, `imi_med`, `imi_min`, `imi_max`, `irregular`, `first` (or
`ok`/`reason` when fewer than 2 markers). `ok` requires zero intervals outside
`[C.QC_MIN_IMI_S, 1.1 * C.CUE_PERIOD_S]` **and** at least 50 markers.

#### `repair(rec, force=False, period=None) -> (markers, info)`
*Returns:* marker sample indices and an info dict whose `source` is one of
`"recorded"`, `"reconstructed"`, `"low_confidence"`, `"unreliable"`.
*What:* uses real markers when they validate; otherwise rebuilds the grid.
Refuses (empty array, `"unreliable"`) when the file has any packet drops or a
sample rate more than 2 Hz off nominal.
*Why:* the grid assumption is that the record is continuous — a stream gap
invalidates it, so the module returns nothing rather than a plausible-looking
lie (this is what excludes Omar Zero/Four). `low_confidence` is still *returned*
rather than refused, because a weak fold is the best estimate available and
`dataset.py` prints a warning instead of silently trusting it.

**Config constants read:** `SR`, `CUE_PERIOD_S`, `PERIOD_FIT_MIN_MARKERS`,
`PERIOD_FIT_MAX_RESID_S`, `PERIOD_FIT_TOL_FRAC`, `QC_MIN_IMI_S`,
`MARKER_CONF_MIN`.

**Tests (`tests/test_marker_repair.py`, 16).** Against `$CIPHER_DATA` (skipped
when absent), tolerance 150 ms and confidence ≥ 1.4:
`test_reconstruction_matches_real_markers`, `test_reconstruction_bias_is_small`,
`test_first_marker_phase_within_tolerance`,
`test_plain_force_call_also_within_tolerance`,
`test_recorded_markers_are_used_unless_forced`,
`test_period_fitted_from_markers_matches_blind_estimate`,
`test_period_is_not_a_whole_number_of_samples`,
`test_period_fit_rejects_irregular_markers`,
`test_period_fit_rejects_too_few_markers`,
`test_markerless_sessions_reconstruct_confidently`,
`test_omar_broken_sessions_are_unreliable`. Synthetic (always run):
`test_synthetic_grid_is_recovered`, `test_low_confidence_grid_is_flagged_but_returned`,
`test_packet_drops_make_reconstruction_unreliable`,
`test_validate_markers_flags_double_press`,
`test_grid_markers_does_not_accumulate_rounding_drift`.

**Sharp edges.** `repair()` runs `emg_filter` over the whole recording every
time it reconstructs, so it is the expensive step in any loop that calls it per
class. A single packet drop anywhere in a marker-less session makes the whole
session unusable. `validate_markers`'s `ok` needs ≥ 50 markers, so a short but
perfectly good session always takes the reconstruction path.

---

### 6. `emg_pipeline/epoching.py`

**Purpose.** Turns marker sample indices into fixed-length windows. The
narrowest module in the package: one function, no state.

#### `cut(x, markers, window=C.EPOCH) -> (X, kept)`
*Takes:* `(ch, N)` **filtered** signal, marker indices, a `(start, stop)` window
in seconds relative to the marker. *Returns:* `X` `(trials, ch, L)` float32 and
`kept`, the marker indices that actually fitted.
*What:* slices `[marker + start*SR, marker + start*SR + L)` for every marker,
skipping any window that would run off either end.
*Why:* returning `kept` alongside `X` is the point — QC's inter-marker-interval
rule and every later "which cue was this" question need the marker that produced
each row, and dropping edge windows silently would misalign them. float32
because the cache stores millions of samples and the models consume float32.

**Config constants read:** `EPOCH`, `SR`.

**Tests:** none directly. Exercised through `dataset.build_subject`,
`confound.load_window`, `scripts/plot_dropped.py`, and the cache-shape
assertions in `tests/test_dataset.py`.

**Sharp edges.** When no marker fits, `np.asarray([])` gives shape `(0,)` — not
`(0, ch, L)` — so callers must check `len(ep)` before indexing axis 2. This is
exactly the crash `confound.py` had to guard against for Omar Zero/Four. The
window is not centred on the burst: it starts *at* the cue, so the model also
sees reaction-time and onset shape.

---

### 7. `emg_pipeline/qc.py`

**Purpose.** Rejects broken trials after epoching and explains every decision.
Module constants: `RULE_ORDER = ("amplitude", "flat", "imi", "packet")` (both
evaluation order and reason precedence) and `REASON_OK = "ok"`.

#### `trial_mask(X, markers, x_filtered=None, packet_drop_idx=None) -> (keep, counts, reason)`
*Takes:* `(n, ch, L)` epochs, the marker index per epoch, and optionally the
packet-drop indices. *Returns:* `keep` `(n,)` bool, `counts` dict cause ->
number removed, `reason` `(n,)` `<U9` naming the cause for **every** trial
(`"ok"` for survivors).
*What:* four rules — per-channel peak above `C.QC_PEAK_MULT` × the session's
median trial peak; any channel with std below `C.QC_FLAT_UV`; inter-marker
interval below `C.QC_MIN_IMI_S`; a packet drop landing inside the window.
*Why:* the amplitude rule is relative to the other trials of the same session,
not to the noise floor, because a genuine EMG burst is 10–50× the resting noise
and an absolute threshold would delete real speech. The `reason` array exists so
nothing is dropped silently: a trial can trip several rules, and recording the
first in `RULE_ORDER` is what makes the strings agree exactly with `counts`.

**Config constants read:** `QC_PEAK_MULT`, `QC_FLAT_UV`, `QC_MIN_IMI_S`, `SR`.

**Tests (`tests/test_qc.py`, 5 functions / 8 cases):**
`test_reason_length_dtype_and_vocabulary`, `test_clean_session_is_all_ok`,
`test_each_rule_names_itself` (parametrised over all four causes),
`test_reason_agrees_with_keep_and_counts`,
`test_first_rule_in_order_wins_when_a_trial_trips_two`.

**Sharp edges.** `x_filtered` is accepted and **never used** — callers pass it
(`dataset.py`, `plot_dropped.py`) but it has no effect. The median-peak
threshold is computed within the array handed in, so QC on a subset of a session
is not the same as QC on the whole session. `markers` must be the `kept` array
from `cut()`, not the original marker list, or the IMI rule tests the wrong
gaps.

---

### 8. `emg_pipeline/dataset.py`

**Purpose.** Builds the cache every model reads, and is where the three rules of
evidence (sealed split, train-only normalisation, structure-aware folds) are
enforced structurally rather than by convention.

#### `discover(subject_dir) -> dict[label, Recording]`
Per class label, the CSV with the most samples that reads cleanly.
*Why:* the trees contain retries and fragments of the same digit; longest-clean
is a deterministic rule that needs no manual curation. Files whose path has no
class folder are skipped outright.

#### `build_subject(name, out_dir=C.CACHE_DIR, min_trials=50) -> (X, y, sess, order, split, meta)`
*What:* runs discover -> repair -> `emg_filter` -> `cut` -> `trial_mask` per
class, concatenates the survivors, seals the last `C.TEST_FRAC` of each session
in time, and writes `cache/<name>.npz`.
*Why:* one cache for every model makes comparisons apples-to-apples and a
rebuild reproducible from raw CSVs in one command. The QC audit trail
(`qc_keep`/`qc_reason`/`qc_session`/`qc_order`) covers **every epoched trial**,
not just survivors, so a rejection can be re-cut and looked at years later —
`X[k]` is qc row `np.flatnonzero(qc_keep)[k]`, asserted at build time.
Normalisation is deliberately *not* done here: doing it once over the whole
cache would leak validation statistics into training.

#### `load_subject(name, cache_dir=C.CACHE_DIR) -> (X, y, session, order, split, meta)`
Raw read of the `.npz`, `meta` parsed back from JSON.

#### `train_test(name) -> (train_tuple, test_tuple, meta)`
Each tuple is `(X, y, session, order, split)`.
*Why:* the `split` column travels with each portion so callers can hand it
straight to `folds()`, which then refuses to build a fold out of a sealed trial.
This is the only supported way to touch the test rows.

#### `Normalizer` — `fit(X)`, `transform(X)`, `fit_transform(X)`
Per-channel z-score using mean/std over `(trials, time)`.
*Why:* fitted on the training fold only and applied unchanged to
validation/test. Per-epoch normalisation (the old code's mistake) erases the
amplitude differences that carry class information; whole-dataset statistics
leak.

#### `folds(y, session, order, mode="blocked", n_splits=5, split=None)`
*Returns:* a generator of `(train_idx, test_idx)`; **raises `ValueError`
eagerly** if `split` is given and any row is `"test"` (or if lengths disagree).
*Modes:* `blocked` = `n_splits` temporal blocks within each session, the honest
option while every class is its own session; `session` = `GroupKFold` on session
id, the real protocol once classes are interleaved; `stratified` = leaky, kept
for reference only.
*Why:* the guard is checked at call time, not on first iteration, so a caller
cannot get half a run in before the seal fires. `_folds` holds the generator so
`folds` itself can raise before any yielding happens.

#### `stats(name, cache_dir=C.CACHE_DIR) -> dict`
Prints and returns trials per class per split. Counts sealed rows without ever
returning `X[test]`, so it is safe before the final test.
`python -m emg_pipeline.dataset [subject ...]` runs it.

**Config constants read:** `CACHE_DIR`, `DATA_ROOT`, `SUBJECTS`, `CLASSES`,
`CLASS_IDX`, `TEST_FRAC`, `MARKER_CONF_MIN`, `SEED`.

**Tests (`tests/test_dataset.py`, 5, skipped without a built cache):**
`test_test_block_is_the_last_fraction_of_every_session`,
`test_blocked_folds_never_see_a_test_trial`,
`test_session_folds_split_on_disjoint_sessions`,
`test_normalizer_keeps_its_fit_statistics`,
`test_folds_refuses_sealed_rows_when_given_the_split`.

**Sharp edges.**
- `folds()`'s seal is only enforced **when `split=` is passed**. Every caller in
  the repo passes it; a new caller that forgets gets no protection.
- `build_subject` concatenates unconditionally, so a subject where no class
  clears `min_trials` dies in `np.concatenate([])`.
- `mode="session"` on today's data gives one class per group — `GroupKFold` will
  run, but every fold tests on classes it never trained on. It is only
  meaningful once interleaved sessions exist.
- Sessions are numbered by position in `C.CLASSES`, not by file, so a subject
  missing a class leaves gaps in the session ids (Omar has no 0/4/8).

---

### 9. `emg_pipeline/features.py`

**Purpose.** Reduces `(n, 8, 375)` epochs to the short vectors the classical
models eat. Module constant `ENV_POINTS = 25` (points kept per channel by the
envelope set — a feature-vector shape choice, which is why it lives here rather
than in `config.py`).

#### `burst_window(X)`
`(n, ch, 375)` [0, 1.5 s] -> `(n, ch, 250)` [0.2, 1.2 s], indices derived from
`C.BURST`, `C.EPOCH`, `C.BURST_LEN`.
*Why:* the classical models see only the burst; the deep model gets the whole
epoch including onset.

#### `hudgins(X, dead=0.01) -> (n, ch*5)`
MAV, RMS, log waveform length, zero crossings, slope-sign changes.
*Why:* the 1993 standard EMG time-domain set — strength, wiggliness, and rate of
wiggle. Batched over trials in one NumPy call; every reduction runs along the
contiguous time axis so the arithmetic is identical to the per-trial loop.

#### `ar_coeffs(X, order=4) -> (n, ch*order)`
Yule-Walker coefficients via a batched Levinson-Durbin recursion.
*Why:* a compact spectral-shape descriptor. Vectorised because the original
called `scipy.linalg.solve_toeplitz` once per channel per trial; the recursion
solves the same normal equations. `refl = acc / where(e == 0, 1, e)` makes a
flat channel produce 0 rather than `nan`.

#### `_hudgins_loop`, `_ar_coeffs_loop`
Reference implementations, **not called by the pipeline**. They exist purely so
`tests/test_features.py` can pin the fast paths to them.

#### `bandpower(X, bands=((20,40),(40,60),(60,80),(80,110))) -> (n, ch*4)`
Log Welch power per sub-band.

#### `envelope_feats(X, points=ENV_POINTS) -> (n, ch*points)`
`filters.envelope()` decimated by boxcar mean into `points` bins.
*Why:* reuses the same rectify + low-pass the rest of the pipeline means by
"envelope", and nothing is lost dropping 250 samples to 25 because the envelope
has no energy above `C.ENV_LP`.

#### `Riemann` — `fit(X)`, `transform(X)`, `fit_transform(X)`
OAS covariance -> Riemannian tangent space (`pyriemann`), 36 numbers for 8
channels.
*Why:* the covariance says which channels are active *and which move together* —
articulator coordination is what distinguishes digits, which is why this is the
winning feature set. Tangent-space projection is the geometry-respecting way to
hand covariance matrices to an ordinary classifier. **Stateful**: it must be fit
on the training fold, which is why it is not in `FEATURE_SETS`.

#### `FEATURE_SETS`
`{"hudgins", "hudgins+ar", "bandpower", "envelope"}` map to stateless callables;
`"riemann"` maps to **`None`** and is handled by `train_classical.featurize`.

**Config constants read:** `BURST`, `BURST_LEN`, `EPOCH`, `SR`, `ENV_LP`.

**Tests (`tests/test_features.py`, 5, tolerance 1e-6):**
`test_hudgins_matches_the_loop`, `test_ar_matches_the_loop`,
`test_ar_on_float32_input_agrees_to_promotion_noise`,
`test_batched_paths_are_fast_enough` (budgets: hudgins 0.5 s, AR 2.0 s),
`test_envelope_feature_set`.

**Sharp edges.** `FEATURE_SETS["riemann"]` is `None` — calling it directly is a
`TypeError`; go through `train_classical.featurize()`. All feature functions
expect epochs already trimmed by `burst_window()` (that is what `FEATURE_SETS`
does); handing them a full 375-sample epoch silently produces different numbers.

---

### 10. `emg_pipeline/classical.py`

**Purpose.** A factory for the sklearn models the Methods section names. No
training logic, no state.

#### `make(name, n_classes=10) -> sklearn Pipeline`
Every model is `StandardScaler` followed by the estimator. Names:
`lda` (lsqr + auto shrinkage), `lda9+svm` (LDA to `min(9, n_classes-1)`
components, then RBF SVC), `svm_linear` and `svm_rbf` (each wrapped in a
3-fold `GridSearchCV` over C / gamma), `rf` (500 trees), `mlp` ((128, 64), early
stopping), `logreg`, `ensemble` (soft-voting LDA + RBF SVC + 300-tree RF).
Raises `ValueError` on an unknown name.
*Why:* `lda9+svm` is the paper's "9 discriminant components -> SVM" made
testable, and `min(9, n_classes-1)` is what lets the same name run on Omar's 7
classes. The grid searches are fitted **inside** each training fold by
construction, so hyper-parameter selection never sees the fold's test rows.
`C.SEED` is threaded into every stochastic estimator.

#### `MODELS`
The list of all eight names, and the default `--models` for the sweep.

**Config constants read:** `SEED`.

**Tests:** none. Behaviour is observed only through `train_classical.py` and the
numbers in `results/classical_summary.md`.

**Sharp edges.** `ensemble` is **not reproducible run to run** even with
`C.SEED` — this is why Task 11 took `lda9+svm` over it on Omar despite a 0.01-pt
deficit. `n_classes` must be passed for `lda9+svm`; the default of 10 silently
asks for 9 components on a 7-class problem.

---

### 11. `emg_pipeline/train_classical.py`

**Purpose.** Runs the feature × model sweep under cross-validation, optionally
estimates permutation chance, and (only with `--final-test`) evaluates the
sealed split once.

#### `featurize(name, Xtr, Xte) -> (Ftr, Fte)`
*Why:* the one place where the stateful `Riemann` is fit on the training fold
and applied to the test fold, and stateless sets are just called. Without it a
caller could fit the tangent space on everything and leak.

#### `main()`
Flags: `--subject`, `--mode {blocked,session,stratified}`, `--features ...`,
`--models ...`, `--perm N`, `--final-test`, `--model`, `--feature`.
*What:* loads via `train_test()`, loops feature × model over
`folds(..., split=sp)`, prints and saves per-cell mean ± sd, then optionally the
permutation chance level, then optionally the sealed test.
*Why:* `--feature`/`--model` (singular) select the frozen pair for the sealed
test, separately from the plural sweep flags, so the final evaluation cannot be
influenced by whatever the sweep happened to cover.

**Config constants read:** `CLASSES`, `RESULTS_DIR`.

**Tests:** none.

**Sharp edges.**
- The CV sweep runs **before** the `--final-test` block, always, and
  `save()` rewrites `results/classical_<subject>_<mode>.json` with only the
  cells of *this* run. A narrowed run (e.g. the CLAUDE.md anchor command
  `--features riemann --models lda9+svm`) therefore overwrites a previous
  40-cell sweep. `results/FINAL.md` documents copying the file aside for Task 11;
  the anchor command run during Task 13 did overwrite the Harshith file, whose
  full table survives only in `results/classical_summary.md`.
- `--perm` always uses hudgins + LDA regardless of `--features`/`--models`, and
  re-runs the whole CV `n_perm` times.

---

### 12. `emg_pipeline/evaluate.py`

**Purpose.** Scoring and reporting, shared by the classical and deep paths.

#### `metrics(y_true, y_pred, labels=None) -> dict`
`acc`, macro `precision`/`recall`/`f1` (`zero_division=0`), and `cm` as a list.
*Why:* macro averaging weights every digit equally, which is what a 10-class
balanced problem needs; `zero_division=0` keeps a fold that never predicts some
class from producing `nan` instead of a number.

#### `summarize(fold_metrics) -> dict`
Mean and sd per metric as a `(mean, sd)` tuple, plus the **summed** confusion
matrix.
*Why:* summing the matrices rather than averaging keeps them integer trial
counts, so a printed matrix can be checked against the trial totals.

#### `permutation_chance(fit_predict, F, y, fold_iter, n_perm=200, seed=C.SEED) -> (p95, mean)`
*What:* shuffles labels `n_perm` times and re-runs the same folds.
*Why:* the empirical "could be luck" line for a small, blocked, session-confounded
dataset, where the analytic 1/n_classes is not trustworthy. `list(fold_iter)` is
materialised once so every permutation sees identical folds.

#### `print_cm(cm, labels)` / `save(path, obj)`
Console matrix; JSON write that creates parent directories.

**Config constants read:** `SEED`.

**Tests:** none.

**Sharp edges.** `metrics()` takes `labels=` — omit it on a fold that is missing
a class and the confusion matrix silently changes shape, which breaks
`summarize`'s sum.

---

### 13. `emg_pipeline/confound.py`

**Purpose.** The control that says whether the headline accuracy is decoding or
session identity. Runs the same model (hudgins + LDA, blocked CV) on three
windows: BURST (the operating point), REST (no cue in the window), and DC-only
(per-channel mean + std). Deliberately bypasses the cache.

#### `load_window(subject, window, dc_only=False, min_trials=50) -> (X, y, s, o, sp)`
*What:* rediscovers the CSVs, repairs markers, filters, cuts the requested
window, and builds either hudgins features or a DC mean/std fingerprint. Applies
the same `min_trials` guard as `dataset.build_subject` twice — on repaired
markers and again on epochs that fit the window — and keeps only the first
`1 - C.TEST_FRAC` of each session.
*Why:* it re-cuts from the CSVs because REST `[3.0, 4.0] s` is not in the cache
(the cache stores `C.EPOCH` only). The `min_trials` guard exists because Omar
Zero and Omar Four are readable but yield no usable markers, and without it
`cut()` returned an empty array and the run died before printing anything. The
labels array is built for *all* epochs and then truncated with the data, so
dropping the truncation trips `folds()`'s seal guard instead of leaking
silently.

#### `cv(F, y, s, o, sp) -> float`
Mean blocked-CV accuracy of `make("lda")`.

#### `__main__`
`python -m emg_pipeline.confound [subject]` prints the three-row table.

**Config constants read:** `DATA_ROOT`, `SUBJECTS`, `CLASSES`, `CLASS_IDX`,
`BURST`, `REST`, `TEST_FRAC`.

**Tests:** none.

**Sharp edges.**
- **Slow, and quadratically so:** `discover(root)` is called *inside* the
  per-class loop, so every CSV of the subject is re-read once per class, per
  window — 3 windows × 10 classes × ~10 files for Harshith. Budget minutes, not
  seconds.
- It applies **no QC** and uses its own first-80 % split, so its BURST row is
  near but not equal to the sweep's `hudgins/lda` cell (60.5 vs 61.0 Harshith;
  82.6 vs 84.3 Omar). Compare within the table, not across tables.
- It prints only; nothing is written to `results/`, so the numbers survive
  solely in `results/classical_summary.md` and `results/FINAL.md`.

---

### 14. `emg_pipeline/cnn_lstm.py`

**Purpose.** The deep model: a learned filter bank plus a sequence reader, sized
for ~800 training trials, and split so the same code becomes one arm of a future
EMG+EEG fusion model. Module constant `POOLS = ("mean", "last", "attn")`.

#### `Branch(n_ch=8, hidden=64, p=0.3, pool="mean")`
`forward(x: (B, C, T)) -> (B, 2*hidden)`. Conv1d(n_ch->32, k7) -> BN -> ELU ->
Conv1d(32->64, k5) -> BN -> ELU -> MaxPool(2) -> Dropout -> Conv1d(64->64, k3)
-> BN -> ELU -> MaxPool(2) -> Dropout -> BiLSTM(64, hidden) -> pool -> Dropout.
Exposes `out_dim = 2 * hidden` (128). Raises `ValueError` on an unknown pool.
*Why:* the conv stack is a learned filter bank and envelope detector; the BiLSTM
integrates how the 8-channel activation pattern unfolds over the epoch. The
`Branch`/`out_dim` split is the fusion hook — `Branch(n_ch=14)` takes an EEG
montage of a different length and returns the same 128-d vector.
*Pool semantics:* `mean` averages over time (default, and what every reported
number uses); `last` concatenates `h_n[0]` and `h_n[1]`, i.e. each direction's
own final state — **not** `seq[:, -1]`, which would pair a full forward summary
with a backward state that has seen one step; `attn` learns one score per step
and softmaxes over time, adding `out_dim + 1` = 129 parameters (the other two
add none).

#### `CNNLSTM(n_ch=8, n_classes=10, hidden=64, p=0.3, pool="mean")`
`Branch` + head `Linear(128, 64) -> ELU -> Dropout(0.4) -> Linear(64, n_classes)`.
**100,266 parameters** at the default (100,395 with `pool="attn"`).

#### `__main__`
`python -m emg_pipeline.cnn_lstm` prints output shape, parameter count per pool,
and the EEG-branch shape.

**Config constants read:** none — the module is shape-agnostic by design, which
is what lets it take an EEG input. Its callers supply `C.N_CH` / `C.EPOCH_LEN`.

**Tests (`tests/test_cnn_lstm.py`, 10 collected):** `test_device`,
`test_a_emg_forward_shape`, `test_b_parameter_count` (80k–120k),
`test_c_branch_takes_a_future_eeg_input` (14 ch × 192 samples -> 128),
`test_d_batch_of_one_in_eval_mode`,
`test_every_pool_gives_the_same_output_shape` (parametrised over `POOLS`),
`test_pool_default_is_mean_and_costs_nothing`,
`test_attn_weights_are_a_softmax_over_time`,
`test_last_pool_uses_both_directions_final_states`, `test_unknown_pool_is_rejected`.

**Sharp edges.** `BatchNorm1d` means a batch of one is only valid in `eval()`
mode (there is a test for exactly that). Two `MaxPool1d(2)` layers take 375
time steps to 93, so an input shorter than 4 samples has no time axis left.

---

### 15. `emg_pipeline/train_deep.py`

**Purpose.** The training loop for `CNNLSTM`: augmentation, AdamW + cosine
schedule, label smoothing, early stopping on validation F1, seeds × folds.

#### `augment(x, rng) -> Tensor`
One random time shift (±10 samples) for the batch, per-sample amplitude scale
0.8–1.2, additive Gaussian noise, and 10 % channel dropout.
*Why:* each perturbation mimics a nuisance real sessions have — cue-timing
jitter, electrode gain differences, noise floor, a channel losing contact — so
the model learns to ignore them rather than memorise them.

#### `fit(Xtr, ytr, Xva, yva, n_classes, epochs=100, bs=32, lr=1e-3, patience=20, seed=0, dev="cpu", verbose=False, augment_on=True, pool="mean") -> net`
Trains and returns the network with the **best validation-F1 state reloaded**.
*Why:* selecting on macro F1 rather than loss or accuracy matches the reported
metric and is robust to a fold where one class collapses. The best state is
deep-copied each time it improves, so early stopping returns the best model, not
the last.

#### `predict(net, X, dev="cpu") -> ndarray`
Argmax under `torch.no_grad()`.

#### `main()`
Flags: `--subject`, `--mode {blocked,session}`, `--seeds`, `--epochs`,
`--final-test`, `--no-augment`, `--pool`, `--tag`.
*What:* per fold, carves the last 15 % (in time) of each session in the training
fold as validation, fits `Normalizer` on the remaining training rows only, then
trains `--seeds` models. Saves mean ± sd, per-fold wall clock, and the full
config into `results/cnn_lstm_<subject>_<mode><tag>.json`.
*Why:* `--tag` exists so an ablation cannot overwrite the headline run; the
config block is written into the JSON so a results file is self-describing.
Labels are remapped to a dense `0..n-1` range because Omar is missing three
classes and `CrossEntropyLoss` needs contiguous indices.

**Config constants read:** `CLASSES`, `CACHE_DIR`, `RESULTS_DIR`, `EPOCH`.

**Tests:** none.

**Sharp edges.** The `--final-test` branch computes its validation slice as
`int(0.15 * len(idx))` **without** the `max(1, ...)` the CV path uses, so a
session with fewer than 7 trials would get an empty validation set. The epoch
window is not a flag — the burst-window ablation is run by pointing
`CIPHER_CACHE` at a cache built with a different `C.EPOCH`. `--mode` offers only
`blocked` and `session` here, unlike `train_classical.py`.

---

## `scripts/`

### 16. `scripts/audit_data.py`

**Purpose.** The first command in the run order: walks `$CIPHER_DATA` and prints
one line per CSV — duration, marker count, marker source, IMI range, DC range,
mains ratio, burst-to-baseline ratio, packet drops, and a verdict.

#### `csv_paths(subject=None) -> list[Path]`
`rglob("*.csv")` under `DATA_ROOT`, or under one subject tree.

#### `audit(subject=None)`
The usability table. Flags `DC near rail` above 50 mV, `heavy 60Hz` above a
mains ratio of 10, and `weak burst` below a burst/baseline ratio of 1.3.

#### `force_table(subject=None)`
Reconstructs every session's grid from the envelope alone and scores it against
the real markers where they exist, reporting first/last/mean/max error in ms.
*Why:* the period comes from the `C.CUE_PERIOD_S` prior, **not** fitted to the
session's own markers — grading a reconstruction on an estimate that had already
seen the answer would be circular. This is the table quoted in
`docs/DATA_AUDIT.md` (mean |error| 21 ms, worst 44 ms).

**Config constants read:** `DATA_ROOT`, `SUBJECTS`, `SR`, `CUE_PERIOD_S`.

**Tests:** none.

**Sharp edges.** The three verdict thresholds (50 mV, 10, 1.3) are literals in
this script rather than config constants — acceptable because they gate a
printed verdict, not the pipeline, but they are not pinned by any test. Every
row runs the full filter chain, so a full audit takes minutes.

---

### 17. `scripts/build_cache.py`

**Purpose.** Seven lines: `python scripts/build_cache.py [subject ...]` calls
`dataset.build_subject` for each named subject, or for every key of
`C.SUBJECTS`. **Config constants read:** `SUBJECTS`. **Tests:** none — but its
output (994 / 690 trials) is the CLAUDE.md invariant that gates every change.

---

### 18. `scripts/plot_dropped.py`

**Purpose.** Draws every trial QC threw away so the rejections can be checked by
eye, and cross-checks them against the cache.

#### `dropped_trials(subject, min_trials=50)`
Re-runs the exact cache-build chain (discover -> repair -> `emg_filter` -> `cut`
-> `trial_mask`) and yields one dict per rejected trial, including the worst
channel, its peak, and the ratio to the session median.
*Why:* the cache keeps only survivors in `X`, so a dropped trial has to be
re-cut from the CSV to be seen at all.

#### `plot_trial(d, outdir) -> Path`
8 stacked channels, red on the channel that tripped an amplitude rule, written
to `results/qc/<subject>_<class>_<trial>.png`.

#### `check_cache(subject, found)`
Compares the `(session, trial) -> reason` map it just computed against
`qc_reason`/`qc_session`/`qc_order` in the `.npz`, and prints `OK` or a full
`MISMATCH` dump.
*Why:* drift between what was cached and what the script draws is reported
rather than hidden.

**Config constants read:** `DATA_ROOT`, `SUBJECTS`, `CLASSES`, `CACHE_DIR`,
`RESULTS_DIR`, `EPOCH`, `SR`, `N_CH`, `QC_FLAT_UV`, `QC_PEAK_MULT`.

**Tests:** none. **Sharp edges.** Repeats all the work `build_subject` does, so
it is as slow as a cache rebuild; the cross-check silently skips when the cache
is absent or predates `qc_reason`.

---

### 19. `scripts/recorder.py`

**Purpose.** Records new sessions from the OpenBCI Cyton through BrainFlow,
replacing `cyton_marker_logger.py`. It is the front of the data flow for
everything recorded from Task 13 onward, and it exists to fix the four
collection failures in `docs/DATA_AUDIT.md`: zero-marker sessions, the
one-digit-per-session confound, unlogged restarts, and label-by-folder-name.
Writes a BrainFlow-RAW CSV (via the `file://` streamer, so `read_brainflow_csv`
reads it unchanged) plus a `<stem>.cues.json` sidecar that is the source of
truth for labels.

Module constants (operator defaults and UI timings, *not* pipeline constants):
`DEFAULT_REPS` 10, `DEFAULT_JITTER_S` 0.5, `LEAD_IN_S` 3.0, `CONTACT_CHECK_S`
5.0, `POLL_S` 0.02, `STD_REFRESH_S` 2.0, `RAIL_MEAN_UV` 100 000,
`NEAR_RAIL_MEAN_UV` 50 000, `MAX_RUN` 2, `PLAN_ATTEMPTS` 200,
`RECORDER_VERSION` 1. The cue period defaults to `C.CUE_PERIOD_S`, the classes
to `C.CLASSES`, the marker codes to `C.MARKER_CODES`.

**Marker helpers.** `cue_code(k)` -> `CUE_BASE + k`; `is_cue_code(value,
n_classes)` -> False for 0 and for every control code; `class_from_code(value)`
-> the class index.

**Cue plan.** `build_cue_list(classes, reps, rng, max_run=MAX_RUN)` returns
`reps` of every class shuffled with no run longer than `max_run` — weighted
random draws (`_draw(..., greedy=False)`) with a guaranteed
take-the-commonest-eligible fallback; a single-class session is returned
unconstrained (and the interview prints a loud confound warning).
`build_intervals(n_cues, period, jitter, rng)` returns `n_cues - 1` gaps of
`period ± U(-jitter, +jitter)`. *Why:* a jittered interval means anticipation is
not learnable and retires the fixed-grid assumption `marker_repair` had to make.
`SessionPlan` (dataclass) carries them with `n_cues`, `est_duration_s`,
`describe()`; `make_plan(...)` builds both from one seeded `Generator`.

**Board I/O.** `BoardIO(serial_port, board_id=None)` wraps every BrainFlow call
— `prepare()`, `start(csv_path, num_samples)`, `sample_count()`,
`insert_marker(code)`, `current_data(n)`, `stop()`, `release()` — and imports
brainflow lazily so the tests run on a machine that has never seen a Cyton.
*Why no `get_board_data()`:* that call drains the ring buffer, which would stop
`get_board_data_count()` (the sidecar's `sample` field) from tracking total
samples. The buffer is sized to the session so the count cannot saturate.
`FakeBoard` mirrors the same surface, advances samples off an injected clock,
and writes a real BrainFlow-RAW CSV on `stop()`. `list_serial_ports()` tries
pyserial, then the Windows registry (`HKLM\HARDWARE\DEVICEMAP\SERIALCOMM`), then
`/dev/tty*` globs — no new dependency.

**Input and UI.** `KeyReader` (msvcrt on Windows, termios/select elsewhere) and
`ScriptedKeys(schedule, clock)` for tests and `--selftest`. `big_text(word)`
renders a 5-row block font, `block_char(stream)` degrades U+2588 to `#` on a
legacy code page, `Display`/`NullDisplay` draw the in-place UI (rich when
installed, plain ANSI otherwise), `fmt_hms`, `_enable_vt`.

**Sidecar.** `Sidecar(path, plan, csv_path, notes="")` with `add_cue`,
`mark_ignored`, `add_pause`, `add_resume`, `note`, `write` (write-then-`os.replace`,
so a crash cannot truncate the labels). `validate_sidecar(data)` returns the
list of Task-12-spec violations; `SIDECAR_KEYS`, `SIDECAR_CUE_KEYS`,
`SIDECAR_PAUSE_KEYS` name the required keys.

**Session.** `Session(plan, board, sidecar, display, keys, clock, sleep, now)`;
`run()` returns the number of cues issued. Keys: `[p]` pause (marker 90, cueing
stops, stream keeps running), `[r]` resume (marker 91, then one full interval
before the next cue), `[x]` ignore (marker 92; voids the two completed cues
either side of the press and the next two, unioned across presses), `[q]` quit
with confirmation. *Why the cue word is drawn only when its marker is inserted:*
showing it during the countdown would let the subject articulate ahead of the
timestamp every downstream stage anchors to.

**Checks.** `contact_check(board, sleep, seconds, out)` refuses to cue until the
sample count is rising and no channel is flat (`C.QC_FLAT_UV`) or railed;
`marker_column(path)` reads the written marker column; `cross_check(csv_path,
sidecar_data, out)` reloads the CSV with `read_brainflow_csv(..., min_seconds=0)`
and PASSes only if the count **and order** of cue-range markers match the
sidecar, reporting the sample-anchor offset and any packet drops.

**Entry points.** `ask`, `interview`, `confirm_start` (operator must type
`start`), `VirtualClock`, `paths_for`, `run_session`, `selftest`, `main`.

**Config constants read:** `MARKER_CODES`, `CUE_PERIOD_S`, `CLASSES`, `SR`,
`N_CH`, `N_COLS`, `EMG_COLS`, `PKT_COL`, `TS_COL`, `MARK_COL`, `QC_FLAT_UV`,
`DATA_ROOT`.

**Tests (`tests/test_recorder.py`, 6):**
`test_cue_list_balanced_and_no_three_in_a_row`,
`test_intervals_within_period_plus_minus_jitter`,
`test_pause_inserts_90_91_and_no_cue_between`,
`test_ignore_voids_two_before_and_two_after`,
`test_sidecar_round_trips_and_matches_inserted_markers`,
`test_sidecar_matches_task12_spec`.

**Sharp edges.**
- Control codes (90/91/92) are ordinary nonzero values on the marker channel, so
  the **legacy path counts them as cues** — `scripts/audit_data.py` reports 33
  markers for a 30-cue session with one pause and one ignore. `marker_repair` /
  `dataset` must filter `>= 90` in Task 12.
- Recorder output lands in `<subject>_interleaved/<date>/`, which has no
  class-named folder, so `label_from_path` returns `None` and
  `dataset.discover()` skips the file until the sidecar reader exists.
- The dry run against real Cyton hardware has not been done; only `FakeBoard`
  and a BrainFlow synthetic-board rehearsal have.
- `brainflow` is a `requirements.txt` dependency but is imported lazily and is
  not needed for the analysis pipeline or the test suite.

---

## `tests/`

`tests/__init__.py` is empty (package marker only). 63 tests collect from 8
modules; run with `pytest` from the repo root.

| file | tests | needs | what it pins |
|---|---:|---|---|
| `test_io.py` | 6 | nothing (synthetic CSVs in `tmp_path`) | column-count and fragment refusals, packet-counter wrap vs real drop, leading-zero-row trimming |
| `test_filters.py` | 5 | nothing (synthetic tones) | ≥ 40 dB at 60/120 Hz, < 1 dB at 40 Hz, ≥ 30 dB at 5 Hz, zero mean, zero phase |
| `test_marker_repair.py` | 16 | `$CIPHER_DATA` (skips) | blind reconstruction within 150 ms of every real marker, small bias, fitted vs prior period, the three period-fit refusals, unreliable on stream gaps, plus 5 synthetic-branch tests |
| `test_qc.py` | 5 (8 cases) | nothing | reason array length/dtype/vocabulary, each rule names itself, reasons agree with keep and counts, `RULE_ORDER` precedence |
| `test_dataset.py` | 5 | built cache (skips) | test block is the temporal tail of every session, folds never yield a sealed row, session folds are disjoint, `Normalizer` keeps its fit stats, `folds()` raises on sealed input |
| `test_features.py` | 5 | built cache (skips) | batched hudgins/AR equal their reference loops to 1e-6, float32 promotion noise, speed budgets, envelope set shape |
| `test_cnn_lstm.py` | 10 | torch (CUDA optional) | forward shapes, 80k–120k parameters, EEG branch readiness, batch-of-one in eval, all three pools |
| `test_recorder.py` | 6 | nothing (`FakeBoard`) | cue-list balance and run limit, interval jitter bounds, pause/resume markers, ignore range, sidecar round-trip and Task-12 spec |

**Sharp edge.** Three files skip silently when `$CIPHER_DATA` or the cache is
absent, so a green run on a fresh clone proves less than a green run here. The
suite exercises 9 of the 15 package modules directly.

---

## Every config constant

| constant | value | read by |
|---|---|---|
| `SR` | 250 | io_brainflow, filters, marker_repair, epoching, qc, features, audit_data, plot_dropped, recorder, 4 test modules |
| `N_CH` | 8 | plot_dropped, recorder, test_cnn_lstm, test_features, test_io, test_marker_repair, test_qc |
| `EMG_COLS` | `[1..8]` | io_brainflow, recorder, test_io |
| `PKT_COL` | 0 | io_brainflow, recorder, test_io |
| `TS_COL` | 22 | io_brainflow, recorder, test_io |
| `MARK_COL` | 23 | io_brainflow, recorder, test_io |
| `N_COLS` | 24 | io_brainflow, recorder, test_io |
| `CUE_PERIOD_S` | 5.0015 | marker_repair, audit_data, recorder, test_io, test_marker_repair, test_qc, test_recorder |
| `BAND` | (20.0, 110.0) | filters |
| `BAND_ORDER` | 4 | filters |
| `NOTCHES` | (60.0, 120.0) | filters, test_filters |
| `NOTCH_Q` | 30.0 | filters |
| `ENV_LP` | 10.0 | filters, features |
| `MAINS_METRIC_HALF_BW` | 0.5 | filters |
| `MARKER_CONF_MIN` | 1.2 | marker_repair, dataset, test_marker_repair |
| `PERIOD_FIT_MIN_MARKERS` | 20 | marker_repair, test_marker_repair |
| `PERIOD_FIT_MAX_RESID_S` | 0.05 | marker_repair |
| `PERIOD_FIT_TOL_FRAC` | 0.01 | marker_repair |
| `EPOCH` | (0.0, 1.5) | epoching, features, train_deep, plot_dropped |
| `BURST` | (0.2, 1.2) | features, confound |
| `REST` | (3.0, 4.0) | confound |
| `EPOCH_LEN` | 375 | test_cnn_lstm, test_features, test_qc |
| `BURST_LEN` | 250 | features |
| `QC_PEAK_MULT` | 5.0 | qc, plot_dropped |
| `QC_FLAT_UV` | 0.5 | qc, plot_dropped, recorder |
| `QC_MIN_IMI_S` | 4.5 | qc, marker_repair, test_qc |
| `CLASSES` | Zero..Nine | io_brainflow, filters, dataset, confound, train_classical, train_deep, plot_dropped, recorder, test_cnn_lstm, test_recorder |
| `CLASS_IDX` | name -> index | dataset, confound |
| `MARKER_CODES` | see below | recorder |
| `DATA_ROOT` | `$CIPHER_DATA` | dataset, confound, audit_data, plot_dropped, recorder, test_marker_repair |
| `CACHE_DIR` | `$CIPHER_CACHE` or `cache/` | dataset, train_deep, plot_dropped, test_dataset, test_features |
| `RESULTS_DIR` | `$CIPHER_RESULTS` or `results/` | filters, train_classical, train_deep, plot_dropped |
| `SUBJECTS` | `{harshith, omar}` -> dir | dataset, confound, audit_data, build_cache, plot_dropped, test_dataset, test_marker_repair |
| `TEST_FRAC` | 0.20 | dataset, confound, test_dataset |
| `SEED` | 0 | dataset, classical, evaluate, test_features, test_filters |

Every one of the 35 constants is referenced outside `config.py`; none is dead.

---

## Marker codes

`config.MARKER_CODES`, written by `scripts/recorder.py` to BrainFlow marker
channel `C.MARK_COL` (23).

| code | name | meaning | who writes it | who may read it as a cue |
|---:|---|---|---|---|
| `1.0 + k` | cue for class *k* | cue shown for the session's class index *k* (0-based), so 1.0 … n_classes | `Session.run()` at the instant the word is drawn | yes — this is the trial anchor |
| `90.0` | `PAUSE` | operator paused cueing; the stream keeps running | `[p]` | **no** |
| `91.0` | `RESUME` | cueing resumed; the next cue waits one full interval | `[r]` | **no** |
| `92.0` | `IGNORE` | operator flagged the surrounding cues as bad | `[x]` | **no** |

Legacy sessions recorded before Task 13 carry a single nonzero value (typically
1.0) at each cue and no control codes. `io_brainflow` keeps marker **indices**
only, so anything reading `Recording.markers` today treats a 90/91/92 as a cue —
filtering them is Task 12's job. Labels come from the sidecar, not from these
codes.

---

## Cache `.npz` keys

Written by `dataset.build_subject`, one file per subject. Shapes below are the
live `cache/harshith.npz` / `cache/omar.npz`; *N* = trials kept, *M* = trials
epoched before QC.

| key | dtype | shape (harshith / omar) | meaning |
|---|---|---|---|
| `X` | float32 | (994, 8, 375) / (690, 8, 375) | filtered, **un-normalised** epochs, `C.EPOCH` = [0, 1.5 s] |
| `y` | int64 | (994,) / (690,) | class index into `C.CLASSES` |
| `session` | int64 | (N,) | one id per source file (= index in `C.CLASSES`, so ids are sparse for Omar) |
| `order` | int64 | (N,) | trial index within its session, in time order |
| `split` | `<U5` | (N,) | `"train"` / `"test"`; the last `C.TEST_FRAC` in time of every session is `"test"` (794/200 and 550/140) |
| `meta` | `<U…` | () scalar | JSON string: per class the source file, marker `info`, QC counts, trial count, reader notes |
| `qc_keep` | bool | (1000,) / (698,) | over every epoched trial, `True` = present in `X` |
| `qc_reason` | `<U9` | (M,) | `ok` / `amplitude` / `flat` / `imi` / `packet` — currently only `ok` and `amplitude` occur |
| `qc_session` | int64 | (M,) | session id, same numbering as `session` |
| `qc_order` | int64 | (M,) | epoch index within its session, pre-QC |

`X[k]` is qc row `np.flatnonzero(qc_keep)[k]` (asserted at build time). QC has
dropped 6 of 1000 (Harshith) and 8 of 698 (Omar) trials, all amplitude.
`cache_burst/harshith.npz` is the same file built with a burst-length epoch:
identical keys, `X` = (994, 8, 250).

---

## `results/` artifacts

`results/` is gitignored; these files exist only on the machine that produced
them.

| artifact | produced by | task |
|---|---|---|
| `filter_check.png` | `filters.plot_chain(rec)` | 3 |
| `qc/<subject>_<class>_<trial>.png` (14 files) | `python scripts/plot_dropped.py` | 5 |
| `classical_<subject>_blocked.json` | `train_classical --mode blocked` (40 cells + `permutation_chance`) | 8 |
| `classical_summary.md` | hand-written from those JSONs; also holds the confound tables | 8 |
| `cnn_lstm_<subject>_blocked.json` | `train_deep --mode blocked --seeds 5` | 10 |
| `cnn_lstm_harshith_blocked_abl_{base,noaug,poollast,poolattn,burst}.json` | `train_deep --tag _abl_…` (`burst` via `CIPHER_CACHE=cache_burst`) | 10b |
| `deep_summary.md` | hand-written from those JSONs | 10 |
| `classical_<subject>_TEST.json` | `train_classical --final-test` | 11 |
| `cnn_lstm_<subject>_TEST.json` | `train_deep --final-test` | 11 |
| `cnn_lstm_<subject>.pt` | `train_deep --final-test` (state dict) | 11 |
| `FINAL.md` | hand-written; the sealed-test record | 11 |

**Current state note.** `classical_harshith_blocked.json` holds a single cell
(`riemann/lda9+svm`, 74.4 ± 3.5 %), not the 40-cell Task 8 sweep: the CLAUDE.md
anchor command rewrote it during Task 13 (see the `train_classical.py` sharp
edges). The full table is intact in `results/classical_summary.md`, and
`classical_omar_blocked.json` still holds all 41 keys.

---

## Every CLI command

Environment: `CIPHER_DATA` (required for anything that reads recordings),
`CIPHER_CACHE`, `CIPHER_RESULTS` (both optional overrides).

| command | flags | what it does |
|---|---|---|
| `python scripts/audit_data.py` | `--force`, `--subject {harshith,omar}` | per-CSV usability table; `--force` scores blind marker reconstruction against real markers |
| `python scripts/build_cache.py [subject ...]` | positional subjects (default: all of `C.SUBJECTS`) | writes `cache/<subject>.npz` |
| `python scripts/plot_dropped.py [subjects ...]` | `--outdir DIR` (default `results/qc`) | draws every QC rejection and cross-checks the cache |
| `python scripts/recorder.py` | `--selftest`, `--fast`, `--quiet`, `--no-rich`, `--subject`, `--classes`, `--reps`, `--period`, `--jitter`, `--port`, `--outdir`, `--notes` | records a cued session; `--selftest` runs 30 s on `FakeBoard` with no hardware |
| `python -m emg_pipeline.dataset [subject ...]` | — | prints trials per class per split |
| `python -m emg_pipeline.cnn_lstm` | — | shape / parameter self-test, including the EEG branch |
| `python -m emg_pipeline.confound [subject]` | positional subject (default `harshith`) | BURST / REST / DC-only table |
| `python -m emg_pipeline.train_classical` | `--subject`, `--mode {blocked,session,stratified}`, `--features ...`, `--models ...`, `--perm N`, `--final-test`, `--feature`, `--model` | CV sweep; with `--final-test`, one sealed-set evaluation of `--feature`/`--model` |
| `python -m emg_pipeline.train_deep` | `--subject`, `--mode {blocked,session}`, `--seeds`, `--epochs`, `--final-test`, `--no-augment`, `--pool {mean,last,attn}`, `--tag` | CNN-LSTM CV; with `--final-test`, one sealed-set evaluation |
| `pytest` | (repo root) | 63 tests |

The CLAUDE.md invariant pair:

```
python scripts/build_cache.py harshith                     # -> 994 trials
python -m emg_pipeline.train_classical --subject harshith --features riemann --models lda9+svm
                                                           # -> 74.4 +/- 3.5 %
```

---

## Doc drift

Differences between `docs/HOW_IT_WORKS.md` and the code, and between the docs
themselves. Outright errors in HOW_IT_WORKS were **fixed in place** in the same
commit as this file; everything else is listed here rather than silently
reconciled.

**Fixed in `HOW_IT_WORKS.md`:**

1. §1 "One 500-second session ≈ 126,000 rows" — 500 s × `C.SR` 250 = **125,000**.
2. §9 "each now a 64-number description of ~43 ms of muscle activity" — the conv
   stack's receptive field is 18 input samples = **72 ms**, and successive
   output steps are 4 samples = **16 ms** apart (`Conv1d(k7) -> Conv1d(k5) ->
   MaxPool(2) -> Conv1d(k3) -> MaxPool(2)`). 43 ms matches neither.
3. §12 "what 57 green checkmarks actually guarantee" — `pytest` collects **63**
   since Task 13 added `tests/test_recorder.py`; the sentence now names the
   recorder tests too.

**Left alone, listed here:**

4. **`HOW_IT_WORKS.md` §10 vs `README.md` and `docs/DATA_AUDIT.md`.** The
   confound BURST row is 60.5 % (Harshith) in HOW_IT_WORKS, `results/FINAL.md`
   and `results/classical_summary.md`, but **59.6 %** in README and DATA_AUDIT.
   `classical_summary.md` explains the 0.9-point move as the Task 4
   marker-repair fix, so HOW_IT_WORKS is the current one and the other two are
   stale. `confound.py` writes no artifact, so the only way to settle it from
   code is to re-run it (minutes; it re-reads every CSV per class per window),
   which a documentation-only task should not do. README/DATA_AUDIT were out of
   scope for this task and are unchanged.
5. **Permutation chance.** HOW_IT_WORKS §11 says 11.7 % (Harshith), matching
   `results/classical_summary.md`; README says 11.9 %. Same staleness, same
   file, not fixed here.
6. **§12 "~30 s" for the suite.** It now runs in ~17–20 s on this machine.
   Machine-dependent, so left as an approximation.
7. **HOW_IT_WORKS covers no `scripts/`.** `audit_data.py`, `build_cache.py`,
   `plot_dropped.py` and `recorder.py` are absent from it, and §10's "the fix is
   re-recording … which is what Task 12 is waiting for" predates
   `scripts/recorder.py` existing. Adding a section is an editorial decision,
   not an error to patch.
8. **Marker codes are not mentioned anywhere in HOW_IT_WORKS.** The
   `>= 90 is never a cue` rule now matters to anyone reading a new recording;
   see [Marker codes](#marker-codes) above.
9. **§6 "Total damage … 14 of 1,698 trials (0.8 %), all amplitude"** — verified
   correct against the caches (6/1000 + 8/698) and against the 14 PNGs in
   `results/qc/`. No change; recorded here because it is the kind of count that
   goes stale on the next rebuild.
