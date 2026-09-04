# Code reference — every Python file in the repo

Generated 2026-09-04 by `python scripts/code_reference.py` from the source itself (module docstrings, signatures, constants, imports, argparse flags), so it cannot say something the code does not. Rerun it after any change.

Covers **42** files tracked by git: 15 in `emg_pipeline/`, 17 in `scripts/`, 10 in `tests/`.

- [Import graph](#import-graph)
- [File inventory](#file-inventory)
- [`emg_pipeline/`](#emg_pipeline)
- [`scripts/`](#scripts)
- [`tests/`](#tests)
- [Tracked `results/` artifacts](#tracked-results-artifacts)
- [Every config constant](#every-config-constant)
- [Every CLI command](#every-cli-command)

---

## Import graph

Which package modules each file imports. Within the package every module imports only modules listed above it, so the pipeline order the README describes is a real dependency order.

| file | imports from the package |
|---|---|
| `emg_pipeline/__init__.py` | — |
| `emg_pipeline/config.py` | — |
| `emg_pipeline/io_brainflow.py` | `config` |
| `emg_pipeline/filters.py` | `config` |
| `emg_pipeline/marker_repair.py` | `config`, `filters` |
| `emg_pipeline/epoching.py` | `config` |
| `emg_pipeline/qc.py` | `config` |
| `emg_pipeline/dataset.py` | `config`, `epoching`, `filters`, `io_brainflow`, `marker_repair`, `qc` |
| `emg_pipeline/features.py` | `config`, `filters` |
| `emg_pipeline/classical.py` | `config` |
| `emg_pipeline/evaluate.py` | `config` |
| `emg_pipeline/train_classical.py` | `classical`, `config`, `dataset`, `evaluate`, `features` |
| `emg_pipeline/confound.py` | `classical`, `config`, `dataset`, `epoching`, `evaluate`, `features`, `filters`, `marker_repair` |
| `emg_pipeline/cnn_lstm.py` | — |
| `emg_pipeline/train_deep.py` | `cnn_lstm`, `config`, `dataset`, `evaluate` |
| `scripts/audit_data.py` | `config`, `filters`, `io_brainflow`, `marker_repair` |
| `scripts/build_cache.py` | `config`, `dataset` |
| `scripts/build_interleaved_cache.py` | `config`, `dataset`, `epoching`, `filters`, `io_brainflow`, `marker_repair`, `qc` |
| `scripts/build_words_cache.py` | `config`, `dataset`, `epoching`, `filters`, `io_brainflow`, `marker_repair`, `qc` |
| `scripts/code_reference.py` | — |
| `scripts/hash_manifest.py` | `config` |
| `scripts/interleaved_pilot.py` | `classical`, `config`, `dataset`, `epoching`, `evaluate`, `features`, `filters`, `marker_repair`, `qc`, `train_classical` |
| `scripts/interleaved_report.py` | `config` |
| `scripts/plot_dropped.py` | `config`, `dataset`, `epoching`, `filters`, `marker_repair`, `qc` |
| `scripts/recorder.py` | `config`, `io_brainflow` |
| `scripts/results_page.py` | `config` |
| `scripts/verify_interleaved_cache.py` | `config`, `dataset` |
| `scripts/verify_words_cache.py` | `config`, `dataset` |
| `scripts/words_pilot.py` | `classical`, `config`, `dataset`, `epoching`, `evaluate`, `features`, `filters`, `train_classical` |
| `scripts/words_report.py` | `classical`, `config` |
| `scripts/words_transfer.py` | `cnn_lstm`, `config`, `dataset`, `evaluate`, `train_deep` |
| `scripts/words_transfer_report.py` | `config` |
| `tests/__init__.py` | — |
| `tests/test_cnn_lstm.py` | `cnn_lstm`, `config` |
| `tests/test_dataset.py` | `config`, `dataset` |
| `tests/test_features.py` | `config`, `dataset`, `features`, `filters` |
| `tests/test_filters.py` | `config`, `filters` |
| `tests/test_io.py` | `config`, `io_brainflow` |
| `tests/test_marker_repair.py` | `config`, `io_brainflow`, `marker_repair` |
| `tests/test_pause_segments.py` | `config`, `io_brainflow`, `marker_repair`, `qc` |
| `tests/test_qc.py` | `config`, `qc` |
| `tests/test_recorder.py` | `config` |

---

## File inventory

| # | file | role (first docstring line) | lines | direct tests |
|---|---|---|---|---|
| 1 | `emg_pipeline/__init__.py` | ProjectCIPHER EMG silent-speech decoding pipeline. | 1 | none |
| 2 | `emg_pipeline/config.py` | Module 1 — single source of truth for every constant. | 189 | `test_cnn_lstm.py`, `test_dataset.py`, `test_features.py`, `test_filters.py`, `test_io.py`, `test_marker_repair.py`, `test_pause_segments.py`, `test_qc.py`, `test_recorder.py` |
| 3 | `emg_pipeline/io_brainflow.py` | Module 2 — read one BrainFlow-RAW CSV into a typed record. | 109 | `test_io.py`, `test_marker_repair.py`, `test_pause_segments.py` |
| 4 | `emg_pipeline/filters.py` | Module 3 — continuous-signal filtering. | 98 | `test_features.py`, `test_filters.py` |
| 5 | `emg_pipeline/marker_repair.py` | Module 4 — recover or validate cue markers. | 290 | `test_marker_repair.py`, `test_pause_segments.py` |
| 6 | `emg_pipeline/epoching.py` | Module 5 — marker -> fixed windows. | 15 | none |
| 7 | `emg_pipeline/qc.py` | Module 6 — trial rejection. Returns a boolean keep-mask plus reasons. | 117 | `test_pause_segments.py`, `test_qc.py` |
| 8 | `emg_pipeline/dataset.py` | Module 7 — build the cached dataset and the sealed train/test split. | 214 | `test_dataset.py`, `test_features.py` |
| 9 | `emg_pipeline/features.py` | Module 8 — hand-crafted EMG features for the classical models. | 159 | `test_features.py` |
| 10 | `emg_pipeline/classical.py` | Module 9 — classical classifiers (the set the paper's Methods describe). | 37 | none |
| 11 | `emg_pipeline/evaluate.py` | Module 10 — per-fold metrics, their summary, permutation chance level, JSON save. | 47 | none |
| 12 | `emg_pipeline/train_classical.py` | Module 9b — run every classical model on every feature set. | 62 | none |
| 13 | `emg_pipeline/confound.py` | Module 10b — is the accuracy decoding, or session identity? | 91 | none |
| 14 | `emg_pipeline/cnn_lstm.py` | Module 11 — CNN-LSTM for (B, 8, 375) EMG epochs. | 83 | `test_cnn_lstm.py` |
| 15 | `emg_pipeline/train_deep.py` | Module 12 — training loop for CNNLSTM with augmentation + early stopping. | 128 | none |
| 16 | `scripts/audit_data.py` | Walk DATA_ROOT and report every CSV: usability, markers, noise, burst. | 101 | none |
| 17 | `scripts/build_cache.py` | Build cache/<subject>.npz for the DIGIT subjects (harshith, omar). | 25 | none |
| 18 | `scripts/build_interleaved_cache.py` | Build cache/<subject>.npz for INTERLEAVED word recordings (all ten words | 299 | none |
| 19 | `scripts/build_words_cache.py` | Build cache/<subject>.npz for the ONE-WORD-PER-SESSION word recordings. | 255 | none |
| 20 | `scripts/code_reference.py` | Generate docs/CODE_REFERENCE.md from the source tree: every .py in emg_pipeline/, | 316 | none |
| 21 | `scripts/hash_manifest.py` | SHA256 manifest for the raw recordings -> manifest.csv (repo root) | 107 | none |
| 22 | `scripts/interleaved_pilot.py` | Confound control, per-word channels and cross-subject transfer for the | 253 | none |
| 23 | `scripts/interleaved_report.py` | Render results/V_INTERLEAVED.md from the JSONs already on disk. | 317 | none |
| 24 | `scripts/plot_dropped.py` | Plot every trial QC threw away, so rejections can be checked by eye. | 127 | none |
| 25 | `scripts/recorder.py` | Cued EMG recording for the OpenBCI Cyton via BrainFlow. | 2454 | none |
| 26 | `scripts/results_page.py` | Render results/RESULTS.html, the ten-minute reviewer brief, from results/*.json. | 571 | none |
| 27 | `scripts/verify_interleaved_cache.py` | Assert that cache/<subject>.npz really is a confound-free interleaved cache. | 104 | none |
| 28 | `scripts/verify_words_cache.py` | Integrity audit for the word caches: corruption, duplication, provenance. | 229 | none |
| 29 | `scripts/words_pilot.py` | Word pilot: sweep, confound control and cross-subject transfer -> results/WORDS_PILOT.md | 315 | none |
| 30 | `scripts/words_report.py` | Render results/WORDS_PILOT.md from results/WORDS_PILOT.json. | 396 | none |
| 31 | `scripts/words_transfer.py` | Digit-to-word transfer study for the CNN-LSTM -> results/WORDS_TRANSFER.json | 215 | none |
| 32 | `scripts/words_transfer_report.py` | Render results/WORDS_TRANSFER.md from results/WORDS_TRANSFER.json. | 249 | none |
| 33 | `tests/__init__.py` | 0 tests — — | 0 | — |
| 34 | `tests/test_cnn_lstm.py` | 10 tests — Module 11 tests — shapes, size, and fusion readiness. | 136 | — |
| 35 | `tests/test_dataset.py` | 5 tests — Module 7 tests — the sealed split, the two fold generators, Normalizer. | 142 | — |
| 36 | `tests/test_features.py` | 5 tests — Module 8 tests — the batched feature paths against the original loops. | 114 | — |
| 37 | `tests/test_filters.py` | 5 tests — Module 3 tests — emg_filter() measured, not assumed. | 92 | — |
| 38 | `tests/test_io.py` | 9 tests — Module 2 tests — read_brainflow_csv on synthetic BrainFlow-RAW files. | 164 | — |
| 39 | `tests/test_marker_repair.py` | 16 tests — Module 4 tests — marker validation and grid reconstruction. | 335 | — |
| 40 | `tests/test_pause_segments.py` | 17 tests — Pause-aware marker handling: no valid cue lost, no phantom cue invented. | 246 | — |
| 41 | `tests/test_qc.py` | 5 tests — Module 6 — the reason array must explain every trial, kept or dropped. | 80 | — |
| 42 | `tests/test_recorder.py` | 29 tests — Recorder tests — the whole cue loop, with no Cyton anywhere. | 614 | — |

*Direct tests* = test files that import the module; the rest are exercised only through their callers. Package modules with no direct test: `epoching.py`, `classical.py`, `evaluate.py`, `train_classical.py`, `confound.py`, `train_deep.py`. Total `test_*` functions: 101.

---

## Tracked `results/` artifacts

`results/` is git-ignored; these files were added explicitly. *Named in* is every module whose source mentions the file, as writer or as reader.

| file | named in |
|---|---|
| `results/classical_harshith_TEST.json` | `train_classical`, `results_page` |
| `results/classical_omar_TEST.json` | `train_classical`, `results_page` |
| `results/classical_summary.md` | no tracked source names it |
| `results/cnn_lstm_harshith_TEST.json` | `train_deep`, `results_page` |
| `results/cnn_lstm_omar_TEST.json` | `train_deep`, `results_page` |
| `results/confound_harshith.json` | `confound`, `results_page` |
| `results/confound_omar.json` | `confound`, `results_page` |
| `results/deep_summary.md` | no tracked source names it |
| `results/FINAL.md` | `results_page` |
| `results/RESULTS.html` | `results_page` |
| `results/V_INTERLEAVED.md` | `interleaved_report`, `results_page` |
| `results/WORDS_PILOT.md` | `results_page`, `words_pilot`, `words_report`, `words_transfer_report` |
| `results/WORDS_TRANSFER.md` | `results_page`, `words_transfer_report` |

---

## `emg_pipeline/`

### 1. `emg_pipeline/__init__.py`

ProjectCIPHER EMG silent-speech decoding pipeline.

---

### 2. `emg_pipeline/config.py`

Module 1 — single source of truth for every constant.

Change a number here and every other module picks it up. Nothing else
in the package hard-codes sample rates, band edges, or class names.

**Module constants:** `SR = 250`, `N_CH = 8`, `EMG_COLS = list(range(1, 9))`, `PKT_COL = 0`, `TS_COL = 22`, `MARK_COL = 23`, `N_COLS = 24`, `CUE_PERIOD_S = 5.0015`, `CUE_ON_S = 2.0`, `BAND = (20.0, 110.0)`, `BAND_ORDER = 4`, `NOTCHES = (60.0, 120.0)`, `NOTCH_Q = 30.0`, `ENV_LP = 10.0`, `MAINS_METRIC_HALF_BW = 0.5`, `MARKER_CONF_MIN = 1.2`, `PERIOD_FIT_MIN_MARKERS = 20`, `PERIOD_FIT_MAX_RESID_S = 0.05`, `PERIOD_FIT_TOL_FRAC = 0.01`, `EPOCH = (0.0, 1.5)`, `BURST = (0.2, 1.2)`, `REST = (3.0, 4.0)`, `EPOCH_LEN = int((EPOCH[1] - EPOCH[0]) * SR)`, `BURST_LEN = int((BURST[1] - BURST[0]) * SR)`, `QC_PEAK_MULT = 5.0`, `QC_FLAT_UV = 0.5`, `QC_MIN_IMI_S = 4.5`, `QC_IMI_PERIOD_FRAC = 0.9`, `QC_IMI_JITTER_S_DEFAULT = 0.0`, `QC_JITTER_PCTL = (10.0, 90.0)`, `CLASSES = ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'S...`, `CLASS_IDX = {c: i for i, c in enumerate(CLASSES)}`, `WORD_CLASSES = ['Eat', 'Food', 'Help', 'Left', 'No', 'Pain', 'Stop', 'Ti...`, `WORD_CLASS_IDX = {c: i for i, c in enumerate(WORD_CLASSES)}`, `WORD_MIN_CUES = 10`, `MARKER_CODES = {'CUE_BASE': 1.0, 'PAUSE': 90.0, 'RESUME': 91.0, 'IGNORE'...`, `MARKER_CTRL_MIN = min((v for k, v in MARKER_CODES.items() if k != 'CUE_BASE'))`, `PAUSE_EDGE_DROP = 1`, `MAX_CUE_SKEW = 2`, `CUE_PERIOD_RANGE_S = (3.0, 8.0)`, `CUE_GRID_MAX_JITTER_S = 0.75`, `CUE_SEGMENT_MIN = 3`, `DATA_ROOT = Path(os.environ.get('CIPHER_DATA', Path.home() / 'Desktop...`, `CACHE_DIR = Path(os.environ.get('CIPHER_CACHE', Path(__file__).resolv...`, `RESULTS_DIR = Path(os.environ.get('CIPHER_RESULTS', Path(__file__).reso...`, `SUBJECTS = {'harshith': 'Harshith_Recording', 'omar': 'Omar_recoding...`, `WORD_SUBJECTS = ('harshith_words', 'b_words')`, `INTERLEAVED_SUBJECTS = ('v_words',)`, `WORD_LABEL_SUBJECTS = WORD_SUBJECTS + INTERLEAVED_SUBJECTS`, `WORD_SUBJECT_TITLES = {'harshith_words': 'Harshith', 'b_words': 'B'}`, `TEST_FRAC = 0.2`, `SEED = 0`

---

### 3. `emg_pipeline/io_brainflow.py`

Module 2 — read one BrainFlow-RAW CSV into a typed record.

Rejects files that are obviously broken (fragments, wrong shape) so the
rest of the pipeline never sees them.

**Imports from the package:** `config`

#### `class Recording`

Fields: `path`, `signals`, `markers`, `timestamps`, `packet_drops`, `sr_est`, `packet_drop_idx`, `notes`, `control_idx`, `control_code`, `cue_code`

- `n(self)`
- `duration_s(self)`
- `_ctrl(self, name)`
- `pauses(self)`
- `resumes(self)`
- `ignores(self)`

#### `read_brainflow_csv(path, min_seconds=60.0) -> Recording`

#### `label_from_path(path) -> str | None`

---

### 4. `emg_pipeline/filters.py`

Module 3 — continuous-signal filtering.

Chain (always in this order, always on the full recording before epoching):
    DC remove -> notch 60 -> notch 120 -> 20-110 Hz Butterworth (SOS) -> zero-phase

**Imports from the package:** `config`

#### `remove_dc(x)`

#### `notch(x, f0, q=C.NOTCH_Q)`

#### `bandpass(x, band=C.BAND, order=C.BAND_ORDER)`

#### `emg_filter(x)`

Full chain. x: (channels, samples). Returns filtered copy.

#### `envelope(x_filtered, lp=C.ENV_LP)`

Rectified + low-passed activation. For QC / marker repair / plots only.

#### `mains_ratio(x, seconds=60)`

Diagnostic: 60 Hz power / 20-100 Hz power. >1 means mains dominates.

Valid on raw *and* filtered signals: the numerator window is
+/-MAINS_METRIC_HALF_BW around 60 Hz, narrow enough to sit inside the
notch. A wider window would average in shoulder bins the notch barely
touches, which floors the metric near 0.3 no matter how clean the signal.

#### `plot_chain(rec, out=None, nperseg=2048)`

Raw vs filtered Welch PSD for one real Recording -> results/filter_check.png.

Diagnostic only: nothing in the pipeline depends on this. matplotlib is
imported lazily so the module stays importable without a display stack.

---

### 5. `emg_pipeline/marker_repair.py`

Module 4 — recover or validate cue markers.

Two problems in the current data:
  (a) some sessions recorded zero markers (marker key never pressed);
  (b) the hand-made 'edited' grid was placed at sample 150 with no anchoring.

The stimulus cues on a fixed interval, so a session's markers are fully
described by (period, phase).

Period is *measured*, not assumed. Recorded markers are program-generated and
sit on a straight line to a 0.4-sample RMS residual, so a least-squares fit of
marker index against sample index recovers the interval exactly; sessions with
no usable markers fall back to the C.CUE_PERIOD_S prior (itself measured from
the sessions that do have markers).

Phase comes from folding the EMG envelope over the period and matching it to a
burst template. The template is mean-subtracted before correlating: against a
raw boxcar the correlation is dominated by the fold's DC level, so its peak
tracks burst *duration* — which varies by 0.5 s across sessions — instead of
burst onset, which is stable to within 0.1 s.

Validated on the 6 Harshith sessions with real markers (tests/test_marker_repair
.py, honest fallback path): the reconstructed grid lands within 44 ms of every
real marker in the session, mean |error| 21 ms, signed bias -0.5 ms.

**Imports from the package:** `config`, `filters`

**Module constants:** `TEMPLATE_ON = int(0.2 * C.SR)`, `TEMPLATE_OFF = int(1.2 * C.SR)`, `BIAS_SAMPLES = int(0.0 * C.SR)`

#### `_sample_rate(rec)`

Timestamp-derived rate when it is credible, else the nominal rate.

#### `period_from_markers(rec)`

Least-squares cue period in samples from a session's own markers, or None.

Marker k of a program-driven grid sits at phase + k * period, so the slope
of that line is the interval — no constant assumed. Returns None when the
session has too few markers, when they do not lie on a line (dropped cues
or double presses), or when the fit lands implausibly far from the prior.

#### `estimate_period(rec, use_markers=True)`

Cue period in samples (float; the grid is not sample-aligned).

use_markers=False forces the prior — the path a marker-less session takes.
Tests use it to validate reconstruction against sessions whose markers are
known, without letting the estimate see the answer.

#### `fold_envelope(rec, period)`

Average the median-normalised EMG envelope over one cue period.

Cycle starts are rounded from a float multiple of the period, so a
non-integer interval does not accumulate drift across the record.

#### `estimate_phase(rec, period)`

Return (phase, confidence) for the cue grid of `rec`.

#### `grid_markers(n_samples, period, phase)`

#### `cue_segments(rec)`

Sample bounds of the stretches where cueing was RUNNING.

A PAUSE stops cueing and the matching RESUME restarts it, so the gap
between them holds no stimuli -- only the operator sorting something out.
Returns [(start, end), ...] half-open in samples, covering the whole file
when the session recorded no control markers (every digit-era session).

PAUSE and RESUME are read as an alternating sequence rather than zipped
pairwise, so an unmatched trailing PAUSE (recording stopped while paused)
or a RESUME with no PAUSE before it cannot silently swallow a segment.

#### `segment_of(markers, segments)`

Index of the segment each marker falls in; -1 if it falls in a pause gap.

#### `_grid_ok(imi)`

Do these intervals look like one programmed cue grid?

Judged against the segment's OWN median, not a fixed wall-clock constant:
the question here is 'is this a regular grid', and a session cued at
4.008 s is exactly as regular as one cued at 5.008 s. Whether a particular
interval is a double press is a different question, asked by qc.trial_mask
against C.QC_IMI_PERIOD_FRAC of that same measured period.

#### `validate_markers(rec)`

Does this session's cue column look like the stimulus grid?

Validated WITHIN each cueing segment. A pause opens a gap of 20-430 s
between two perfectly good cues; judging the session on that gap rejected
8 of the 20 word sessions and replaced their real markers with a
reconstructed grid that ran straight through the pause. The gap across a
pause boundary is not evidence about the grid, so it is never inspected.

#### `drop_pause_edges(markers, rec, n_edge=None)`

Discard the cues that straddle every pause boundary.

The operator pauses because something went wrong and resumes before the
subject is settled, so the last cue before a PAUSE and the first cue after
a RESUME are both suspect. Returns (kept markers, dropped markers).

#### `repair(rec, force=False, period=None)`

Return (markers, info). Uses real markers if they pass validation,
otherwise reconstructs a grid from the EMG envelope.

`period` overrides the estimate (samples); callers that have measured the
interval elsewhere — a sibling session of the same subject, or a test
withholding the session's own markers — pass it here.

Validation and reconstruction are both segment-aware: a pause never
invalidates a grid, and a reconstructed grid never crosses one. The
returned markers are CUES only — read_brainflow_csv keeps control codes
out of rec.markers — so nothing here can hand back a PAUSE as a trial.

---

### 6. `emg_pipeline/epoching.py`

Module 5 — marker -> fixed windows.

**Imports from the package:** `config`

#### `cut(x, markers, window=C.EPOCH)`

x: (ch, N) filtered. Returns (trials, ch, L), kept marker indices.

---

### 7. `emg_pipeline/qc.py`

Module 6 — trial rejection. Returns a boolean keep-mask plus reasons.

Amplitude rule is RELATIVE TO OTHER TRIALS in the same session (median of
per-trial peak), not to the session noise floor: a genuine EMG burst is
10-50x the resting noise and must not be rejected.

The double-press rule is likewise relative where the caller can be: given the
session's measured cue period it fires below a FRACTION of that period, and
intervals are measured within a cueing segment so a pause boundary is not a
fault. Both are opt-in; omit them and the rule is the old flat threshold.

Nothing is dropped silently: alongside the keep-mask and the per-cause counts,
trial_mask returns a (n,) array of strings naming the cause for EVERY trial
('ok' for the ones that survive). A trial can trip more than one rule; the
reason recorded is the FIRST one in RULE_ORDER that fires, so the strings agree
exactly with the counts dict.

**Imports from the package:** `config`

**Module constants:** `RULE_ORDER = ('amplitude', 'flat', 'imi', 'packet')`, `REASON_OK = 'ok'`

#### `measure_jitter_s(markers)`

A session's own cue jitter, in seconds, from its inter-marker intervals.

Half the C.QC_JITTER_PCTL spread of the intervals. Percentiles, not the
min/max, because a genuine double press sits below every real interval and
would inflate a range-based estimate into excusing itself. On a rigid grid
this is ~0 and imi_threshold_s() collapses to the old behaviour.

#### `imi_threshold_s(cue_period_s=None, cue_jitter_s=None)`

Seconds below which two cues are a double press, not two trials.

With a measured cue period this is C.QC_IMI_PERIOD_FRAC of the SHORTEST
interval the session was cued at -- period - jitter -- because a double
press is short relative to the grid the session was actually cued at, and
on a jittered grid the short end of that grid is a legitimate interval, not
a fault. With no period supplied it is the flat C.QC_MIN_IMI_S: the
digit-era default, and what every caller that measures nothing still gets.

The variants agree where they should. Rigid digit grid, no jitter:
0.9 * 5.0015 = 4.501 s ~ C.QC_MIN_IMI_S. Harshith - Eat, cued at 4.008 s:
3.61 s, where the flat threshold called 74 of 75 real cues double presses.
Subject V, cued at 5.0015 +/- 0.5 s with a session median of 5.088 s:
0.9 * (5.088 - 0.387) = 4.23 s, below the 4.50 s short end of the jitter
and far above any real double press.

#### `trial_mask(X, markers, x_filtered=None, packet_drop_idx=None, segment=None, cue_period_s=None, cue_jitter_s=None)`

X: (n, ch, L) epochs.

segment       (n,) optional segment id per trial (marker_repair.segment_of).
              Inter-marker intervals are then measured WITHIN a segment: the
              first trial after a pause has no predecessor to be too close
              to, so the legitimate 20-430 s gap across a pause boundary is
              never read as a timing fault. Default None = one segment.
cue_period_s  optional measured cue period; see imi_threshold_s().
cue_jitter_s  optional measured cue jitter (measure_jitter_s()). The cued
              recorder jitters the inter-cue interval by +/-0.5 s, so the
              shortest LEGITIMATE interval is period - jitter and the
              double-press threshold has to be taken below that, not below
              the median. Defaults to 0 = a rigid grid.

All three default to the digit-era behaviour, so callers that pass none get
byte-identical results to before.

Returns (keep, counts, reason):
    keep   (n,) bool    True = trial survives QC
    counts dict         cause -> number of trials that cause removed
    reason (n,) '<U9'   'ok' | 'amplitude' | 'flat' | 'imi' | 'packet'

---

### 8. `emg_pipeline/dataset.py`

Module 7 — build the cached dataset and the sealed train/test split.

Outputs cache/<subject>.npz with
    X        (N, 8, 375) float32   filtered, UN-normalised epochs [0, 1.5 s]
    y        (N,)        int64     class index
    session  (N,)        int64     one id per source file
    order    (N,)        int64     trial index within its session (time order)
    split    (N,)        'train'|'test'   last TEST_FRAC of each session = test
    meta     json string           per-session provenance (markers source, QC counts)

QC is audited, not just applied. X holds only the trials that survived, but the
pre-QC picture is kept alongside it, over EVERY epoched trial of every session
that made it into X (dropped ones included), in epoch order:
    qc_keep    (M,) bool   True = this trial is in X
    qc_reason  (M,) str    'ok' | 'amplitude' | 'flat' | 'imi' | 'packet'
    qc_session (M,) int64  session id, same numbering as `session`
    qc_order   (M,) int64  epoch index within its session, pre-QC
So X[k] is qc row `np.flatnonzero(qc_keep)[k]`, and scripts/plot_dropped.py can
re-cut any rejected trial from the raw CSV and show what was thrown away.

Normalisation is NOT done here; it happens inside each CV fold using
training-fold statistics (see normalize()).

**Imports from the package:** `config`, `epoching`, `filters`, `io_brainflow`, `marker_repair`, `qc`

#### `discover(subject_dir)`

Pick, per class, the CSV with the most samples that reads cleanly.

#### `build_subject(name, out_dir=C.CACHE_DIR, min_trials=50)`

#### `seal_split(session)`

Per-row 'train' / 'test' label: the LAST TEST_FRAC of every session, in time.

The one sealing rule, shared by build_subject() and the two word-cache
builders under scripts/, so it cannot drift between them. Rows must
already be in time order within each session, which is how every
builder appends them.

#### `load_subject(name, cache_dir=C.CACHE_DIR)`

#### `train_test(name)`

(X, y, session, order, split) for the train portion, then the sealed one.

The split column travels with each portion so callers can hand it to
folds(), which refuses to build a fold out of a sealed trial.

#### `class Normalizer`

Per-channel z-score with TRAIN statistics. Keeps amplitude information.

- `fit(self, X)`
- `transform(self, X)`
- `fit_transform(self, X)`

#### `folds(y, session, order, mode='blocked', n_splits=5, split=None)`

Yield (train_idx, test_idx) over the TRAIN portion only.

blocked : temporal n_splits blocks within each session (use while
          class == session; reduces adjacent-trial leak).
session : GroupKFold on session id (use once classes are interleaved
          across sessions; the honest protocol).
split   : optional per-row split labels for the rows being handed in.
          When given, a single split == "test" row raises ValueError, so
          the seal stops being a caller convention and becomes structural.
          Checked eagerly, at call time, not on first iteration.

#### `_folds(y, session, order, mode, n_splits)`

#### `stats(name, cache_dir=C.CACHE_DIR)`

Print trials per class per split for a cached subject, and return them.

Only *counts* the sealed rows -- it never hands back or reads X[test] -- so
this is safe to run at any point before the final test.

Runs as a script (`__main__` block present).

---

### 9. `emg_pipeline/features.py`

Module 8 — hand-crafted EMG features for the classical models.

hudgins() and ar_coeffs() are batched: every trial is reduced in one NumPy
call, no Python loop over the first axis. The original per-trial loops are
kept below as `_hudgins_loop` / `_ar_coeffs_loop`; they are the reference
implementations that tests/test_features.py checks the fast paths against,
and nothing in the pipeline calls them.

**Imports from the package:** `config`, `filters`

**Module constants:** `ENV_POINTS = 25`, `FEATURE_SETS = {'hudgins': lambda X: hudgins(burst_window(X)), 'hudgins+...`

#### `burst_window(X)`

(n, ch, 375) epochs [0,1.5] -> (n, ch, 250) burst [0.2,1.2].

#### `hudgins(X, dead=0.01)`

MAV, RMS, log-WL, ZC, SSC per channel -> (n, ch*5).

Batched over trials. Every reduction runs along the (contiguous) time
axis, exactly as the per-trial loop did, so the arithmetic is unchanged.

#### `_hudgins_loop(X, dead=0.01)`

Reference implementation: the original one-trial-at-a-time version.

#### `_autocorr(X, order)`

Biased autocorrelation lags 0..order of mean-removed X -> (n, ch, order+1).

Same estimator as np.correlate(c, c, 'full')[N-1:N+order] / N: sum of the
overlapping product, divided by the full signal length.

#### `ar_coeffs(X, order=4)`

Yule-Walker AR coefficients per channel -> (n, ch*order).

Batched Levinson-Durbin: `order` vectorised recursion steps over all
(trial, channel) rows at once, replacing one scipy solve_toeplitz call per
channel per trial. Solves the same normal equations, so the coefficients
match the Toeplitz solve to floating-point noise.

#### `_ar_coeffs_loop(X, order=4)`

Reference implementation: the original solve_toeplitz-per-channel version.

#### `bandpower(X, bands=((20, 40), (40, 60), (60, 80), (80, 110)))`

#### `envelope_feats(X, points=ENV_POINTS)`

C.ENV_LP envelope, decimated to `points` per channel -> (n, ch*points).

filters.envelope() is the same rectify + low-pass QC and marker_repair
use, so the activation shape here is the one the rest of the pipeline
means by 'envelope'. Decimation is a boxcar mean over equal bins, which
is why nothing is lost by dropping from 250 samples to 25 points: the
envelope has no energy above C.ENV_LP.

#### `class Riemann`

Covariance -> tangent space (fit on train).

- `__init__(self)`
- `fit(self, X)`
- `transform(self, X)`
- `fit_transform(self, X)`

---

### 10. `emg_pipeline/classical.py`

Module 9 — classical classifiers (the set the paper's Methods describe).

**Imports from the package:** `config`

**Module constants:** `MODELS = ['lda', 'lda9+svm', 'svm_linear', 'svm_rbf', 'rf', 'mlp',...`

#### `make(name, n_classes=10)`

---

### 11. `emg_pipeline/evaluate.py`

Module 10 — per-fold metrics, their summary, permutation chance level, JSON save.

The confound control is Module 10b, confound.py.

**Imports from the package:** `config`

#### `metrics(y_true, y_pred, labels=None)`

#### `summarize(fold_metrics)`

#### `permutation_chance(fit_predict, F, y, fold_iter, n_perm=200, seed=C.SEED)`

Empirical chance: shuffle labels, rerun CV. Returns 95th percentile acc.

#### `print_cm(cm, labels)`

#### `save(path, obj)`

---

### 12. `emg_pipeline/train_classical.py`

Module 9b — run every classical model on every feature set.

python -m emg_pipeline.train_classical --subject harshith --mode blocked
python -m emg_pipeline.train_classical --subject harshith --final-test --model svm_rbf --features hudgins

**Imports from the package:** `classical`, `config`, `dataset`, `evaluate`, `features`

#### `featurize(name, Xtr, Xte)`

#### `main()`

Runs as a script (`__main__` block present).

---

### 13. `emg_pipeline/confound.py`

Module 10b — is the accuracy decoding, or session identity?

Runs the same model on three windows. If REST and DC-only stay far above
chance the classifier is reading the session, not the digit.

Which sessions count is decided exactly as dataset.build_subject() decides it:
a class needs `min_trials` repaired markers and `min_trials` epochs that fit
inside the window, or it is skipped. Omar Zero and Omar Four are the reason --
both are long enough to survive discover() but yield no usable markers, so
without the guard cut() hands back an empty array and the run dies before it
prints a table.

**Imports from the package:** `classical`, `config`, `dataset`, `epoching`, `evaluate`, `features`, `filters`, `marker_repair`

#### `load_window(subject, window, dc_only=False, min_trials=50)`

#### `cv(F, y, s, o, sp)`

Runs as a script (`__main__` block present).

---

### 14. `emg_pipeline/cnn_lstm.py`

Module 11 — CNN-LSTM for (B, 8, 375) EMG epochs.

The conv stack is a learned filter bank + envelope detector; the BiLSTM
integrates how the 8-channel activation pattern unfolds across the 1.5 s.
`out_dim` and the `Branch` split let this become one arm of the future
EMG+EEG fusion model without changes: `Branch(n_ch=14)` takes an EEG montage
at a different length and returns the same 128-d vector the EMG arm does.

`Branch(pool=...)` chooses how the BiLSTM's time steps collapse to that
vector. 'mean' is the default and the only one the reported results use.

**Module constants:** `POOLS = ('mean', 'last', 'attn')`

#### `class Branch(nn.Module)`

Conv filter bank -> BiLSTM -> one vector per trial.

pool:
    'mean'  average over time (default; what every reported number uses)
    'last'  the final hidden state of each direction, i.e. the forward
            LSTM at the last step concatenated with the backward LSTM at
            the last step *it* consumed. That is h_n, not seq[:, -1]:
            seq[:, -1] would pair the forward summary of the whole trial
            with a backward state that has seen exactly one time step.
    'attn'  one learned score per time step, softmax over time, weighted
            sum. Adds out_dim + 1 parameters and nothing else; the other
            two modes add none, so the default parameter count is
            unchanged.

- `__init__(self, n_ch=8, hidden=64, p=0.3, pool='mean')`
- `forward(self, x)`

#### `class CNNLSTM(nn.Module)`

- `__init__(self, n_ch=8, n_classes=10, hidden=64, p=0.3, pool='mean')`
- `forward(self, x)`

Runs as a script (`__main__` block present).

---

### 15. `emg_pipeline/train_deep.py`

Module 12 — training loop for CNNLSTM with augmentation + early stopping.

    python -m emg_pipeline.train_deep --subject harshith --mode blocked

Ablation switches, all off by default so the plain command above stays the
reported configuration: --no-augment, --pool {mean,last,attn}, and --tag to
keep a variant's JSON from overwriting the headline run. The epoch-window
ablation needs no switch -- it is a different cache, so point CIPHER_CACHE at
one built with a different C.EPOCH.

**Imports from the package:** `cnn_lstm`, `config`, `dataset`, `evaluate`

#### `augment(x, rng)`

#### `fit(Xtr, ytr, Xva, yva, n_classes, epochs=100, bs=32, lr=0.001, patience=20, seed=0, dev='cpu', verbose=False, augment_on=True, pool='mean')`

#### `predict(net, X, dev='cpu')`

#### `main()`

Runs as a script (`__main__` block present).

---

## `scripts/`

### 16. `scripts/audit_data.py`

Walk DATA_ROOT and report every CSV: usability, markers, noise, burst.

python scripts/audit_data.py                    # the usability table
python scripts/audit_data.py --force            # marker-reconstruction accuracy
python scripts/audit_data.py --force --subject omar

**Imports from the package:** `config`, `filters`, `io_brainflow`, `marker_repair`

#### `csv_paths(subject=None)`

#### `audit(subject=None)`

#### `force_table(subject=None)`

Reconstruct every session's grid from the envelope alone and, where the
session recorded real markers, score the reconstruction against them.

The period is taken from the C.CUE_PERIOD_S prior, NOT fitted to the
session's own markers — otherwise a session with markers would be graded on
an estimate that had already seen the answer. This is the path a
marker-less session actually takes.

err is reconstructed-minus-real at the nearest grid point, so it catches
drift across the record, not just the offset of the first cue.

Runs as a script (`__main__` block present).

---

### 17. `scripts/build_cache.py`

Build cache/<subject>.npz for the DIGIT subjects (harshith, omar).

    python scripts/build_cache.py              # every digit subject
    python scripts/build_cache.py harshith     # one of them

Thin wrapper over dataset.build_subject(). The word trees have their own
builders and are refused here by name (see the note below).

**Imports from the package:** `config`, `dataset`

---

### 18. `scripts/build_interleaved_cache.py`

Build cache/<subject>.npz for INTERLEAVED word recordings (all ten words
inside every session).

    python scripts/build_interleaved_cache.py v_words

Why this exists instead of build_words_cache.py
-----------------------------------------------
build_words_cache.py keys its session table by word: it requires exactly one
class in each sidecar, and it uses the word as the session id. That is the whole
point of the one-word-per-session pilot -- and it is exactly the confound the
interleaved recordings exist to remove. Here a session holds all ten words
shuffled, so:

    session id  = the recording      (0..9, chronological)
    label       = per CUE, from that cue's own sidecar entry

which is what makes `--mode session` (GroupKFold on the recording) a meaningful
protocol rather than a relabelling of `--mode blocked`.

Everything downstream is shared. The .npz schema, key for key, is the one
dataset.build_subject() writes, so load_subject / train_test / folds / the split
guard read this cache exactly like a digit cache.

Labels
------
From each cue's `label` field in the sidecar .cues.json, matched case-folded
against config.WORD_CLASSES. Folder names are never read -- they carry only a
session number.

The sidecar is not taken on trust. scripts/recorder.py also writes the class
index into the BrainFlow marker column as CUE_BASE + k, k indexing the session's
own `classes` list, so every cue is labelled twice by two independent paths. The
builder asserts the two agree on every trial it keeps.

Cue times
---------
From marker_repair.repair(), like every other subject. The sidecar supplies the
LABEL and the operator's ignore flags, never timing. Cue and marker are matched
by sample proximity (config.MAX_CUE_SKEW), which is what carries the label from one to
the other; a marker with no cue within that distance cannot be labelled and is
dropped as `orphan_marker` rather than guessed at.

Drop ledger
-----------
Every sidecar cue ends in exactly one bucket, assigned in DROP_ORDER, and the
buckets plus the surviving trials sum to the sidecar cue count:

    no_csv_marker  the program logged the cue but the marker row never reached
                   the CSV (V sessions 02 and 05, one cue each)
    orphan_marker  a CSV marker with no sidecar cue near it -- unlabellable
    pause_edge     last cue before a PAUSE / first after a RESUME
    ignored        the operator's +/-2 flag in the sidecar ("ignored": true)
    off_end        the epoch would run past the end of the recording
    amplitude/flat/imi/packet   qc.trial_mask

**Imports from the package:** `config`, `dataset`, `epoching`, `filters`, `io_brainflow`, `marker_repair`, `qc`

**Module constants:** `DROP_ORDER = ('no_csv_marker', 'orphan_marker', 'pause_edge', 'ignored...`

#### `sessions(root)`

Yield (sidecar path, sidecar dict, cues) per session, chronologically.

A session qualifies when it carries at least C.WORD_MIN_CUES cues and its
sidecar declares MORE THAN ONE class -- a one-word session in an interleaved
tree is a recorder mistake, not something to fold in silently.

#### `build_session(sidecar_path, side)`

Epoch one interleaved session and account for every sidecar cue.

Returns the surviving epochs AND their labels, plus a drop ledger whose
buckets plus n_trials equal n_cues.

#### `session_markers(sidecar_path, side)`

(kept cue samples, {sample: word}, Recording, info) before epoching.

The same cue set build_session() epochs -- repair() plus the orphan,
pause-edge and operator-ignore drops -- handed back without a window
applied, so a caller that needs a different window (the REST control, say)
cuts the identical trials at a different offset and runs its own QC. The
label map covers every one of those markers.

#### `build(name, out_dir=C.CACHE_DIR, min_trials=50)`

Runs as a script (`__main__` block present).

---

### 19. `scripts/build_words_cache.py`

Build cache/<subject>.npz for the ONE-WORD-PER-SESSION word recordings.

    python scripts/build_words_cache.py harshith_words b_words

Why this exists instead of dataset.build_subject()
--------------------------------------------------
build_subject() enumerates C.CLASSES (the ten digits) and asks
io_brainflow.label_from_path() which class each CSV holds -- i.e. it reads the
label off the folder name. The word sessions are labelled by their sidecar
.cues.json "classes" field, and folder names must NOT be trusted. There is no
argument to build_subject() that changes either behaviour, so the word trees
get their own builder.

Everything downstream is shared: the .npz schema, key for key, is the one
build_subject() writes, so dataset.load_subject / train_test / folds / stats
read a word cache exactly like a digit cache, split guard included. The sealing
rule is build_subject()'s own, dataset.seal_split(): the last TEST_FRAC of
every session, in time.

Cue times
---------
Cue times come from marker_repair.repair(), like every other subject. The
sidecar is used for LABELS and for the operator's ignore flags -- never for
timing. (An earlier revision took timing from the sidecar because repair()
rejected any session containing an operator pause and replaced its real markers
with a grid reconstructed straight through the pause. repair() is now
segment-aware, so that workaround is gone.)

Drop ledger
-----------
Every sidecar cue ends in exactly one bucket, assigned in DROP_ORDER, and the
buckets plus the surviving trials sum to the sidecar cue count:

    no_csv_marker  the stimulus program logged the cue but the marker row never
                   reached the CSV (one cue, in Harshith - Pain)
    pause_edge     last cue before a PAUSE / first after a RESUME, and anything
                   stranded inside a pause gap
    ignored        the operator's +/-2 flag in the sidecar ("ignored": true)
    off_end        the [0, 1.5] s epoch would run past the end of the recording
    amplitude/flat/imi/packet   qc.trial_mask

**Imports from the package:** `config`, `dataset`, `epoching`, `filters`, `io_brainflow`, `marker_repair`, `qc`

**Module constants:** `DROP_ORDER = ('no_csv_marker', 'pause_edge', 'ignored', 'off_end', *RU...`

#### `sessions(root)`

Yield (sidecar path, word, sidecar dict, cues) for every non-fragment session.

#### `leading_trim(rec)`

How many rows read_brainflow_csv trimmed off the front of this file.

Sidecar cue samples index the UNTRIMMED file; rec.markers index the trimmed
signal. Recovered from the note the reader leaves rather than re-reading the
CSV. Shared with build_interleaved_cache.py.

#### `session_markers(sidecar_path, side)`

(kept cue samples, Recording, info) for one session, before epoching.

The same cue times build_session() epochs -- repair() plus the pause-edge
and operator-ignore drops -- handed back without a window applied, so a
caller that needs a different window (confound.py's REST, say) cuts the
identical trial set at a different offset.

#### `build_session(sidecar_path, side)`

Epoch one session and account for every sidecar cue.

Returns a dict with the surviving epochs, the marker provenance, and a drop
ledger whose buckets plus n_trials equal n_cues.

#### `build(name, out_dir=C.CACHE_DIR, min_trials=50)`

Runs as a script (`__main__` block present).

---

### 20. `scripts/code_reference.py`

Generate docs/CODE_REFERENCE.md from the source tree: every .py in emg_pipeline/,
scripts/ and tests/, their docstrings, signatures, constants, imports and CLIs.

    python scripts/code_reference.py            # rewrites docs/CODE_REFERENCE.md

Everything in the document is read from the files with `ast`; nothing is typed
by hand, so it cannot drift from the code. Rerun it after any change to a
signature, docstring or constant. It never imports the modules it documents.

**Module constants:** `ROOT = Path(__file__).resolve().parents[1]`, `OUT = ROOT / 'docs' / 'CODE_REFERENCE.md'`, `PKG = 'emg_pipeline'`, `PIPELINE_ORDER = ['__init__', 'config', 'io_brainflow', 'filters', 'marker...`

#### `tracked(pattern)`

#### `ordered(paths)`

#### `parse(path)`

#### `first_line(doc)`

#### `signature(fn)`

#### `const_value(node, limit=60)`

#### `module_imports(tree)`

Package modules this file imports (emg_pipeline.X or .X).

#### `argparse_flags(tree)`

#### `usage_lines(doc)`

Indented `python ...` lines in a module docstring are its usage examples.

#### `has_main(tree)`

#### `doc_block(doc, indent='')`

A docstring as Markdown paragraphs, verbatim, code-indented lines kept.

#### `render_module(path, tree, number)`

#### `main()`

Runs as a script (`__main__` block present).

---

### 21. `scripts/hash_manifest.py`

SHA256 manifest for the raw recordings -> manifest.csv (repo root)

    python scripts/hash_manifest.py            # regenerate the manifest
    python scripts/hash_manifest.py --verify   # check the tree against it

Raw recordings are the only irreplaceable artefact in this project; caches,
results and reports are all regenerable.  This script is the integrity net.

Every path is stored relative to `C.DATA_ROOT`, so all five subjects in
`C.SUBJECTS` sit under one root and one manifest.  (The 27 Aug 2026 manifest
was stitched together from per-tree scans with each path relative to its own
tree, which left the V tree uncovered entirely and made the file impossible to
re-derive; a hand regeneration on 29 Aug then silently dropped a row.  Hence a
script rather than a shell one-liner.)

The manifest lives at the REPO ROOT, not under `data/`, because `data/` is
gitignored -- an integrity manifest that cannot be committed protects nothing.
`data/manifest.csv` was an untracked second copy and is the one that drifted.

Format is unchanged from that manifest -- a two-column CSV, `"f","Hash"`,
backslash-separated leading-backslash paths, uppercase hex -- so anything that
read the old file still reads this one.

**Imports from the package:** `config`

#### `_sha256(path)`

#### `walk()`

Every file under every subject tree, as (relpath, abspath), sorted.

Sorted so the manifest is byte-stable across runs and machines: a diff
between two regenerations then means the DATA changed, not the walk order.

#### `generate(path)`

#### `verify(path)`

Runs as a script (`__main__` block present).

---

### 22. `scripts/interleaved_pilot.py`

Confound control, per-word channels and cross-subject transfer for the
INTERLEAVED word subject -> results/V_INTERLEAVED.json

    python scripts/interleaved_pilot.py --perm 200

The classical sweep itself is NOT here: with a session id that is a recording
rather than a word, `python -m emg_pipeline.train_classical --subject v_words
--mode {blocked,session}` is finally the right command, and it is the one run.
This script covers the parts that have no module entry point:

  * the confound control, which emg_pipeline/confound.py cannot run because it
    enumerates C.CLASSES and discovers one file per class;
  * cross-subject transfer against the one-word-per-session pilot subjects;
  * per-word top-2 channels.

Everything within a subject runs on the TRAIN portion only, through
dataset.folds(..., split=), so the sealed-split guard is structural.
--final-test is never invoked. The sealed rows are counted, never read.

The one exception is the cross-subject arm, which evaluates on ALL of the test
subject's trials: that subject contributed nothing to training and no choice was
made on them, so their sealed rows carry no selection pressure and are not spent.
This is the pilot's rule, unchanged, so the numbers are comparable.

**Imports from the package:** `classical`, `config`, `dataset`, `epoching`, `evaluate`, `features`, `filters`, `marker_repair`, `qc`, `train_classical`

#### `rows(name, split_want=None)`

#### `load_window(name, window, dc_only=False)`

confound.load_window() for the interleaved subject.

Same three windows, same hudgins/LDA, same sealing rule as everywhere else.
What differs from emg_pipeline/confound.py is only session discovery and the
cue times: a session is a RECORDING holding all ten words, and the trials are
the exact set build_interleaved_cache keeps, re-cut at this window with this
window's own QC pass.

Returns features, word labels, RECORDING ids, order, split. Note `y` and `s`
are now different quantities -- in the one-word-per-session pilot they were
the same array, which is the whole confound.

#### `confound(name, modes=('blocked', 'session'))`

#### `_words_present(name)`

#### `cross(src, dst, recentre=False)`

Train on src's TRAIN portion; evaluate on ALL of dst's trials.

Identical in rule to scripts/words_pilot.py cross(), so the V numbers sit
beside the pilot's on the same footing.

#### `top2_channels(name)`

Per word, the 2 channels that separate it best from the other words.

Cohen's d on log burst RMS, one word vs the rest, TRAIN rows only.

#### `per_session(name, feature='riemann', model='lda9+svm')`

Leave-one-session-out accuracy, session by session.

The spread across held-out recordings is the thing --mode session is
actually measuring, and a mean +/- sd hides it.

#### `main()`

Runs as a script (`__main__` block present).

---

### 23. `scripts/interleaved_report.py`

Render results/V_INTERLEAVED.md from the JSONs already on disk.

    python scripts/interleaved_report.py      # writes the .md and prints it

Reads only:
    results/V_INTERLEAVED.json          (confound, per-session, cross, top2)
    results/V_DC_DECOMPOSITION.json     (DC split into mean-only / sd-only)
    results/classical_v_words_{blocked,session}.json
    results/cnn_lstm_v_words_{blocked,session}.json
    results/WORDS_PILOT.json            (the one-word-per-session baseline)

Never retrains, never opens a cache, never touches an epoch -- sealed or not.
Separate from interleaved_pilot.py for the same reason words_report.py is
separate from words_pilot.py: the report can be re-rendered after a crash
without re-running an hour of sweeps.

**Imports from the package:** `config`

**Module constants:** `MODES = ('blocked', 'session')`, `PILOT = C.WORD_SUBJECT_TITLES`, `NONDET = 'ensemble'`

#### `pct(x, nd=1)`

#### `pm(v)`

[mean, sd] -> '74.4 +/- 3.5%'.

#### `load(name)`

#### `confound_section(R, DC, PJ)`

Burst / rest / DC-only, interleaved vs the one-word-per-session pilot.

This is the headline and it leads the report on purpose. In the pilot each
session WAS a word, so any per-session drift -- electrode DC offset above
all -- was a perfect label. DC-only there reads 98%, which is not speech.
The interleaved design shuffles all ten words inside every session, so the
same probe has nothing left to exploit.

#### `best_cell(sweep)`

Best (feature/model, [mean, sd]) in a sweep; ensemble flagged, not dropped.

#### `accuracy_section(cls, deep)`

#### `cross_section(R)`

#### `per_session_section(R)`

#### `main()`

Runs as a script (`__main__` block present).

---

### 24. `scripts/plot_dropped.py`

Plot every trial QC threw away, so rejections can be checked by eye.

  python scripts/plot_dropped.py                     # both subjects
  python scripts/plot_dropped.py harshith
  python scripts/plot_dropped.py --outdir results/qc

Writes results/qc/<subject>_<class>_<trial>.png -- 8 channels stacked, the
epoch window [0, 1.5 s] after the cue -- and prints one summary line per
dropped trial (reason, worst channel, peak vs the session's median peak).

The epochs are re-cut from the CSVs exactly as dataset.build_subject cuts
them (same discover / repair / emg_filter / cut / trial_mask chain), because
the cache keeps only the survivors in X. The reasons are then checked against
`qc_reason` in cache/<subject>.npz when that file exists, so a drift between
what was cached and what this script draws is reported instead of hidden.

**Imports from the package:** `config`, `dataset`, `epoching`, `filters`, `marker_repair`, `qc`

#### `dropped_trials(subject, min_trials=50)`

Re-run the cache-build chain; yield one dict per rejected trial.

#### `plot_trial(d, outdir)`

8 channels stacked, one PNG. Red = the channel that tripped the rule.

#### `check_cache(subject, found)`

Compare against qc_reason in the cache, if the cache has been built.

#### `main()`

Runs as a script (`__main__` block present).

---

### 25. `scripts/recorder.py`

Cued EMG recording for the OpenBCI Cyton via BrainFlow.

Replaces `cyton_marker_logger.py` for every future session. It exists to fix
the four data-collection failures documented in `docs/DATA_AUDIT.md`:

* **zero-marker sessions** — four Harshith sessions recorded no markers at all
  and had to have their cue grid reconstructed from the EMG envelope. Here the
  marker is inserted by the same code that draws the cue, and a sidecar JSON is
  written next to the CSV so labels survive even if the marker channel fails
  again.
* **one-digit-per-session confound** — every digit was its own recording, so a
  classifier reaches 100 % from DC offsets alone. The default session now
  interleaves all ten classes.
* **unlogged restarts** — pause/resume/ignore are markers *and* sidecar
  entries, so the operator's interventions are in the record.
* **label-by-folder-name** — the label of every cue is written per trial.

Marker codes (`config.MARKER_CODES`, imported, never re-typed here):

    cue for class k (0-based, index into this session's class list)
                             -> CUE_BASE + k  == 1.0 .. n_classes
    PAUSE                    -> 90.0
    RESUME                   -> 91.0
    IGNORE                   -> 92.0

`io_brainflow.read_brainflow_csv` splits the marker column by code: cues
(`CUE_BASE + k`) go to `Recording.markers`, codes >= 90 go to
`Recording.control_idx`, so a pause or ignore can never be epoched as a trial,
and `marker_repair` segments the session at PAUSE/RESUME pairs. The sidecar is
the source of truth for labels; the marker channel remains the precise
sample-accurate anchor.

Sidecar layout — written to `<csv stem>.cues.json` beside the CSV, rewritten in
full after every cue so a crash loses at most the cue in flight:

    {"subject", "started_unix", "seed", "cue_period_s", "cue_on_s", "jitter_s",
     "classes", "cues": [{"sample", "label", "t_unix", "ignored", "reason"}],
     "pauses": [{"pause_sample", "resume_sample"}], "notes", ...}

`sample` is `BoardShim.get_board_data_count()` read immediately before
`insert_marker()`, i.e. the number of samples the board had delivered at that
moment. It is good to about one packet (~1 sample at 250 Hz) and is meant for
cross-checking and for salvaging sessions where markers fail — the marker
channel, not this field, is the anchor epoching uses. Note also that
`read_brainflow_csv` trims leading all-zero EMG rows, so CSV row indices can
sit a constant offset below these values; the end-of-session cross-check
reports that offset and the residual scatter around it.

Presentation (Task 14): the interactive session runs in a fullscreen tkinter
window (stdlib, no new dependency) — huge centred cue text for `config.CUE_ON_S`
seconds, then a fixation cross for the rest of the interval; a top progress bar,
a live per-channel contact monitor, and a pre-cue contact-gate screen that
warns on railed/flat channels but never blocks Start. Everything below the
display is unchanged: the same
`BoardIO`, marker codes, sidecar, cross-check, and cue loop that the headless
tests drive with `FakeBoard`/`ScriptedKeys`/`VirtualClock`. `--no-gui` falls
back to the in-place terminal UI (used on headless machines and in `--selftest`).

Usage:

    python scripts/recorder.py                 # interactive fullscreen GUI session
    python scripts/recorder.py --no-gui        # legacy in-place terminal UI
    python scripts/recorder.py --selftest      # 30 s FakeBoard run, no hardware
    python scripts/recorder.py --selftest --fast   # same on a virtual clock
    python scripts/recorder.py --selftest --gui    # preview the GUI on FakeBoard

**Imports from the package:** `config`, `io_brainflow`

**Module constants:** `DEFAULT_REPS = 10`, `DEFAULT_JITTER_S = 0.5`, `DEFAULT_PORT = 'COM5'`, `LEAD_IN_S = 3.0`, `CONTACT_CHECK_S = 5.0`, `POLL_S = 0.02`, `STD_REFRESH_S = 2.0`, `RAIL_MEAN_UV = 100000.0`, `NEAR_RAIL_MEAN_UV = 50000.0`, `MAX_RUN = 2`, `PLAN_ATTEMPTS = 200`, `RECORDER_VERSION = 1`, `CUE_ON_MIN_S = 0.2`, `MIN_REST_S = 1.0`, `JITTER_REST_MARGIN_S = 0.5`, `WORD_SET = ['eat', 'yes', 'no', 'stop', 'help', 'food', 'pain', 'lef...`, `GUI_MIN_FONT_PX = 48`, `GUI_CUE_REF_CHARS = 5`, `GUI_CHAR_FRAC = 0.6`, `GUI_CROSS_FRAC = 0.045`, `GUI_TOAST_S = 1.8`, `GUI_BAR_CAP_UV = 50.0`, `GUI_FLASH_S = 0.6`, `HELP_AUTO_CLOSE_S = 5.0`, `HINT_LINE = 'H help · P pause · R resume · X void ±2 · 1-8 hide/show ...`, `HOTKEYS = [('H  or  ?', 'this help (cueing continues underneath; au...`, `GATE_HOTKEYS = [('Start', 'begin the session now -- always armed; if any...`, `CUE_BASE = C.MARKER_CODES['CUE_BASE']`, `PAUSE_CODE = C.MARKER_CODES['PAUSE']`, `RESUME_CODE = C.MARKER_CODES['RESUME']`, `IGNORE_CODE = C.MARKER_CODES['IGNORE']`, `CONTROL_CODES = (PAUSE_CODE, RESUME_CODE, IGNORE_CODE)`, `FONT = {'A': ('.##.', '#..#', '####', '#..#', '#..#'), 'B': ('##...`, `_UNKNOWN = ('####', '#..#', '#..#', '#..#', '####')`, `SIDECAR_KEYS = ('subject', 'started_unix', 'seed', 'cue_period_s', 'jitt...`, `SIDECAR_CUE_KEYS = ('sample', 'label', 't_unix', 'ignored', 'reason')`, `SIDECAR_PAUSE_KEYS = ('pause_sample', 'resume_sample')`, `REPO_ROOT = Path(__file__).resolve().parents[1]`, `DEFAULT_DATA_ROOT = REPO_ROOT / 'data'`

#### `cue_code(k: int) -> float`

Marker value for class index k (0-based within the session's classes).

#### `is_cue_code(value: float, n_classes: int) -> bool`

True for cue markers, False for the >= 90 control codes and for 0.

#### `class_from_code(value: float) -> int`

Inverse of cue_code().

#### `build_cue_list(classes, reps, rng, max_run=MAX_RUN)`

`reps` of every class, shuffled, with no run of more than `max_run`.

A single-class session cannot satisfy the run constraint (and reproduces
the session confound); it is allowed, unconstrained, with a warning
printed by the interview.

#### `_draw(classes, reps, rng, max_run, greedy)`

#### `build_intervals(n_cues, period, jitter, rng)`

Gap in seconds from cue i to cue i+1, for i in 0..n_cues-2.

Jittered so the subject cannot learn to anticipate the cue and so the
fixed-5-s-grid assumption `marker_repair` had to make is retired.

#### `class SessionPlan`

Fields: `subject`, `classes`, `reps`, `period_s`, `jitter_s`, `cue_on_s`, `seed`, `started_unix`, `cues`, `intervals`, `csv_path`, `port`

- `n_cues(self)`
- `est_duration_s(self)`
- `describe(self)`

#### `make_plan(subject, classes, reps, period, jitter, seed, started_unix, csv_path=None, port=None, cue_on=None)`

#### `class BoardIO`

Thin wrapper over `BoardShim` so the session loop can be tested.

brainflow is imported lazily: tests and `--selftest` run with FakeBoard on
machines that have never seen a Cyton.

Deliberately offers no `get_board_data()`: that call *drains* the ring
buffer, which would make `get_board_data_count()` (our sidecar sample
index) stop tracking total samples. `current_data()` peeks instead.

- `__init__(self, serial_port, board_id=None)`
- `prepare(self)`
- `start(self, csv_path, num_samples=450000)`
- `sample_count(self) -> int`
- `insert_marker(self, code) -> None`
- `current_data(self, n) -> np.ndarray`
- `stop(self)`
- `release(self)`

#### `class FakeBoard`

Hardware-free stand-in with BoardIO's surface.

Samples advance off the injected clock, and `stop()` writes a
BrainFlow-RAW CSV containing the markers that were inserted, so the
end-of-session cross-check runs for real. Markers land on exactly the row
`insert_marker` reported, which a real board only manages to within a
packet.

- `__init__(self, clock=time.monotonic, now=time.time, seed=0, amplitude_uv=20.0, dc_uv=None, flat_channels=())`
- `prepare(self)`
- `start(self, csv_path, num_samples=450000)`
- `sample_count(self) -> int`
- `insert_marker(self, code) -> None`
- `current_data(self, n) -> np.ndarray`
- `stop(self)`
- `release(self)`
- `cue_markers(self, n_classes)`
- `control_markers(self)`
- `_write_csv(self)`

#### `list_serial_ports()`

Candidate serial ports, best effort, without adding a dependency.

#### `class KeyReader`

Non-blocking single-key reader (msvcrt on Windows, termios elsewhere).

- `__init__(self)`
- `get(self)`
- `close(self)`

#### `class ScriptedKeys`

Keys "pressed" on a schedule — used by the tests and by --selftest.

`schedule` maps a completed cue index to [(key, delay_s), ...]; the key is
delivered on the first poll at least `delay_s` after that cue fired, on the
same clock the session uses.

- `__init__(self, schedule, clock)`
- `on_cue_done(self, index)`
- `get(self)`
- `close(self)`

#### `big_text(word, on='#', off=' ')`

5-line block rendering of `word`, for reading across the room.

#### `fmt_hms(seconds)`

#### `_enable_vt()`

Turn on ANSI escape handling in legacy Windows consoles.

#### `block_char(stream)`

U+2588 if the terminal can encode it, '#' on a legacy code page.

#### `class Display`

In-place terminal UI. Uses rich when installed, plain ANSI otherwise.

- `__init__(self, stream=None, use_rich=True)`
- `start(self)`
- `render(self, state)`
- `update(self, state)`
- `stop(self)`
- `message(self, text)`

#### `class NullDisplay(Display)`

Silent display for tests.

- `__init__(self)`
- `start(self)`
- `update(self, state)`
- `stop(self)`
- `message(self, text)`

#### `cue_font_px(screen_w, screen_h, ref_chars=GUI_CUE_REF_CHARS, char_frac=GUI_CHAR_FRAC)`

Pixel font size for the huge cue text.

Sized so a `ref_chars`-character cue fills about half the screen width
(advance width ~= char_frac * font px for a bold sans), capped so the glyph
still fits vertically, floored so tiny screens stay legible. Pure and
display-free, so it is unit-tested without opening a window.

#### `contact_problems(stds, means)`

Flat/railed failures for the GUI gate — same rule as contact_check().

Near-rail is only a warning there, so it is not a problem here either; a
channel passes iff it is neither flat nor railed.

#### `channel_passes(std, mean)`

True when a single channel is neither flat nor railed.

#### `gate_ok(stds, means)`

True iff every channel passes. No longer gates Start (the gate is
warn-but-allow): it now decides whether clicking Start counts as an override
and whether the red warning line shows. Pure and visibility-blind: hiding a
bar (ChannelView) is display only and can never change this verdict, so a
hidden failing channel is still counted, never silently excused.

#### `gate_click_outcome(stds, means)`

Result of clicking the always-armed Start button: (proceed, overridden).

Warn-but-allow: Start always proceeds. The click is logged as an override
exactly when one or more channels are failing (railed/flat), i.e. whenever
gate_ok() is False -- the same override flag the old "start anyway" button
used to set. Pure, so it is unit-tested with no window.

#### `gate_warning_line(stds, means, have=True)`

The red warning shown on the contact gate, or '' when every channel
passes. Display only: it never changes whether Start proceeds. `have` is
False before any data has flowed.

#### `help_overlay_text(rows)`

Body for the H/? overlay: a title, one line per (key, description) row,
and the note that cueing keeps running underneath so the operator is not
fooled into thinking the session paused.

#### `class ChannelView`

Display-only show/hide state for the per-channel contact bars.

Keys '1'..'8' flip one channel's bar, '0' restores all. Nothing here feeds
the gate's pass/fail logic (contact_problems / channel_passes / gate_ok) --
a hidden channel is invisible, not excused. `reveal_blockers` un-hides (and
briefly flashes) any hidden channel that is failing, so an invisible bar can
never quietly block Start. Pure, so it is unit-tested with no window.

- `__init__(self, n=C.N_CH)`
- `handle_key(self, key)` — Consume '0'..'8'; return True iff `key` was a visibility key.
- `is_hidden(self, ch)`
- `unhide(self, ch, now=0.0, flash_s=0.0)` — Force a channel visible and arm its flash.
- `reveal_blockers(self, passes, now=0.0, flash_s=0.0)` — Un-hide + flash every hidden channel that is failing (blocks Start).
- `is_flashing(self, ch, now)`

#### `class HelpOverlay`

The H / ? hotkey legend. Non-modal on purpose: opening it never pauses the
cue loop, so it self-closes after `auto_close_s` to guarantee no cue is missed
while it is up; any key also closes it. Pure state, unit-tested with no window.

- `__init__(self, auto_close_s=HELP_AUTO_CLOSE_S)`
- `toggle(self, now)`
- `close(self)`
- `on_key(self)` — Any key while the overlay is up just closes it (and is swallowed).
- `tick(self, now)` — Auto-close once the timer elapses; returns True while still open.

#### `class GuiKeys`

Key source fed by tkinter key bindings; drains like KeyReader/ScriptedKeys.

Bindings on the window push single chars in here; Session.run() pops them
through get(). Having no on_cue_done() keeps Session's scripted-keys hook
dormant, exactly like the real KeyReader.

- `__init__(self)`
- `push(self, key)`
- `get(self)`
- `close(self)`

#### `class TkDisplay`

Fullscreen tkinter cueing UI with Display's start/update/stop/message
surface, plus contact_gate() for the pre-cue screen. Presentation only.

- `__init__(self, keys=None, fullscreen=True, cursor_hide=True)`
- `_build_items(self)`
- `_bind_keys(self)`
- `_show(self, item)`
- `_hide(self, item)`
- `_pump(self)`
- `_on_close(self)`
- `_reveal(self, cursor)`
- `start(self)`
- `update(self, state)`
- `_center(self, text, fill, font)`
- `message(self, text)`
- `stop(self)`
- `close(self)`
- `end_screen(self, outdir, csv_path, sidecar_path, ok, warn=None, sleep=time.sleep)` — Final screen: the output path, prominent. Blocks until a key/click.
- `contact_gate(self, board, sleep=time.sleep, out=print, seconds=CONTACT_CHECK_S)` — Live per-channel bars; Start is always armed (warn-but-allow).

#### `class Sidecar`

The labels' source of truth. Rewritten in full after every event.

- `__init__(self, path, plan, csv_path, notes='')`
- `add_cue(self, sample, label, t_unix, ignored=False, reason=None)`
- `mark_ignored(self, index, reason)`
- `add_pause(self, sample)`
- `add_resume(self, sample)`
- `note(self, text)`
- `write(self)`

#### `validate_sidecar(data, spec_keys=SIDECAR_KEYS)`

Return the list of Task-12-spec violations (empty == valid).

#### `class Session`

The cue loop. Every clock, key and board call is injectable.

- `__init__(self, plan, board, sidecar, display=None, keys=None, clock=time.monotonic, sleep=time.sleep, now=time.time)`
- `_mark(self, code)` — Sample index first, then the marker: they are one packet apart.
- `_interval_before(self, index)`
- `_eta_s(self, next_due)`
- `_refresh_stds(self)`
- `_state(self, next_due)`
- `_handle_key(self, key)`
- `_ignore(self)` — Void the 2 completed cues either side of the press, and the next 2.
- `_note(self, text)`
- `run(self)`

#### `contact_check(board, sleep=time.sleep, seconds=CONTACT_CHECK_S, out=print)`

Refuse to cue until data flows and no channel is flat or railed.

#### `marker_column(path)`

Nonzero (row index, code) pairs straight out of the written CSV.

#### `cross_check(csv_path, sidecar_data, out=print)`

Reload the finished CSV and confirm it agrees with the sidecar.

PASS requires the number *and order* of cue-range markers in the CSV to
match the cues the sidecar says were issued. min_seconds=0 because a
partial or self-test session is legitimately short; the fragment guard is
for the analysis path, not for a file we just wrote.

#### `ask(prompt, default=None, cast=str, valid=None, input_fn=input)`

#### `interview(args, input_fn=input, out=print)`

Collect the session parameters; returns a dict, no side effects.

#### `confirm_start(plan, outdir, input_fn=input, out=print)`

#### `parse_classes(text)`

Comma-separated text -> list of non-empty class names.

#### `wordset_preset(wordset)`

Comma-joined default class text for a radio choice ('digits' | 'words').

#### `setname_for(classes)`

Folder tag for a class list: the two presets keep their names, any edit
is 'custom' (so labels never silently depend on which preset was touched).

#### `rest_range(cue_on, period, jitter)`

(min, max) seconds of rest between the cue clearing and the next cue: the
inter-cue interval (period +/- jitter) minus the on-screen time. This is the
number the operator actually reasons about, so the dialog shows it live.

#### `rest_range_str(cue_on, period, jitter)`

'rest: lo-hi s' for the dialog's live readout.

#### `timing_errors(cue_on, period, jitter)`

Reasons the three cue timings are invalid ([] == valid). A None field
(blank or unparseable in the dialog) counts as invalid. Shared by DialogState
and the terminal interview so the two paths validate identically:

    cue_on > CUE_ON_MIN_S
    period >= cue_on + MIN_REST_S                    (>= 1 s rest nominally)
    0 <= jitter <= period - cue_on - JITTER_REST_MARGIN_S
                                (shortest interval still leaves >= 0.5 s rest)

Checked in order, so a later bound (which depends on the earlier fields) is
only reported once the fields it needs are themselves valid.

#### `class DialogState`

Headless model of the startup dialog.

Holds every field the tk dialog shows -- subject, the word-set radio +
editable class box, reps, and (in the Advanced section) cue on-screen time,
cue period, jitter and serial port -- derives the class list / setname and
the live rest range, and decides whether OK may proceed. The tk dialog is a
thin shell over this, so all validation is unit-tested with no display
server. Every parameter the terminal interview collects has a field here (the
drift guard asserts the two paths cover the same set), so no default is
reachable from one path but hidden in the other -- the bug that let --port
reach the terminal interview but never the GUI.

- `__init__(self, subject='', wordset='digits', reps=DEFAULT_REPS, cue_on=None, period=None, jitter=None, port=None)`
- `choose(self, wordset)` — Radio selection: refill the editable box from that preset.
- `classes(self)`
- `setname(self)`
- `rest_hint(self)` — Live 'rest: lo-hi s' readout, or 'rest: --' while a timing is blank.
- `errors(self)` — Every reason OK is disabled ([] == valid); the dialog shows errors[0]
- `can_proceed(self)`
- `resolve(self)` — cfg dict (subject, classes, reps, cue_on, period, jitter, port,

#### `gui_interview(args, root=None)`

Startup dialog shown before the fullscreen session.

Top section (unchanged): subject, word-set radios + editable class box, reps.
A collapsed 'Advanced' section -- the toggle button expands it -- exposes every
remaining session parameter, each pre-filled with its current default (or the
matching --cue-on/--period/--jitter/--port flag): cue on-screen time, cue
period, jitter, and serial port. So everything the terminal interview can set,
the dialog can set too -- no more silent defaults the operator can't reach.
OK is live-validated against DialogState and stays disabled with a red reason
while any field is invalid; the derived rest range updates as the timings
change. Returns a cfg dict (subject, classes, reps, cue_on, period, jitter,
port, setname) or None if cancelled.

#### `data_root_or_fallback()`

(root, warn): where sessions are written. CIPHER_DATA wins if set;
otherwise sessions land in the project's own data/ folder (DEFAULT_DATA_ROOT)
-- a stable, intentional default, so warn is None either way.

#### `make_session_dir(subject, setname, started_unix, data_root=None)`

Build and create the session directory, never prompted:

    <root>/<subject>_interleaved/<YYYY-MM-DD>/<setname>_<HHMM>/

A '_2', '_3' ... suffix is added if another session already started this
minute, so two sessions never collide. Returns (outdir, warn); warn is an
optional message for callers to surface (currently always None -- the
default data root needs no warning).

#### `class VirtualClock`

Monotonic clock whose only way forward is sleep(); makes tests instant.

- `__init__(self, t0=1000.0, unix0=1700000000.0)`
- `__call__(self)`
- `sleep(self, seconds)`
- `now(self)`

#### `paths_for(outdir, subject, started_unix)`

#### `run_session(plan, board, csv_path, sidecar_path, display, keys, clock=time.monotonic, sleep=time.sleep, now=time.time, out=print, check_contact=True, notes='')`

Prepare -> stream -> contact check -> cue loop -> cross-check.

#### `selftest(args, out=print)`

30 s FakeBoard session: 6 cues, one pause, one ignore, cross-check.

#### `main(argv=None)`

Runs as a script (`__main__` block present).

---

### 26. `scripts/results_page.py`

Render results/RESULTS.html, the ten-minute reviewer brief, from results/*.json.

    python scripts/results_page.py                      # writes results/RESULTS.html
    python scripts/results_page.py --fragment out.html  # also a head-less copy for hosting

Every number on the page is read from a results JSON (or from config.py for
acquisition constants); nothing is typed by hand. Reads only summaries and
counts; never opens a cache or an epoch. Rerun it after any results JSON
changes.

**Imports from the package:** `config`

**Module constants:** `WORDS = C.WORD_CLASSES`, `TITLE = 'CIPHER Results Brief'`, `CSS = '\n<link rel="preconnect" href="https://fonts.googleapis....`

#### `load(name)`

#### `cm_total(cm)`

#### `best_deterministic(sweep)`

Best feature/model cell in a train_classical sweep, ensemble excluded
(it soft-votes over a random forest and moves between runs).

#### `best_cross(d)`

#### `pct(x, nd=1)`

#### `pm(v)`

#### `pts(x)`

#### `pval(p)`

#### `td(x, cls='')`

#### `table(head, rows, cls='', caption=None)`

#### `build()`

#### `main()`

Runs as a script (`__main__` block present).

---

### 27. `scripts/verify_interleaved_cache.py`

Assert that cache/<subject>.npz really is a confound-free interleaved cache.

    python scripts/verify_interleaved_cache.py v_words

Every check is an assertion, not a printout to be eyeballed: the point of the
interleaved recording is that `session` and `y` are INDEPENDENT, and that is a
property worth failing on rather than reading off a table.

Counts sealed rows; never reads X[test].

**Imports from the package:** `config`, `dataset`

#### `verify(name)`

Runs as a script (`__main__` block present).

---

### 28. `scripts/verify_words_cache.py`

Integrity audit for the word caches: corruption, duplication, provenance.

    python scripts/verify_words_cache.py

Read-only. Validates cache/<word subject>.npz against the raw CSVs and sidecars.
It reads the sealed rows' *values* to check them for corruption and duplication,
which spends nothing: no label is predicted, no model is fit, no choice is made.
Every check prints PASS or FAIL; exit code is nonzero if anything failed.

**Imports from the package:** `config`, `dataset`

**Module constants:** `FAILS = []`

#### `check(ok, label, detail='')`

#### `row_hashes(X)`

One stable hash per trial, for exact-duplicate detection.

#### `audit_source_tree(name)`

#### `audit_cache(name)`

#### `audit_recut(name, meta, X, y, sess, order, split)`

Rebuild every word's epochs from the raw CSV and compare to the cache.

The strongest check available: if the cache were misaligned, mislabelled or
stitched from the wrong file, the arrays would not match bit for bit.

#### `audit_cross(caches)`

#### `main()`

Runs as a script (`__main__` block present).

---

### 29. `scripts/words_pilot.py`

Word pilot: sweep, confound control and cross-subject transfer -> results/WORDS_PILOT.md

    python scripts/words_pilot.py

Reads cache/harshith_words.npz and cache/b_words.npz (scripts/build_words_cache.py).
Everything within a subject runs on the TRAIN portion only, through
dataset.folds(..., split=) so the sealed-split guard is structural. --final-test
is never invoked on a word subject; the sealed word rows are counted, never read.

The one exception is the cross-subject arm, which evaluates on ALL of the test
subject's trials: that subject contributed nothing to training and no choice was
made on them, so their sealed rows carry no selection pressure and are not spent.

**Imports from the package:** `classical`, `config`, `dataset`, `epoching`, `evaluate`, `features`, `filters`, `train_classical`

**Module constants:** `CHANNELS = ['Zygomaticus major (R)', 'Risorius (R)', 'Masseter (R)',...`, `FEATURES = ['hudgins', 'hudgins+ar', 'bandpower', 'riemann']`, `NONDETERMINISTIC = {'ensemble'}`

#### `subset(name, words)`

(X, y, session, order, split) for a word subject, restricted to `words`.

#### `train_rows(name, words)`

#### `present_words(name)`

#### `counts_table(name)`

Per-word train/test counts and QC drops. Counts sealed rows, never reads them.

#### `sweep(name, words, perm=200, models=MODELS)`

Blocked-CV feature x model sweep on the TRAIN portion of `words`.

#### `load_window(name, words, window, dc_only=False)`

confound.load_window() for a word subject.

Transcribed from emg_pipeline/confound.py: same windows, same hudgins/LDA,
same seal (dataset.seal_split, then keep the head). Only the session
discovery and the cue times differ -- one word per session, cue times via
build_words_cache.session_markers instead of C.CLASSES + repair().

#### `confound(name, words)`

#### `cross(src, dst, words, recentre=False)`

Train on src's TRAIN portion; evaluate on ALL of dst's trials.

dst contributed nothing to training and nothing was selected on it, so its
sealed rows carry no selection pressure -- this does not spend dst's test
split. recentre standardises each subject's features with that subject's
OWN mean/sd (unsupervised, no labels) before the model, the usual remedy
for per-subject electrode-offset and gain differences.

#### `top2_channels(name, words)`

Per word, the 2 channels that separate it best from the other words.

Cohen's d on log burst RMS, one word vs the rest, TRAIN rows only.

#### `fmt_cm(cm, words)`

#### `main()`

Runs as a script (`__main__` block present).

---

### 30. `scripts/words_report.py`

Render results/WORDS_PILOT.md from results/WORDS_PILOT.json.

    python scripts/words_report.py            # writes the .md and prints it

Separate from words_pilot.py so the report can be re-rendered without re-running
the sweep. Reads only counts and metrics; never touches epochs, sealed or not.

**Imports from the package:** `classical`, `config`

#### `pct(x)`

#### `counts_section(R, name)`

#### `sweep_table(cell_dict, chance, title)`

#### `cm_table(cm, words)`

#### `main()`

Runs as a script (`__main__` block present).

---

### 31. `scripts/words_transfer.py`

Digit-to-word transfer study for the CNN-LSTM -> results/WORDS_TRANSFER.json

Does pretraining the CNN-LSTM on digits help it decode words?

    python scripts/words_transfer.py --seeds 5

Three arms, identical folds, identical seeds, identical augmentation, so the
comparison is paired:

    scratch    Branch randomly initialised, everything trains.
               This is exactly what `train_deep.py` does today.
    finetune   Branch initialised from the digit checkpoint, everything trains.
    frozen     Branch initialised from the digit checkpoint and FROZEN (kept in
               eval() so BatchNorm running stats stay at their digit values and
               Branch dropout is off); only the head trains. Tests whether the
               digit feature extractor by itself carries word information.

The head is reinitialised in every arm: digit class identities carry no meaning
for words, so transferring `head.*` would be transferring noise.

The pretrained weights come from results/cnn_lstm_<subject>.pt, trained on DIGIT
trials only. No word trial took part in producing them, and every word arm runs
through dataset.folds(..., split=) on the TRAIN portion, so the sealed word
split is not involved. `harshith_words` is the matched-subject transfer (the
digit model is Harshith's); `b_words` is transfer across both task and subject.

The training loop below mirrors train_deep.fit() -- same optimiser, schedule,
loss, batch size, patience, and validation rule -- and imports train_deep's
augment() directly so the augmentation is literally the same code. It is
reimplemented here only because fit() always constructs a fresh CNNLSTM and
takes no hook for a pretrained or frozen Branch.

**Imports from the package:** `cnn_lstm`, `config`, `dataset`, `evaluate`, `train_deep`

**Module constants:** `ARMS = ('scratch', 'finetune', 'frozen')`, `PRETRAIN = {'harshith_words': 'cnn_lstm_harshith.pt', 'b_words': 'cn...`

#### `build(arm, n_classes, ckpt, dev)`

A CNNLSTM initialised for `arm`. Head is always fresh.

#### `fit(net, arm, Xtr, ytr, Xva, yva, epochs, seed, dev, bs=32, lr=0.001, patience=20)`

train_deep.fit()'s loop, with the net handed in rather than constructed.

#### `subsample(tr, sess, frac, seed)`

A seeded subset of the training rows, `frac` of each session's rows.

#### `run(name, arms, fracs, seeds, epochs, dev)`

#### `paired(a, b)`

Paired t-test over matched (fold, seed) accuracies.

#### `main()`

Runs as a script (`__main__` block present).

---

### 32. `scripts/words_transfer_report.py`

Render results/WORDS_TRANSFER.md from results/WORDS_TRANSFER.json.

    python scripts/words_transfer_report.py

Read-only: it loads the finished run's JSON and formats it. No training, no
model construction, no cache access.

**Imports from the package:** `config`

**Module constants:** `ARM_DESC = {'scratch': ('random', 'everything', 'what `train_deep.py...`

#### `pct(x, d=1)`

#### `bar(v, lo, hi, width=28)`

A proportional bar for the fraction curve.

#### `main()`

Runs as a script (`__main__` block present).

---

## `tests/`

| file | tests | what it pins |
|---|---|---|
| `tests/__init__.py` | 0 | — |
| `tests/test_cnn_lstm.py` | 10 | Module 11 tests — shapes, size, and fusion readiness. |
| `tests/test_dataset.py` | 5 | Module 7 tests — the sealed split, the two fold generators, Normalizer. |
| `tests/test_features.py` | 5 | Module 8 tests — the batched feature paths against the original loops. |
| `tests/test_filters.py` | 5 | Module 3 tests — emg_filter() measured, not assumed. |
| `tests/test_io.py` | 9 | Module 2 tests — read_brainflow_csv on synthetic BrainFlow-RAW files. |
| `tests/test_marker_repair.py` | 16 | Module 4 tests — marker validation and grid reconstruction. |
| `tests/test_pause_segments.py` | 17 | Pause-aware marker handling: no valid cue lost, no phantom cue invented. |
| `tests/test_qc.py` | 5 | Module 6 — the reason array must explain every trial, kept or dropped. |
| `tests/test_recorder.py` | 29 | Recorder tests — the whole cue loop, with no Cyton anywhere. |

**`test_cnn_lstm.py`:** `test_device`, `test_a_emg_forward_shape`, `test_b_parameter_count`, `test_c_branch_takes_a_future_eeg_input`, `test_d_batch_of_one_in_eval_mode`, `test_every_pool_gives_the_same_output_shape`, `test_pool_default_is_mean_and_costs_nothing`, `test_attn_weights_are_a_softmax_over_time`, `test_last_pool_uses_both_directions_final_states`, `test_unknown_pool_is_rejected`

**`test_dataset.py`:** `test_test_block_is_the_last_fraction_of_every_session`, `test_blocked_folds_never_see_a_test_trial`, `test_session_folds_split_on_disjoint_sessions`, `test_normalizer_keeps_its_fit_statistics`, `test_folds_refuses_sealed_rows_when_given_the_split`

**`test_features.py`:** `test_hudgins_matches_the_loop`, `test_ar_matches_the_loop`, `test_ar_on_float32_input_agrees_to_promotion_noise`, `test_batched_paths_are_fast_enough`, `test_envelope_feature_set`

**`test_filters.py`:** `test_mains_and_harmonic_attenuated`, `test_passband_tone_survives`, `test_drift_attenuated`, `test_output_is_zero_mean`, `test_impulse_response_is_symmetric`

**`test_io.py`:** `test_valid_file_parses`, `test_wrong_column_count_raises`, `test_fragment_raises`, `test_packet_wrap_is_not_a_drop`, `test_skipped_packet_is_a_drop`, `test_leading_zero_rows_are_dropped`, `test_control_codes_are_not_cues`, `test_multi_class_cue_codes_are_all_cues`, `test_digit_era_file_is_unchanged`

**`test_marker_repair.py`:** `test_reconstruction_matches_real_markers`, `test_reconstruction_bias_is_small`, `test_first_marker_phase_within_tolerance`, `test_plain_force_call_also_within_tolerance`, `test_recorded_markers_are_used_unless_forced`, `test_period_fitted_from_markers_matches_blind_estimate`, `test_period_is_not_a_whole_number_of_samples`, `test_period_fit_rejects_irregular_markers`, `test_period_fit_rejects_too_few_markers`, `test_markerless_sessions_reconstruct_confidently`, `test_omar_broken_sessions_are_unreliable`, `test_synthetic_grid_is_recovered`, `test_low_confidence_grid_is_flagged_but_returned`, `test_packet_drops_make_reconstruction_unreliable`, `test_validate_markers_flags_double_press`, `test_grid_markers_does_not_accumulate_rounding_drift`

**`test_pause_segments.py`:** `test_no_control_markers_means_one_segment_spanning_the_file`, `test_pause_splits_into_two_segments_and_validates`, `test_same_session_without_control_markers_is_rejected`, `test_reconstruction_never_crosses_a_pause`, `test_pause_edge_drop_removes_one_cue_each_side`, `test_unmatched_trailing_pause_closes_the_last_segment`, `test_cue_inside_a_pause_gap_is_an_orphan`, `test_imi_threshold_defaults_to_the_flat_digit_rule`, `test_short_cue_period_session_keeps_its_trials`, `test_imi_is_measured_within_segments`, `test_segment_length_is_validated`, `test_a_control_markers_never_become_trials`, `test_b_every_word_session_validates`, `test_b_paused_session_has_a_huge_gap_and_still_validates`, `test_c_no_phantom_cues`, `test_c_harshith_time_gives_75_not_166`, `test_d_drop_report_accounts_for_every_cue`

**`test_qc.py`:** `test_reason_length_dtype_and_vocabulary`, `test_clean_session_is_all_ok`, `test_each_rule_names_itself`, `test_reason_agrees_with_keep_and_counts`, `test_first_rule_in_order_wins_when_a_trial_trips_two`

**`test_recorder.py`:** `test_cue_list_balanced_and_no_three_in_a_row`, `test_intervals_within_period_plus_minus_jitter`, `test_pause_inserts_90_91_and_no_cue_between`, `test_ignore_voids_two_before_and_two_after`, `test_sidecar_round_trips_and_matches_inserted_markers`, `test_sidecar_matches_task12_spec`, `test_cue_on_s_is_a_display_window_inside_config`, `test_cue_shows_word_for_cue_on_s_then_fixation_cross`, `test_paused_state_reports_paused_mode`, `test_cue_font_px_puts_five_chars_in_half_the_width`, `test_contact_gate_logic_matches_flat_and_railed_rule`, `test_gui_keys_are_fifo_and_lowercased`, `test_tkdisplay_offers_the_display_surface_without_opening_a_window`, `test_gate_override_is_logged_into_the_sidecar_notes`, `test_gate_close_aborts_cleanly`, `test_gate_start_is_always_armed_and_flags_override_on_failure`, `test_gate_warning_line_counts_railed_or_flat_channels`, `test_default_port_is_com5_and_port_flag_overrides`, `test_session_dir_has_subject_date_setname_and_is_unique`, `test_session_dir_defaults_to_project_data_dir_without_a_warning`, `test_dialog_state_requires_a_nonempty_subject`, `test_dialog_setname_tracks_the_radio_and_edits`, `test_gui_interview_and_end_screen_exist_without_a_display`, `test_channel_view_hide_show_is_display_only`, `test_hidden_failing_channel_auto_unhides_when_it_blocks_start`, `test_help_overlay_auto_closes_and_never_touches_cue_timing`, `test_every_interview_param_has_a_dialog_counterpart`, `test_dialog_validation_matrix_and_live_rest_range`, `test_dialog_values_flow_into_plan_and_sidecar`

---

## Every config constant

Values as written in `emg_pipeline/config.py`; *read by* lists every other file that references `C.<name>` or `config.<name>`.

| constant | value | read by |
|---|---|---|
| `SR` | `250` | io_brainflow, filters, marker_repair, epoching, qc, features, audit_data, build_interleaved_cache, build_words_cache, interleaved_pilot, plot_dropped, recorder, results_page, test_filters, test_io, test_marker_repair, test_pause_segments, test_qc, test_recorder |
| `N_CH` | `8` | plot_dropped, recorder, results_page, verify_words_cache, words_transfer, test_cnn_lstm, test_features, test_io, test_marker_repair, test_pause_segments, test_qc, test_recorder |
| `EMG_COLS` | `list(range(1, 9))` | io_brainflow, recorder, test_io |
| `PKT_COL` | `0` | io_brainflow, recorder, test_io |
| `TS_COL` | `22` | io_brainflow, recorder, test_io |
| `MARK_COL` | `23` | io_brainflow, recorder, test_io |
| `N_COLS` | `24` | io_brainflow, recorder, test_io |
| `CUE_PERIOD_S` | `5.0015` | marker_repair, audit_data, recorder, test_io, test_marker_repair, test_pause_segments, test_qc, test_recorder |
| `CUE_ON_S` | `2.0` | recorder, test_recorder |
| `BAND` | `(20.0, 110.0)` | filters, results_page |
| `BAND_ORDER` | `4` | filters |
| `NOTCHES` | `(60.0, 120.0)` | filters, results_page, test_filters |
| `NOTCH_Q` | `30.0` | filters |
| `ENV_LP` | `10.0` | filters, features |
| `MAINS_METRIC_HALF_BW` | `0.5` | filters |
| `MARKER_CONF_MIN` | `1.2` | marker_repair, dataset, test_marker_repair |
| `PERIOD_FIT_MIN_MARKERS` | `20` | marker_repair, test_marker_repair |
| `PERIOD_FIT_MAX_RESID_S` | `0.05` | marker_repair |
| `PERIOD_FIT_TOL_FRAC` | `0.01` | marker_repair |
| `EPOCH` | `(0.0, 1.5)` | epoching, features, train_deep, plot_dropped, results_page, words_report |
| `BURST` | `(0.2, 1.2)` | features, confound, interleaved_pilot, results_page, words_pilot |
| `REST` | `(3.0, 4.0)` | confound, interleaved_pilot, results_page, words_pilot |
| `EPOCH_LEN` | `int((EPOCH[1] - EPOCH[0]) * SR)` | results_page, verify_words_cache, test_cnn_lstm, test_features, test_pause_segments, test_qc |
| `BURST_LEN` | `int((BURST[1] - BURST[0]) * SR)` | features |
| `QC_PEAK_MULT` | `5.0` | qc, plot_dropped |
| `QC_FLAT_UV` | `0.5` | qc, plot_dropped, recorder, test_recorder |
| `QC_MIN_IMI_S` | `4.5` | qc, test_pause_segments, test_qc |
| `QC_IMI_PERIOD_FRAC` | `0.9` | marker_repair, qc, build_interleaved_cache, build_words_cache, words_report |
| `QC_IMI_JITTER_S_DEFAULT` | `0.0` | qc |
| `QC_JITTER_PCTL` | `(10.0, 90.0)` | qc |
| `CLASSES` | `['Zero', 'One', 'Two', 'Three', 'Four', 'Five...` | io_brainflow, filters, dataset, train_classical, confound, train_deep, build_cache, build_words_cache, interleaved_pilot, plot_dropped, recorder, words_pilot, words_report, test_cnn_lstm, test_recorder |
| `CLASS_IDX` | `{c: i for i, c in enumerate(CLASSES)}` | dataset, confound, verify_words_cache |
| `WORD_CLASSES` | `['Eat', 'Food', 'Help', 'Left', 'No', 'Pain',...` | train_classical, train_deep, build_interleaved_cache, build_words_cache, interleaved_pilot, results_page, verify_interleaved_cache, words_pilot, words_report, words_transfer |
| `WORD_CLASS_IDX` | `{c: i for i, c in enumerate(WORD_CLASSES)}` | build_interleaved_cache, build_words_cache, interleaved_pilot, verify_interleaved_cache, verify_words_cache, words_pilot |
| `WORD_MIN_CUES` | `10` | build_interleaved_cache, build_words_cache, words_report, test_pause_segments |
| `MARKER_CODES` | `{'CUE_BASE': 1.0, 'PAUSE': 90.0, 'RESUME': 91...` | io_brainflow, build_interleaved_cache, recorder, test_io, test_marker_repair, test_pause_segments |
| `MARKER_CTRL_MIN` | `min((v for k, v in MARKER_CODES.items() if k ...` | io_brainflow, words_report, test_pause_segments |
| `PAUSE_EDGE_DROP` | `1` | marker_repair |
| `MAX_CUE_SKEW` | `2` | build_interleaved_cache, build_words_cache |
| `CUE_PERIOD_RANGE_S` | `(3.0, 8.0)` | marker_repair |
| `CUE_GRID_MAX_JITTER_S` | `0.75` | marker_repair |
| `CUE_SEGMENT_MIN` | `3` | marker_repair |
| `DATA_ROOT` | `Path(os.environ.get('CIPHER_DATA', Path.home(...` | dataset, confound, audit_data, build_interleaved_cache, build_words_cache, hash_manifest, interleaved_pilot, plot_dropped, verify_words_cache, words_pilot, test_marker_repair, test_pause_segments |
| `CACHE_DIR` | `Path(os.environ.get('CIPHER_CACHE', Path(__fi...` | dataset, train_deep, build_interleaved_cache, build_words_cache, plot_dropped, verify_words_cache, test_dataset, test_features |
| `RESULTS_DIR` | `Path(os.environ.get('CIPHER_RESULTS', Path(__...` | filters, train_classical, confound, train_deep, interleaved_pilot, interleaved_report, plot_dropped, results_page, words_pilot, words_report, words_transfer, words_transfer_report |
| `SUBJECTS` | `{'harshith': 'Harshith_Recording', 'omar': 'O...` | dataset, confound, audit_data, build_cache, build_interleaved_cache, build_words_cache, hash_manifest, interleaved_pilot, plot_dropped, verify_words_cache, words_pilot, test_dataset, test_marker_repair, test_pause_segments |
| `WORD_SUBJECTS` | `('harshith_words', 'b_words')` | build_cache, build_words_cache, interleaved_pilot, results_page, verify_words_cache, words_pilot, words_report, words_transfer, test_pause_segments |
| `INTERLEAVED_SUBJECTS` | `('v_words',)` | build_cache, build_interleaved_cache, build_words_cache, verify_interleaved_cache |
| `WORD_LABEL_SUBJECTS` | `WORD_SUBJECTS + INTERLEAVED_SUBJECTS` | train_classical, train_deep, build_cache |
| `WORD_SUBJECT_TITLES` | `{'harshith_words': 'Harshith', 'b_words': 'B'}` | interleaved_report, results_page, words_report, words_transfer_report |
| `TEST_FRAC` | `0.2` | dataset, results_page, verify_interleaved_cache, verify_words_cache, words_report, test_dataset |
| `SEED` | `0` | dataset, classical, evaluate, test_features, test_filters |

Every constant is referenced outside `config.py`.

---

## Every CLI command

Environment: `CIPHER_DATA` (anything that reads recordings), `CIPHER_CACHE`, `CIPHER_RESULTS` (optional overrides). Usage lines are the ones each module's docstring shows; flags are read from its `argparse` calls.

| entry point | usage (from the docstring) | flags |
|---|---|---|
| `python -m emg_pipeline.dataset` | — | — |
| `python -m emg_pipeline.train_classical` | — | `--subject`, `--mode {blocked,session,stratified}`, `--features ...`, `--models ...`, `--perm`, `--final-test`, `--model`, `--feature` |
| `python -m emg_pipeline.confound` | — | `subject`, `--json` |
| `python -m emg_pipeline.cnn_lstm` | — | — |
| `python -m emg_pipeline.train_deep` | `python -m emg_pipeline.train_deep --subject harshith --mode blocked` | `--subject`, `--mode {blocked,session}`, `--seeds`, `--epochs`, `--final-test`, `--no-augment`, `--pool {POOLS}`, `--tag` |
| `python scripts/audit_data.py` | — | `--force`, `--subject {sorted(C.SUBJECTS)}` |
| `python scripts/build_cache.py` | `python scripts/build_cache.py              # every digit subject`<br>`python scripts/build_cache.py harshith     # one of them` | — |
| `python scripts/build_interleaved_cache.py` | `python scripts/build_interleaved_cache.py v_words` | `subjects ...` |
| `python scripts/build_words_cache.py` | `python scripts/build_words_cache.py harshith_words b_words` | `subjects ...` |
| `python scripts/code_reference.py` | `python scripts/code_reference.py            # rewrites docs/CODE_REFERENCE.md` | — |
| `python scripts/hash_manifest.py` | `python scripts/hash_manifest.py            # regenerate the manifest`<br>`python scripts/hash_manifest.py --verify   # check the tree against it` | `--verify`, `--out` |
| `python scripts/interleaved_pilot.py` | `python scripts/interleaved_pilot.py --perm 200` | `--subject`, `--out` |
| `python scripts/interleaved_report.py` | `python scripts/interleaved_report.py      # writes the .md and prints it` | — |
| `python scripts/plot_dropped.py` | — | `subjects ...`, `--outdir` |
| `python scripts/recorder.py` | `python scripts/recorder.py                 # interactive fullscreen GUI session`<br>`python scripts/recorder.py --no-gui        # legacy in-place terminal UI`<br>`python scripts/recorder.py --selftest      # 30 s FakeBoard run, no hardware`<br>`python scripts/recorder.py --selftest --fast   # same on a virtual clock`<br>`python scripts/recorder.py --selftest --gui    # preview the GUI on FakeBoard` | `--selftest`, `--fast`, `--quiet`, `--no-rich`, `--gui`, `--no-gui`, `--subject`, `--classes`, `--reps`, `--period`, `--jitter`, `--cue-on`, `--port`, `--outdir`, `--notes` |
| `python scripts/results_page.py` | `python scripts/results_page.py                      # writes results/RESULTS.html`<br>`python scripts/results_page.py --fragment out.html  # also a head-less copy for hosting` | `--fragment` |
| `python scripts/verify_interleaved_cache.py` | `python scripts/verify_interleaved_cache.py v_words` | — |
| `python scripts/verify_words_cache.py` | `python scripts/verify_words_cache.py` | — |
| `python scripts/words_pilot.py` | `python scripts/words_pilot.py` | `--perm`, `--out` |
| `python scripts/words_report.py` | `python scripts/words_report.py            # writes the .md and prints it` | — |
| `python scripts/words_transfer.py` | `python scripts/words_transfer.py --seeds 5` | `--subjects ...`, `--arms ...`, `--fracs ...`, `--seeds`, `--epochs` |
| `python scripts/words_transfer_report.py` | `python scripts/words_transfer_report.py` | — |

The CLAUDE.md invariant pair:

```
python scripts/build_cache.py harshith                     # -> 994 trials
python -m emg_pipeline.train_classical --subject harshith --features riemann --models lda9+svm
                                                           # -> 74.2 +/- 3 pts
```

