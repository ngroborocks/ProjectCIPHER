"""Module 1 — single source of truth for every constant.

Change a number here and every other module picks it up. Nothing else
in the package hard-codes sample rates, band edges, or class names.
"""
from pathlib import Path
import os

# ---- acquisition (OpenBCI Cyton via BrainFlow) --------------------------
SR          = 250                    # Hz
N_CH        = 8
EMG_COLS    = list(range(1, 9))      # BrainFlow-RAW columns 1..8 = EXG channels (uV)
PKT_COL     = 0                      # packet counter, wraps at 256
TS_COL      = 22                     # unix timestamp
MARK_COL    = 23                     # marker channel, nonzero = cue onset
N_COLS      = 24
CUE_PERIOD_S = 5.0015                # stimulus program cue interval, seconds
# Measured, not assumed. Least-squares fit of marker index -> sample index over
# the 13 sessions (both subjects) that recorded regular markers gives 5.0015 s
# for Harshith (sd 0.00005 s over 6 sessions) and 5.0016-5.0034 s for Omar: the
# stimulus timer runs ~0.03 % slow against the Cyton sample clock. Assuming a
# round 5.000 s costs 0.38 samples per cue, which compounds to 160 ms of grid
# drift by the 100th cue. This is only the fallback prior -- marker_repair
# .period_from_markers() measures the interval per session whenever that
# session recorded usable markers.

CUE_ON_S = 2.0                       # seconds the cue word/digit stays on screen
# scripts/recorder.py shows each cue in huge text for CUE_ON_S, then a fixation
# cross for the remainder of the inter-cue interval (CUE_PERIOD_S +/- jitter, so
# rest is ~2.5-3.5 s). This is a display window only: it does not change when the
# marker fires (still at cue onset) or the interval length. Keep CUE_ON_S below
# the shortest interval (CUE_PERIOD_S - jitter) so the word always clears before
# the next cue.

# ---- filtering -----------------------------------------------------------
BAND        = (20.0, 110.0)          # Hz, EMG band (110 < Nyquist 125)
BAND_ORDER  = 4
NOTCHES     = (60.0, 120.0)          # mains + 1st harmonic (120 < Nyquist)
NOTCH_Q     = 30.0
ENV_LP      = 10.0                   # Hz, envelope low-pass (QC / marker repair only)
# Half-width of the mains_ratio() measurement window around each notch centre.
# Must stay well inside the notch -3 dB bandwidth (60/NOTCH_Q = 2.0 Hz), or the
# metric reports un-notched shoulder bins instead of residual mains.
MAINS_METRIC_HALF_BW = 0.5           # Hz

# ---- marker repair -------------------------------------------------------
# Fold peak/mean below this -> grid is returned but flagged 'low_confidence'.
MARKER_CONF_MIN        = 1.2
PERIOD_FIT_MIN_MARKERS = 20      # fewest markers worth least-squares fitting
PERIOD_FIT_MAX_RESID_S = 0.05    # RMS off the fitted line -> not a program grid
PERIOD_FIT_TOL_FRAC    = 0.01    # fitted period this far from CUE_PERIOD_S -> reject

# ---- epoching ------------------------------------------------------------
EPOCH       = (0.0, 1.5)             # s rel. to marker; deep model sees onset
BURST       = (0.2, 1.2)             # s; classical features + confound control
REST        = (3.0, 4.0)             # s; confound control "should be chance"
EPOCH_LEN   = int((EPOCH[1] - EPOCH[0]) * SR)   # 375
BURST_LEN   = int((BURST[1] - BURST[0]) * SR)   # 250

# ---- QC ------------------------------------------------------------------
QC_PEAK_MULT = 5.0                   # trial peak > k * median trial peak -> artifact
QC_FLAT_UV   = 0.5                   # channel std below this = lost contact
QC_MIN_IMI_S = 4.5                   # marker spacing below this = double press
# A double press is an interval far below the interval the session was actually
# cued at, not below a fixed wall-clock figure. qc.trial_mask() uses
# QC_IMI_PERIOD_FRAC * (that session's measured cue period) when the caller
# supplies the period, and falls back to the flat QC_MIN_IMI_S when it does
# not -- which is what every digit-era caller does, so their behaviour is
# unchanged. The fraction is set so the two agree on the digit grid:
# 0.9 * 5.0015 = 4.501 s, i.e. QC_MIN_IMI_S. Harshith - Eat was cued at
# 4.008 s and lost 74 of 75 trials to the flat threshold; at 0.9 * 4.008 =
# 3.61 s it loses none.
QC_IMI_PERIOD_FRAC = 0.9
# ...and the grid the fraction is taken of is the SHORTEST interval the session
# was actually cued at, which on a jittered grid is period - jitter, not period.
# The cued recorder jitters the inter-cue interval by +/-0.5 s (subject V,
# 2026-08-27: measured IMIs span 4.50-5.51 s). Against 0.9 * median alone, a
# session whose median drifted up to 5.09 s put its threshold at 4.58 s and read
# 5 perfectly ordinary short-jitter intervals as double presses. Callers that
# measure the jitter pass it to qc.trial_mask; the default is 0.0, i.e. a rigid
# grid, so every digit-era and word-pilot caller is byte-identical.
QC_IMI_JITTER_S_DEFAULT = 0.0
# Percentile half-spread used to MEASURE a session's jitter from its own
# intervals (a double press cannot move p10/p90 the way it moves the minimum).
QC_JITTER_PCTL = (10.0, 90.0)

# ---- labels --------------------------------------------------------------
CLASSES     = ["Zero", "One", "Two", "Three", "Four",
               "Five", "Six", "Seven", "Eight", "Nine"]
CLASS_IDX   = {c: i for i, c in enumerate(CLASSES)}

# Word pilot (2026-08-25/26 recordings). A SEPARATE label space from CLASSES:
# the digit caches, their sealed split and the 74.2 % invariant must not move
# because a word was added. Canonical capitalisation lives here; the sidecar
# .cues.json "classes" field is the source of truth for which word a session
# holds, and its casing varies ("eat" vs "Eat"), so it is matched case-folded
# against this list.
WORD_CLASSES = ["Eat", "Food", "Help", "Left", "No",
                "Pain", "Stop", "Time", "Wash", "Yes"]
WORD_CLASS_IDX = {c: i for i, c in enumerate(WORD_CLASSES)}
# Fewest sidecar cues a session must hold to count as a session rather than a
# fragment (aborted takes left 5 short files across the two word subjects).
WORD_MIN_CUES = 10

# ---- recording markers (scripts/recorder.py) -----------------------------
# Codes written to the BrainFlow marker channel by the new cued recorder.
# A cue for class k (0-based, index into the session's own class list) is
# CUE_BASE + k, i.e. 1..n_classes. Everything >= 90 is a CONTROL event and is
# never a cue. io_brainflow.read_brainflow_csv splits the column by code, so
# control events land in Recording.control_idx and never in Recording.markers,
# and marker_repair segments the session at PAUSE/RESUME pairs. The sidecar
# JSON written next to each CSV is the source of truth for labels.
MARKER_CODES = {
    "CUE_BASE": 1.0,     # cue for class k -> CUE_BASE + k
    "PAUSE":   90.0,     # operator paused cueing (stream keeps running)
    "RESUME":  91.0,     # cueing resumed
    "IGNORE":  92.0,     # operator flagged the surrounding cues as bad
}
# Everything at or above this is a CONTROL event and is never epoched.
# Derived, not typed twice: it is the lowest non-cue code above.
MARKER_CTRL_MIN = min(v for k, v in MARKER_CODES.items() if k != "CUE_BASE")
# Cues adjacent to a pause boundary are discarded: the operator pauses because
# something went wrong, and resumes before the subject is ready again. One cue
# on each side of every PAUSE/RESUME pair.
PAUSE_EDGE_DROP = 1
# A sidecar cue and its CSV marker row are the same event logged twice; the
# two sample indices may differ by the one sample it takes to write the row.
# Both word-cache builders match a cue to a marker within this distance.
MAX_CUE_SKEW = 2                     # samples (8 ms)

# ---- cue-grid validation (marker_repair) ---------------------------------
# A programmed cue grid must sit inside this interval range. This is the guard
# on "is this a stimulus grid at all", a SEPARATE question from "is this pair
# of markers a double press" (QC_MIN_IMI_S / QC_IMI_PERIOD_FRAC above). Keeping
# them separate is what lets a 4.008 s session validate as a real grid instead
# of being read as 74 double presses.
CUE_PERIOD_RANGE_S   = (3.0, 8.0)
# How far one interval may sit from its segment's median before the grid counts
# as irregular. Wide enough for the recorder's intended +/-0.5 s jitter.
CUE_GRID_MAX_JITTER_S = 0.75
# Fewest cues in a segment worth validating as a grid; shorter runs between two
# pauses are accepted on the strength of the segments around them.
CUE_SEGMENT_MIN       = 3

# ---- data layout ---------------------------------------------------------
# Root containing <Subject>_Recording*/ trees of BrainFlow CSVs.
DATA_ROOT   = Path(os.environ.get("CIPHER_DATA", Path.home() / "Desktop" / "Recordingsall"))
CACHE_DIR   = Path(os.environ.get("CIPHER_CACHE", Path(__file__).resolve().parent.parent / "cache"))
RESULTS_DIR = Path(os.environ.get("CIPHER_RESULTS", Path(__file__).resolve().parent.parent / "results"))
SUBJECTS    = {
    # ORIGINAL trees: the pipeline validates/repairs markers itself.
    # (Harshith_Recording_edited has hand-placed grids for 2/3/4/5; Four is +0.5 s off.)
    "harshith": "Harshith_Recording",
    "omar":     "Omar_recoding_edited",
    # WORD trees: one word per session, labels from each session's sidecar
    # .cues.json. dataset.build_subject() cannot read these -- it enumerates
    # CLASSES and labels files by folder name -- so they are built by
    # scripts/build_words_cache.py into the same .npz schema. Listed here so
    # DATA_ROOT resolution, dataset.load_subject/train_test/folds/stats and
    # scripts/audit_data.py all address them by name like any other subject.
    "harshith_words": "Harshith_Words",
    "b_words":        "B_Words",
    # INTERLEAVED word tree: subject V, 2026-08-27, ten sessions, all ten words
    # shuffled inside every session. Same label space as the word pilot, but a
    # session is no longer a word, so `session` in the .npz is the recording and
    # --mode session (GroupKFold on it) is finally a meaningful protocol.
    "v_words":        "V_Words",
}
# The subset of SUBJECTS that scripts/build_words_cache.py owns. Anything here
# is NOT buildable by dataset.build_subject(); scripts/build_cache.py skips it.
WORD_SUBJECTS = ("harshith_words", "b_words")
# The subset that scripts/build_interleaved_cache.py owns: many words per
# session, so build_words_cache.py cannot read them either (it keys sessions by
# word and requires exactly one class in the sidecar). Kept OUT of
# WORD_SUBJECTS on purpose -- scripts/words_pilot.py iterates that tuple and its
# one-word-per-session confound would be nonsense here.
INTERLEAVED_SUBJECTS = ("v_words",)
# Everything with word labels rather than digit labels, for callers that only
# need to know which name list to print.
WORD_LABEL_SUBJECTS = WORD_SUBJECTS + INTERLEAVED_SUBJECTS
# Display titles for the one-word-per-session pilot subjects, shared by the
# three report renderers under scripts/ so they cannot disagree.
WORD_SUBJECT_TITLES = {"harshith_words": "Harshith", "b_words": "B"}

# ---- held-out test -------------------------------------------------------
# Last TEST_FRAC of every session (in time) is sealed off and never touched
# by CV, hyper-parameter search, or model selection.
TEST_FRAC   = 0.20
SEED        = 0
