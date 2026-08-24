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

# ---- labels --------------------------------------------------------------
CLASSES     = ["Zero", "One", "Two", "Three", "Four",
               "Five", "Six", "Seven", "Eight", "Nine"]
CLASS_IDX   = {c: i for i, c in enumerate(CLASSES)}

# ---- recording markers (scripts/recorder.py) -----------------------------
# Codes written to the BrainFlow marker channel by the new cued recorder.
# A cue for class k (0-based, index into the session's own class list) is
# CUE_BASE + k, i.e. 1..n_classes. Everything >= 90 is a CONTROL event and is
# never a cue: the legacy pipeline treats any nonzero marker as a cue, so
# marker_repair/dataset must filter these out (Task 12). The sidecar JSON
# written next to each CSV is the source of truth for labels.
MARKER_CODES = {
    "CUE_BASE": 1.0,     # cue for class k -> CUE_BASE + k
    "PAUSE":   90.0,     # operator paused cueing (stream keeps running)
    "RESUME":  91.0,     # cueing resumed
    "IGNORE":  92.0,     # operator flagged the surrounding cues as bad
}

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
}

# ---- held-out test -------------------------------------------------------
# Last TEST_FRAC of every session (in time) is sealed off and never touched
# by CV, hyper-parameter search, or model selection.
TEST_FRAC   = 0.20
SEED        = 0
