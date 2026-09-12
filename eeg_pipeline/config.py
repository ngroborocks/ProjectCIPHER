"""EEG module 1 — single source of truth for every EEG constant.

Mirrors ``emg_pipeline/config.py``: change a number here and every other EEG
module picks it up. Nothing else in ``eeg_pipeline/`` hard-codes a sample rate,
band edge, window, montage, or class name.

The numbers below come from the EEG section of
``docs/EMG_EEG_review_and_CNN_LSTM_spec.md`` (§3.2 item 8, §4 "EEG branch",
§5.2 inputs). They describe an **Emotiv EPOC** 14-channel saline headset, the
only EEG device the spec names. They are deliberate placeholders until the real
capture details arrive — see ``eeg_pipeline/README.md``:
  * EPOC / EPOC+  sample at 128 Hz  -> SR = 128, EPOCH_LEN = 192
  * EPOC X        samples at 256 Hz -> set SR = 256 and nothing else changes
Confirm the device, then this one line is the only edit.
"""
from pathlib import Path
import os

# ---- acquisition (Emotiv EPOC, 14-channel saline) -----------------------
SR          = 128                    # Hz (EPOC / EPOC+; EPOC X = 256 — see module docstring)
N_CH        = 14
# Standard Emotiv EPOC 10-20 montage, in the device's channel order. Used only
# for labelling/plots and the common-average reference; the I/O column map that
# ties these to a recording file is PENDING the device details (README).
CH_NAMES    = ["AF3", "F7", "F3", "FC5", "T7", "P7", "O1",
               "O2", "P8", "T8", "FC6", "F4", "F8", "AF4"]

# ---- filtering -----------------------------------------------------------
# EEG band, not EMG: slow cortical rhythms, delta..low-gamma. (spec §4)
BAND        = (1.0, 40.0)            # Hz
BAND_ORDER  = 4
# Only the 60 Hz mains line. At SR = 128 the Nyquist is 64 Hz, so the 120 Hz
# harmonic the EMG chain notches is above Nyquist and cannot be present here.
# (At SR = 256, add 120.0 back in.)
NOTCHES     = (60.0,)
NOTCH_Q     = 30.0
# Common-average reference: subtract the across-channel mean at each sample.
# The spec's EEG branch re-references to CAR before epoching.
REREFERENCE = "CAR"

# ---- epoching ------------------------------------------------------------
# [0, 1.5 s] = 192 samples, the window the CNN-LSTM spec (§5.2) uses for EEG so
# the EEG and EMG branches see the same 1.5 s span and could later be fused.
EPOCH       = (0.0, 1.5)             # s rel. to marker
# Pre-cue window used for baseline correction (spec §4: "baseline-correct with
# the pre-cue 200 ms"). Applied by epoching.cut(..., baseline=C.BASELINE).
BASELINE    = (-0.2, 0.0)            # s rel. to marker
EPOCH_LEN   = int((EPOCH[1] - EPOCH[0]) * SR)   # 192 at 128 Hz

# ---- QC ------------------------------------------------------------------
QC_PEAK_MULT = 5.0                   # trial peak > k * median trial peak -> artifact
QC_FLAT_UV   = 0.5                   # channel std below this = lost contact
QC_MIN_IMI_S = 4.5                   # marker spacing below this = double press

# ---- labels --------------------------------------------------------------
# Same 10-digit cue set as the EMG task, since the plan is for EEG to be
# recorded against the SAME interleaved cue program (spec §5.2: "both marked by
# the same stimulus program"). Swap this list if the EEG protocol uses the
# word vocabulary instead.
CLASSES     = ["Zero", "One", "Two", "Three", "Four",
               "Five", "Six", "Seven", "Eight", "Nine"]
CLASS_IDX   = {c: i for i, c in enumerate(CLASSES)}

# ---- recording markers ---------------------------------------------------
# Identical to the EMG recorder's scheme (emg_pipeline.config.MARKER_CODES):
# a cue for class k is CUE_BASE + k; everything >= 90 is a control event and is
# never a cue. The same scripts/recorder.py that marks EMG is expected to mark
# the EEG stream, so the codes must match.
MARKER_CODES = {
    "CUE_BASE": 1.0,     # cue for class k -> CUE_BASE + k
    "PAUSE":   90.0,
    "RESUME":  91.0,
    "IGNORE":  92.0,
}

# ---- data layout ---------------------------------------------------------
# Kept separate from the EMG tree so the two modalities never collide.
DATA_ROOT   = Path(os.environ.get("CIPHER_EEG_DATA",
                                  Path.home() / "Desktop" / "EEG_Recordings"))
CACHE_DIR   = Path(os.environ.get("CIPHER_EEG_CACHE",
                                  Path(__file__).resolve().parent.parent / "cache"))
RESULTS_DIR = Path(os.environ.get("CIPHER_EEG_RESULTS",
                                  Path(__file__).resolve().parent.parent / "results"))
# Cache/result filenames are prefixed "eeg_" (see dataset.py / train_deep.py) so
# they share these dirs with the EMG artifacts without overwriting them.
SUBJECTS    = {
    # subject -> folder under DATA_ROOT. PENDING real recordings.
    # "harshith": "Harshith_EEG",
}

# ---- held-out test -------------------------------------------------------
TEST_FRAC   = 0.20
SEED        = 0
