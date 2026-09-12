"""EEG module 3 — continuous-signal filtering.

Chain (always in this order, always on the full recording before epoching,
mirroring emg_pipeline.filters):
    DC remove -> notch 60 -> 1-40 Hz Butterworth (SOS, zero-phase) -> CAR

The common-average reference (CAR) comes last so it re-references already-clean
band-limited channels. It is the EEG-specific step the EMG chain does not have
(spec §4: "Re-reference to common average").
"""
import numpy as np
from scipy import signal
from . import config as C


def remove_dc(x):
    return x - x.mean(axis=-1, keepdims=True)


def notch(x, f0, q=C.NOTCH_Q):
    b, a = signal.iirnotch(f0, q, fs=C.SR)
    sos = signal.tf2sos(b, a)          # 2nd order -> SOS, for filtfilt consistency
    return signal.sosfiltfilt(sos, x, axis=-1)


def bandpass(x, band=C.BAND, order=C.BAND_ORDER):
    sos = signal.butter(order, band, btype="band", fs=C.SR, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def common_average_reference(x):
    """Subtract the mean across channels at each time point. x: (channels, samples)."""
    return x - x.mean(axis=0, keepdims=True)


def eeg_filter(x):
    """Full chain. x: (channels, samples). Returns filtered copy.

    DC remove -> every notch in C.NOTCHES -> band-pass -> CAR (if configured).
    """
    x = remove_dc(np.asarray(x, dtype=np.float64))
    for f0 in C.NOTCHES:
        x = notch(x, f0)
    x = bandpass(x)
    if C.REREFERENCE == "CAR":
        x = common_average_reference(x)
    return x
