"""Module 3 — continuous-signal filtering.

Chain (always in this order, always on the full recording before epoching):
    DC remove -> notch 60 -> notch 120 -> 20-110 Hz Butterworth (SOS) -> zero-phase
"""
import numpy as np
from scipy import signal
from . import config as C


def remove_dc(x):
    return x - x.mean(axis=-1, keepdims=True)


def notch(x, f0, q=C.NOTCH_Q):
    b, a = signal.iirnotch(f0, q, fs=C.SR)
    # iirnotch is 2nd order -> convert to SOS for consistency / filtfilt
    sos = signal.tf2sos(b, a)
    return signal.sosfiltfilt(sos, x, axis=-1)


def bandpass(x, band=C.BAND, order=C.BAND_ORDER):
    sos = signal.butter(order, band, btype="band", fs=C.SR, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def emg_filter(x):
    """Full chain. x: (channels, samples). Returns filtered copy."""
    x = remove_dc(np.asarray(x, dtype=np.float64))
    for f0 in C.NOTCHES:
        x = notch(x, f0)
    return bandpass(x)


def envelope(x_filtered, lp=C.ENV_LP):
    """Rectified + low-passed activation. For QC / marker repair / plots only."""
    sos = signal.butter(2, lp, fs=C.SR, output="sos")
    return signal.sosfiltfilt(sos, np.abs(x_filtered), axis=-1)


def mains_ratio(x_raw, seconds=60):
    """Diagnostic: 60 Hz power / 20-100 Hz power (raw). >1 means mains dominates."""
    seg = x_raw[:, : int(seconds * C.SR)]
    f, p = signal.welch(seg, fs=C.SR, nperseg=512, axis=-1)
    m60 = (f > 58) & (f < 62); band = (f > 20) & (f < 100)
    return p[:, m60].mean(-1) / p[:, band].mean(-1)
