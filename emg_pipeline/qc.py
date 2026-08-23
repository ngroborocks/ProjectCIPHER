"""Module 6 — trial rejection. Returns a boolean keep-mask plus reasons.

Amplitude rule is RELATIVE TO OTHER TRIALS in the same session (median of
per-trial peak), not to the session noise floor: a genuine EMG burst is
10-50x the resting noise and must not be rejected.
"""
import numpy as np
from . import config as C


def trial_mask(X, markers, x_filtered=None, packet_drop_idx=None):
    """X: (n, ch, L) epochs."""
    n = X.shape[0]
    keep = np.ones(n, bool)
    reasons = {"amplitude": 0, "flat": 0, "imi": 0, "packet": 0}
    peak = np.abs(X).max(axis=2)                                  # (n, ch)
    thr = C.QC_PEAK_MULT * np.median(peak, axis=0, keepdims=True)  # per channel
    amp = (peak > thr).any(axis=1)
    flat = (X.std(axis=2) < C.QC_FLAT_UV).any(axis=1)
    imi = np.r_[np.inf, np.diff(markers) / C.SR] < C.QC_MIN_IMI_S
    for name, m in (("amplitude", amp), ("flat", flat), ("imi", imi)):
        reasons[name] = int((m & keep).sum()); keep &= ~m
    if packet_drop_idx is not None and len(packet_drop_idx):
        L = X.shape[2]
        pk = np.array([np.any((packet_drop_idx >= m) & (packet_drop_idx < m + L)) for m in markers])
        reasons["packet"] = int((pk & keep).sum()); keep &= ~pk
    return keep, reasons
