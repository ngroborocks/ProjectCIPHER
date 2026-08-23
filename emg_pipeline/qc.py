"""Module 6 — trial rejection. Returns a boolean keep-mask plus reasons.

Amplitude rule is RELATIVE TO OTHER TRIALS in the same session (median of
per-trial peak), not to the session noise floor: a genuine EMG burst is
10-50x the resting noise and must not be rejected.

Nothing is dropped silently: alongside the keep-mask and the per-cause counts,
trial_mask returns a (n,) array of strings naming the cause for EVERY trial
('ok' for the ones that survive). A trial can trip more than one rule; the
reason recorded is the FIRST one in RULE_ORDER that fires, so the strings agree
exactly with the counts dict.
"""
import numpy as np
from . import config as C

# Evaluation order, and therefore reason precedence when a trial trips several.
RULE_ORDER = ("amplitude", "flat", "imi", "packet")
REASON_OK = "ok"


def trial_mask(X, markers, x_filtered=None, packet_drop_idx=None):
    """X: (n, ch, L) epochs.

    Returns (keep, counts, reason):
        keep   (n,) bool    True = trial survives QC
        counts dict         cause -> number of trials that cause removed
        reason (n,) '<U9'   'ok' | 'amplitude' | 'flat' | 'imi' | 'packet'
    """
    n = X.shape[0]
    keep = np.ones(n, bool)
    reason = np.full(n, REASON_OK, dtype="<U9")
    counts = {k: 0 for k in RULE_ORDER}
    peak = np.abs(X).max(axis=2)                                  # (n, ch)
    thr = C.QC_PEAK_MULT * np.median(peak, axis=0, keepdims=True)  # per channel
    tests = {
        "amplitude": (peak > thr).any(axis=1),
        "flat": (X.std(axis=2) < C.QC_FLAT_UV).any(axis=1),
        "imi": np.r_[np.inf, np.diff(markers) / C.SR] < C.QC_MIN_IMI_S,
        "packet": np.zeros(n, bool),
    }
    if packet_drop_idx is not None and len(packet_drop_idx):
        L = X.shape[2]
        tests["packet"] = np.array(
            [np.any((packet_drop_idx >= m) & (packet_drop_idx < m + L)) for m in markers])
    for name in RULE_ORDER:
        fired = tests[name] & keep          # first cause wins
        counts[name] = int(fired.sum())
        reason[fired] = name
        keep &= ~tests[name]
    return keep, counts, reason
