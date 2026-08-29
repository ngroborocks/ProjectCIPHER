"""Module 6 — trial rejection. Returns a boolean keep-mask plus reasons.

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
"""
import numpy as np
from . import config as C

# Evaluation order, and therefore reason precedence when a trial trips several.
RULE_ORDER = ("amplitude", "flat", "imi", "packet")
REASON_OK = "ok"


def measure_jitter_s(markers):
    """A session's own cue jitter, in seconds, from its inter-marker intervals.

    Half the C.QC_JITTER_PCTL spread of the intervals. Percentiles, not the
    min/max, because a genuine double press sits below every real interval and
    would inflate a range-based estimate into excusing itself. On a rigid grid
    this is ~0 and imi_threshold_s() collapses to the old behaviour.
    """
    mk = np.asarray(markers)
    if len(mk) < 3:
        return C.QC_IMI_JITTER_S_DEFAULT
    imi = np.diff(mk) / C.SR
    lo, hi = np.percentile(imi, C.QC_JITTER_PCTL)
    return float(max(hi - lo, 0.0) / 2.0)


def imi_threshold_s(cue_period_s=None, cue_jitter_s=None):
    """Seconds below which two cues are a double press, not two trials.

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
    """
    if cue_period_s is None or not np.isfinite(cue_period_s):
        return C.QC_MIN_IMI_S
    if cue_jitter_s is None or not np.isfinite(cue_jitter_s):
        cue_jitter_s = C.QC_IMI_JITTER_S_DEFAULT
    return C.QC_IMI_PERIOD_FRAC * (float(cue_period_s) - float(cue_jitter_s))


def trial_mask(X, markers, x_filtered=None, packet_drop_idx=None,
               segment=None, cue_period_s=None, cue_jitter_s=None):
    """X: (n, ch, L) epochs.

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
    """
    n = X.shape[0]
    keep = np.ones(n, bool)
    reason = np.full(n, REASON_OK, dtype="<U9")
    counts = {k: 0 for k in RULE_ORDER}
    peak = np.abs(X).max(axis=2)                                  # (n, ch)
    thr = C.QC_PEAK_MULT * np.median(peak, axis=0, keepdims=True)  # per channel
    imi = np.r_[np.inf, np.diff(markers) / C.SR]
    if segment is not None:
        seg = np.asarray(segment)
        if len(seg) != n:
            raise ValueError(f"segment has {len(seg)} rows but X has {n} trials")
        imi[np.r_[True, seg[1:] != seg[:-1]]] = np.inf   # no predecessor in-segment
    tests = {
        "amplitude": (peak > thr).any(axis=1),
        "flat": (X.std(axis=2) < C.QC_FLAT_UV).any(axis=1),
        "imi": imi < imi_threshold_s(cue_period_s, cue_jitter_s),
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
