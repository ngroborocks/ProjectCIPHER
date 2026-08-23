"""Module 4 — recover or validate cue markers.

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
"""
import numpy as np
from . import config as C
from .filters import emg_filter, envelope

TEMPLATE_ON  = int(0.20 * C.SR)   # burst starts ~0.2 s after cue
TEMPLATE_OFF = int(1.20 * C.SR)
BIAS_SAMPLES = int(0.00 * C.SR)   # residual lag of envelope-phase vs true cue


def _sample_rate(rec):
    """Timestamp-derived rate when it is credible, else the nominal rate."""
    if np.isfinite(rec.sr_est) and abs(rec.sr_est - C.SR) < 2:
        return rec.sr_est
    return C.SR


def period_from_markers(rec):
    """Least-squares cue period in samples from a session's own markers, or None.

    Marker k of a program-driven grid sits at phase + k * period, so the slope
    of that line is the interval — no constant assumed. Returns None when the
    session has too few markers, when they do not lie on a line (dropped cues
    or double presses), or when the fit lands implausibly far from the prior.
    """
    mk = np.asarray(rec.markers, dtype=float)
    if len(mk) < C.PERIOD_FIT_MIN_MARKERS:
        return None
    k = np.arange(len(mk))
    slope, intercept = np.polyfit(k, mk, 1)
    resid = mk - (slope * k + intercept)
    if resid.std() > C.PERIOD_FIT_MAX_RESID_S * C.SR:
        return None
    prior = C.CUE_PERIOD_S * _sample_rate(rec)
    if abs(slope - prior) > C.PERIOD_FIT_TOL_FRAC * prior:
        return None
    return float(slope)


def estimate_period(rec, use_markers=True):
    """Cue period in samples (float; the grid is not sample-aligned).

    use_markers=False forces the prior — the path a marker-less session takes.
    Tests use it to validate reconstruction against sessions whose markers are
    known, without letting the estimate see the answer.
    """
    if use_markers:
        fitted = period_from_markers(rec)
        if fitted is not None:
            return fitted
    return C.CUE_PERIOD_S * _sample_rate(rec)


def fold_envelope(rec, period):
    """Average the median-normalised EMG envelope over one cue period.

    Cycle starts are rounded from a float multiple of the period, so a
    non-integer interval does not accumulate drift across the record.
    """
    x = emg_filter(rec.signals)
    env = envelope(x)
    env = env / (np.median(env, axis=1, keepdims=True) + 1e-9)
    env = env.mean(0)
    P = int(round(period))
    fold = np.zeros(P)
    n = 0
    for k in range(int(len(env) // period)):
        s = int(round(k * period))
        if s + P <= len(env):
            fold += env[s:s + P]
            n += 1
    return fold / max(n, 1), P


def estimate_phase(rec, period):
    """Return (phase, confidence) for the cue grid of `rec`."""
    fold, P = fold_envelope(rec, period)
    tmpl = np.zeros(P); tmpl[TEMPLATE_ON:TEMPLATE_OFF] = 1.0
    tmpl -= tmpl.mean()                 # matched filter: match shape, not level
    cc = np.fft.irfft(np.fft.rfft(fold) * np.conj(np.fft.rfft(tmpl)), P)
    phase = (int(np.argmax(cc)) - BIAS_SAMPLES) % P
    # confidence: mean envelope inside the located burst window over the mean
    # across the whole period (the peak-to-mean ratio the old boxcar reported,
    # on the same scale, but read at the phase we actually return)
    burst = np.roll(fold, -phase)[TEMPLATE_ON:TEMPLATE_OFF]
    conf = float(burst.mean() / (fold.mean() + 1e-9))
    return phase, conf


def grid_markers(n_samples, period, phase):
    return np.arange(phase, n_samples - int(period), period).round().astype(int)


def validate_markers(rec):
    """Return dict describing whether existing markers look like the stimulus grid."""
    mk = rec.markers
    if len(mk) < 2:
        return {"ok": False, "reason": f"{len(mk)} markers"}
    imi = np.diff(mk) / C.SR
    bad = np.sum((imi < C.QC_MIN_IMI_S) | (imi > C.CUE_PERIOD_S * 1.1))
    return {"ok": bad == 0 and len(mk) >= 50,
            "n": len(mk), "imi_med": float(np.median(imi)),
            "imi_min": float(imi.min()), "imi_max": float(imi.max()),
            "irregular": int(bad), "first": int(mk[0])}


def repair(rec, force=False, period=None):
    """Return (markers, info). Uses real markers if they pass validation,
    otherwise reconstructs a grid from the EMG envelope.

    `period` overrides the estimate (samples); callers that have measured the
    interval elsewhere — a sibling session of the same subject, or a test
    withholding the session's own markers — pass it here.
    """
    v = validate_markers(rec)
    if period is None:
        period = estimate_period(rec)
    if v.get("ok") and not force:
        return rec.markers, {"source": "recorded", **v}
    if rec.packet_drops > 0 or not np.isfinite(rec.sr_est) or abs(rec.sr_est - C.SR) > 2:
        return np.array([], int), {"source": "unreliable", "reason": "stream gaps; grid reconstruction invalid", "validation": v}
    phase, conf = estimate_phase(rec, period)
    mk = grid_markers(rec.n, period, phase)
    # A weak fold means the envelope never showed a clear cue-locked burst. The
    # grid is still the best estimate available, so hand it back — flagged, so
    # dataset.py can warn rather than silently trusting it.
    source = "reconstructed" if conf >= C.MARKER_CONF_MIN else "low_confidence"
    info = {"source": source, "period": period, "phase": phase,
            "confidence": conf, "n": len(mk), "validation": v}
    if len(rec.markers) >= 2:          # compare against whatever was there
        off = (mk[0] - rec.markers[0]) % int(round(period))
        off = min(off, int(round(period)) - off)
        info["shift_vs_existing_s"] = off / C.SR
    return mk, info
