"""Module 4 — recover or validate cue markers.

Two problems in the current data:
  (a) some sessions recorded zero markers (marker key never pressed);
  (b) the hand-made 'edited' grid was placed at sample 150 with no anchoring.

The stimulus cues on a fixed 5.000 s grid, so a session's markers are fully
described by (period, phase). Period comes from the timestamp column; phase
is found by folding the EMG envelope over the period and matching it to a
burst template. Validated on the 6 Harshith sessions with real markers:
error 20-120 ms, bias ~ +40 ms (burst lags cue), which we subtract.
"""
import numpy as np
from . import config as C
from .filters import emg_filter, envelope

TEMPLATE_ON  = int(0.20 * C.SR)   # burst starts ~0.2 s after cue
TEMPLATE_OFF = int(1.20 * C.SR)
BIAS_SAMPLES = int(0.04 * C.SR)   # empirical lag of envelope-phase vs true cue


def estimate_period(rec):
    sr = rec.sr_est if np.isfinite(rec.sr_est) and abs(rec.sr_est - C.SR) < 2 else C.SR
    return C.CUE_PERIOD_S * sr          # samples, float


def estimate_phase(rec, period):
    x = emg_filter(rec.signals)
    env = envelope(x)
    env = env / (np.median(env, axis=1, keepdims=True) + 1e-9)
    env = env.mean(0)
    P = int(round(period))
    fold = np.zeros(P)
    n = len(env) // P
    for k in range(n):
        fold += env[k * P:(k + 1) * P]
    tmpl = np.zeros(P); tmpl[TEMPLATE_ON:TEMPLATE_OFF] = 1.0
    cc = np.array([np.dot(np.roll(fold, -s), tmpl) for s in range(P)])
    phase = int(np.argmax(cc)) - BIAS_SAMPLES
    # confidence: peak-to-mean ratio of the fold correlation
    conf = float(cc.max() / (cc.mean() + 1e-9))
    return phase % P, conf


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


def repair(rec, force=False):
    """Return (markers, info). Uses real markers if they pass validation,
    otherwise reconstructs a grid from the EMG envelope."""
    v = validate_markers(rec)
    period = estimate_period(rec)
    if v.get("ok") and not force:
        return rec.markers, {"source": "recorded", **v}
    if rec.packet_drops > 0 or not np.isfinite(rec.sr_est) or abs(rec.sr_est - C.SR) > 2:
        return np.array([], int), {"source": "unreliable", "reason": "stream gaps; grid reconstruction invalid", "validation": v}
    phase, conf = estimate_phase(rec, period)
    mk = grid_markers(rec.n, period, phase)
    info = {"source": "reconstructed", "period": period, "phase": phase,
            "confidence": conf, "n": len(mk), "validation": v}
    if len(rec.markers) >= 2:          # compare against whatever was there
        off = (mk[0] - rec.markers[0]) % int(round(period))
        off = min(off, int(round(period)) - off)
        info["shift_vs_existing_s"] = off / C.SR
    return mk, info
