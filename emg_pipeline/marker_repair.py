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
    # Fit inside the longest cueing segment. A pause gap is a 20-430 s step in
    # an otherwise straight line, which blows the residual past
    # PERIOD_FIT_MAX_RESID_S and would discard a perfectly measurable period.
    # With no control markers there is one segment spanning the file, so this
    # is a no-op for every digit-era session.
    segs = cue_segments(rec)
    if len(segs) > 1:
        sid = segment_of(mk.astype(int), segs)
        biggest = max(range(len(segs)), key=lambda k: int((sid == k).sum()))
        mk = mk[sid == biggest]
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


def cue_segments(rec):
    """Sample bounds of the stretches where cueing was RUNNING.

    A PAUSE stops cueing and the matching RESUME restarts it, so the gap
    between them holds no stimuli -- only the operator sorting something out.
    Returns [(start, end), ...] half-open in samples, covering the whole file
    when the session recorded no control markers (every digit-era session).

    PAUSE and RESUME are read as an alternating sequence rather than zipped
    pairwise, so an unmatched trailing PAUSE (recording stopped while paused)
    or a RESUME with no PAUSE before it cannot silently swallow a segment.
    """
    events = sorted([(int(i), "pause") for i in rec.pauses] +
                    [(int(i), "resume") for i in rec.resumes])
    segs, start, running = [], 0, True
    for idx, kind in events:
        if kind == "pause" and running:
            segs.append((start, idx)); running = False
        elif kind == "resume" and not running:
            start, running = idx, True
    if running:
        segs.append((start, rec.n))
    return [(a, b) for a, b in segs if b > a]


def segment_of(markers, segments):
    """Index of the segment each marker falls in; -1 if it falls in a pause gap."""
    markers = np.asarray(markers)
    out = np.full(len(markers), -1, int)
    for k, (a, b) in enumerate(segments):
        out[(markers >= a) & (markers < b)] = k
    return out


def _grid_ok(imi):
    """Do these intervals look like one programmed cue grid?

    Judged against the segment's OWN median, not a fixed wall-clock constant:
    the question here is 'is this a regular grid', and a session cued at
    4.008 s is exactly as regular as one cued at 5.008 s. Whether a particular
    interval is a double press is a different question, asked by qc.trial_mask
    against C.QC_IMI_PERIOD_FRAC of that same measured period.
    """
    med = float(np.median(imi))
    lo, hi = C.CUE_PERIOD_RANGE_S
    if not (lo <= med <= hi):
        return False, med, int(len(imi))
    bad = int(np.sum(np.abs(imi - med) > C.CUE_GRID_MAX_JITTER_S))
    return bad == 0, med, bad


def validate_markers(rec):
    """Does this session's cue column look like the stimulus grid?

    Validated WITHIN each cueing segment. A pause opens a gap of 20-430 s
    between two perfectly good cues; judging the session on that gap rejected
    8 of the 20 word sessions and replaced their real markers with a
    reconstructed grid that ran straight through the pause. The gap across a
    pause boundary is not evidence about the grid, so it is never inspected.
    """
    mk = np.asarray(rec.markers)
    if len(mk) < 2:
        return {"ok": False, "reason": f"{len(mk)} markers", "n": len(mk)}
    segs = cue_segments(rec)
    sid = segment_of(mk, segs)
    per_seg, ok, meds, irregular = [], True, [], 0
    for k in range(len(segs)):
        in_seg = mk[sid == k]
        if len(in_seg) < 2:
            per_seg.append({"segment": k, "n": int(len(in_seg)), "skipped": "too few cues"})
            continue
        imi = np.diff(in_seg) / C.SR
        g_ok, med, bad = _grid_ok(imi)
        meds.append(med); irregular += 0 if g_ok else bad
        # A very short run between two pauses is not enough evidence to condemn
        # a session; it is accepted on the strength of the segments around it.
        if len(in_seg) >= C.CUE_SEGMENT_MIN and not g_ok:
            ok = False
        per_seg.append({"segment": k, "n": int(len(in_seg)), "imi_med": med,
                        "imi_min": float(imi.min()), "imi_max": float(imi.max()),
                        "irregular": bad, "ok": bool(g_ok)})
    orphan = int((sid < 0).sum())          # cues inside a pause gap: never legitimate
    if orphan:
        ok = False
    imi_all = np.diff(mk) / C.SR
    return {"ok": bool(ok and len(mk) >= 50), "n": int(len(mk)),
            "n_segments": len(segs), "segments": per_seg,
            "period_s": float(np.median(meds)) if meds else float("nan"),
            "irregular": int(irregular), "orphan_cues": orphan,
            "imi_med": float(np.median(imi_all)),
            "imi_min": float(imi_all.min()), "imi_max": float(imi_all.max()),
            "first": int(mk[0])}


def drop_pause_edges(markers, rec, n_edge=None):
    """Discard the cues that straddle every pause boundary.

    The operator pauses because something went wrong and resumes before the
    subject is settled, so the last cue before a PAUSE and the first cue after
    a RESUME are both suspect. Returns (kept markers, dropped markers).
    """
    n_edge = C.PAUSE_EDGE_DROP if n_edge is None else n_edge
    mk = np.asarray(markers)
    if n_edge <= 0 or not len(mk):
        return mk, np.array([], mk.dtype)
    segs = cue_segments(rec)
    if len(segs) < 2:                      # no pause ever happened
        return mk, np.array([], mk.dtype)
    sid = segment_of(mk, segs)
    drop = np.zeros(len(mk), bool)
    drop[sid < 0] = True                   # anything inside a pause gap
    for k in range(len(segs)):
        idx = np.flatnonzero(sid == k)
        if not idx.size:
            continue
        if k > 0:                          # this segment follows a RESUME
            drop[idx[:n_edge]] = True
        if k < len(segs) - 1:              # this segment ends at a PAUSE
            drop[idx[-n_edge:]] = True
    return mk[~drop], mk[drop]


def repair(rec, force=False, period=None):
    """Return (markers, info). Uses real markers if they pass validation,
    otherwise reconstructs a grid from the EMG envelope.

    `period` overrides the estimate (samples); callers that have measured the
    interval elsewhere — a sibling session of the same subject, or a test
    withholding the session's own markers — pass it here.

    Validation and reconstruction are both segment-aware: a pause never
    invalidates a grid, and a reconstructed grid never crosses one. The
    returned markers are CUES only — read_brainflow_csv keeps control codes
    out of rec.markers — so nothing here can hand back a PAUSE as a trial.
    """
    v = validate_markers(rec)
    if period is None:
        period = estimate_period(rec)
    if v.get("ok") and not force:
        return rec.markers, {"source": "recorded", **v}
    if rec.packet_drops > 0 or not np.isfinite(rec.sr_est) or abs(rec.sr_est - C.SR) > 2:
        return np.array([], int), {"source": "unreliable", "reason": "stream gaps; grid reconstruction invalid", "validation": v}
    phase, conf = estimate_phase(rec, period)
    # Reconstruct SEGMENT BY SEGMENT and keep only the grid points that fall
    # inside a stretch where cueing was actually running. A grid laid across
    # the whole file would march straight through every pause, inventing a cue
    # for every period the operator had stopped -- 166 "cues" for one 75-cue
    # session before this. With no pauses there is one segment spanning the
    # file and this is exactly the old whole-file grid.
    segs = cue_segments(rec)
    full = grid_markers(rec.n, period, phase)
    keep = segment_of(full, segs) >= 0
    mk = full[keep]
    n_phantom = int((~keep).sum())
    source = "reconstructed" if conf >= C.MARKER_CONF_MIN else "low_confidence"
    info = {"source": source, "period": period, "phase": phase,
            "confidence": conf, "n": len(mk), "validation": v,
            "n_segments": len(segs), "grid_points_in_pauses_dropped": n_phantom}
    if len(rec.markers) >= 2:          # compare against whatever was there
        off = (mk[0] - rec.markers[0]) % int(round(period))
        off = min(off, int(round(period)) - off)
        info["shift_vs_existing_s"] = off / C.SR
    return mk, info
