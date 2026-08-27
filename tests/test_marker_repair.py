"""Module 4 tests — marker validation and grid reconstruction.

Most of these run against $CIPHER_DATA: the point of the module is to recover
timing from real EMG, and a synthetic envelope would only test the arithmetic.
They skip when the data is not present. The synthetic tests at the bottom cover
the branches real data cannot reach.

The reconstruction is graded on the *honest* path — the period comes from the
C.CUE_PERIOD_S prior, never fitted to the session's own markers — because that
is what a session with no markers gets. Grading it on a period fitted to the
markers it is being compared against would be circular.
"""
import numpy as np
import pytest

from emg_pipeline import config as C
from emg_pipeline.io_brainflow import read_brainflow_csv, label_from_path
from emg_pipeline.marker_repair import (
    estimate_period, grid_markers, period_from_markers, repair, validate_markers,
)

# Harshith sessions that recorded real markers; Two/Three/Four/Five recorded none.
REAL_MARKER_CLASSES = ["Zero", "One", "Six", "Seven", "Eight", "Nine"]
RECONSTRUCTED_CLASSES = ["Two", "Three", "Four", "Five"]
TOL_MS = 150.0          # task requirement
MIN_CONF = 1.4          # task requirement for the four marker-less sessions


def _subject_recordings(subject):
    root = C.DATA_ROOT / C.SUBJECTS[subject]
    if not root.is_dir():
        pytest.skip(f"{root} not present; set CIPHER_DATA")
    out = {}
    for p in sorted(root.rglob("*.csv")):
        lab = label_from_path(p)
        if lab is None:
            continue
        try:
            rec = read_brainflow_csv(p)
        except ValueError:
            continue
        if lab not in out or rec.n > out[lab].n:
            out[lab] = rec
    if not out:
        pytest.skip(f"no readable CSVs under {root}")
    return out


@pytest.fixture(scope="module")
def harshith():
    return _subject_recordings("harshith")


@pytest.fixture(scope="module")
def omar():
    return _subject_recordings("omar")


def _grid_errors_ms(rec, mk):
    """Signed error of the nearest reconstructed marker to each real one, ms.

    Scored at *every* marker, not just the first: a period that is slightly
    wrong still lands the first cue correctly and then walks off across the
    record, which is exactly the failure this module has to rule out.
    """
    return np.array([(mk[np.argmin(np.abs(mk - m))] - m) / C.SR * 1000.0
                     for m in rec.markers])


def _reconstruct_blind(rec):
    """repair(force=True) with the period the module would use if this session
    had recorded no markers at all."""
    return repair(rec, force=True, period=estimate_period(rec, use_markers=False))


# --------------------------------------------------------------------------
# the six sessions with real markers
# --------------------------------------------------------------------------

def test_reconstruction_matches_real_markers(harshith, capsys):
    """Every real marker in every scored session is within TOL_MS of the grid."""
    rows, worst = [], {}
    for lab in REAL_MARKER_CLASSES:
        rec = harshith[lab]
        assert len(rec.markers) >= 50, f"{lab}: expected real markers, got {len(rec.markers)}"
        mk, info = _reconstruct_blind(rec)
        e = _grid_errors_ms(rec, mk)
        rows.append((lab, len(rec.markers), info["period"], info["confidence"], e))
        worst[lab] = np.abs(e).max()

    allerr = np.concatenate([e for *_, e in rows])
    with capsys.disabled():
        print(f"\n  reconstruction vs real markers (blind period = "
              f"C.CUE_PERIOD_S {C.CUE_PERIOD_S} s)")
        print(f"  {'session':8} {'nmk':>4} {'period':>9} {'conf':>5} "
              f"{'first':>8} {'last':>8} {'mean|e|':>8} {'max|e|':>7}")
        for lab, n, period, conf, e in rows:
            print(f"  {lab:8} {n:4d} {period:9.3f} {conf:5.2f} "
                  f"{e[0]:+8.1f} {e[-1]:+8.1f} {np.abs(e).mean():8.1f} {np.abs(e).max():7.1f}")
        print(f"  {'ALL':8} {len(allerr):4d} {'':9} {'':5} {'':8} {'':8} "
              f"{np.abs(allerr).mean():8.1f} {np.abs(allerr).max():7.1f}   "
              f"signed mean {allerr.mean():+.1f} ms")

    bad = {k: v for k, v in worst.items() if v > TOL_MS}
    assert not bad, f"sessions off by more than {TOL_MS} ms: {bad}"


def test_reconstruction_bias_is_small(harshith):
    """A consistent signed offset would mean BIAS_SAMPLES needs re-deriving.

    The threshold is the one the task sets for touching that constant.
    """
    e = np.concatenate([_grid_errors_ms(harshith[lab], _reconstruct_blind(harshith[lab])[0])
                        for lab in REAL_MARKER_CLASSES])
    assert abs(e.mean()) <= 50.0, (
        f"signed bias {e.mean():+.1f} ms exceeds 50 ms; re-derive BIAS_SAMPLES")


def test_first_marker_phase_within_tolerance(harshith):
    """The task's literal check: phase vs the first real marker, modulo period.

    Kept as its own case because it is the acceptance wording, but it is the
    weaker of the two -- test_reconstruction_matches_real_markers covers drift.
    """
    for lab in REAL_MARKER_CLASSES:
        rec = harshith[lab]
        mk, info = _reconstruct_blind(rec)
        P = int(round(info["period"]))
        off = (info["phase"] - rec.markers[0]) % P
        off = min(off, P - off)
        assert off / C.SR * 1000 <= TOL_MS, f"{lab}: phase off by {off / C.SR * 1000:.0f} ms"


def test_plain_force_call_also_within_tolerance(harshith):
    """repair(rec, force=True) with no period override stays within tolerance.

    Here the period IS fitted to the session's own markers, so this is the
    optimistic path; it must not be worse than the blind one.
    """
    for lab in REAL_MARKER_CLASSES:
        rec = harshith[lab]
        mk, _ = repair(rec, force=True)
        assert np.abs(_grid_errors_ms(rec, mk)).max() <= TOL_MS, lab


def test_recorded_markers_are_used_unless_forced(harshith):
    for lab in REAL_MARKER_CLASSES:
        rec = harshith[lab]
        mk, info = repair(rec)
        assert info["source"] == "recorded", f"{lab}: {info['source']}"
        assert np.array_equal(mk, rec.markers)


# --------------------------------------------------------------------------
# period is measured, not assumed
# --------------------------------------------------------------------------

def test_period_fitted_from_markers_matches_blind_estimate(harshith):
    """The least-squares fit and the prior agree to well under a sample.

    They are independent measurements of the same interval -- the fit reads it
    off the markers, the prior off C.CUE_PERIOD_S and the timestamp-derived
    sample rate -- so agreement is what says the prior is still calibrated.
    """
    for lab in REAL_MARKER_CLASSES:
        rec = harshith[lab]
        fitted = period_from_markers(rec)
        assert fitted is not None, f"{lab}: regular markers should fit"
        blind = estimate_period(rec, use_markers=False)
        assert abs(fitted - blind) < 0.25, (
            f"{lab}: fitted {fitted:.3f} vs prior {blind:.3f} samples; "
            f"C.CUE_PERIOD_S may need re-measuring")


def test_period_is_not_a_whole_number_of_samples(harshith):
    """Guards the bug this module had: assuming a round 5.000 s cue interval
    puts the grid 0.38 samples/cue short, which is ~160 ms of drift by cue 100."""
    for lab in REAL_MARKER_CLASSES:
        naive = 5.0 * C.SR
        fitted = period_from_markers(harshith[lab])
        drift_ms = abs(fitted - naive) * len(harshith[lab].markers) / C.SR * 1000
        assert drift_ms > TOL_MS, (
            f"{lab}: a round-5 s grid would only drift {drift_ms:.0f} ms; "
            f"if this stops holding the correction is no longer needed")


def test_period_fit_rejects_irregular_markers(harshith):
    rec = harshith["Zero"]
    jittered = type(rec)(**{**rec.__dict__,
                            "markers": rec.markers + np.arange(len(rec.markers)) % 7 * 40})
    assert period_from_markers(jittered) is None


def test_period_fit_rejects_too_few_markers(harshith):
    rec = harshith["Zero"]
    few = type(rec)(**{**rec.__dict__,
                       "markers": rec.markers[:C.PERIOD_FIT_MIN_MARKERS - 1]})
    assert period_from_markers(few) is None
    assert estimate_period(few) == pytest.approx(C.CUE_PERIOD_S * few.sr_est)


# --------------------------------------------------------------------------
# the four sessions with no markers at all
# --------------------------------------------------------------------------

def test_markerless_sessions_reconstruct_confidently(harshith, capsys):
    rows = []
    for lab in RECONSTRUCTED_CLASSES:
        rec = harshith[lab]
        assert len(rec.markers) == 0, f"{lab}: expected no markers"
        mk, info = repair(rec)
        rows.append((lab, info))
        assert info["source"] == "reconstructed", f"{lab}: {info['source']}"
        assert info["confidence"] >= MIN_CONF, (
            f"{lab}: confidence {info['confidence']:.2f} < {MIN_CONF}")
        assert len(mk) >= 50
    with capsys.disabled():
        print("\n  marker-less sessions")
        for lab, info in rows:
            print(f"  {lab:8} conf {info['confidence']:.2f}  period {info['period']:9.3f}  "
                  f"phase {info['phase']:5d}  n {info['n']:3d}")


# --------------------------------------------------------------------------
# sessions the module must refuse
# --------------------------------------------------------------------------

def test_omar_broken_sessions_are_unreliable(omar):
    """Zero and Four have stream gaps / packet drops; a grid over them is
    meaningless because sample index no longer tracks wall-clock time."""
    for lab in ("Zero", "Four"):
        if lab not in omar:
            pytest.skip(f"Omar {lab} not readable at all (fragment)")
        mk, info = repair(omar[lab])
        assert info["source"] == "unreliable", f"Omar {lab}: {info['source']}"
        assert len(mk) == 0


# --------------------------------------------------------------------------
# synthetic: branches the real data does not reach
# --------------------------------------------------------------------------

class _FakeRec:
    """Stub with the fields marker_repair reads.

    `control` is [(sample, code), ...]; the default empty list is the digit-era
    shape -- no PAUSE/RESUME, so cue_segments() returns one segment spanning the
    file and every path below behaves as it did before segmentation existed.
    """

    def __init__(self, signals, markers, sr_est=C.SR, packet_drops=0, control=()):
        self.signals = signals
        self.markers = np.asarray(markers, int)
        self.sr_est = sr_est
        self.packet_drops = packet_drops
        self.control_idx = np.array([i for i, _ in control], int)
        self.control_code = np.array([c for _, c in control], float)

    @property
    def n(self):
        return self.signals.shape[1]

    def _ctrl(self, name):
        return self.control_idx[self.control_code == C.MARKER_CODES[name]]

    @property
    def pauses(self):
        return self._ctrl("PAUSE")

    @property
    def resumes(self):
        return self._ctrl("RESUME")

    @property
    def ignores(self):
        return self._ctrl("IGNORE")


def _burst_recording(period, phase, n_cues=60, amp=40.0, seed=0):
    """White noise with a louder 0.2-1.2 s burst after each cue."""
    rng = np.random.default_rng(seed)
    n = int(phase + n_cues * period)
    x = rng.normal(0.0, 5.0, (C.N_CH, n))
    for k in range(n_cues):
        s = int(round(phase + k * period))
        a, b = s + int(0.2 * C.SR), s + int(1.2 * C.SR)
        if b <= n:
            x[:, a:b] += rng.normal(0.0, amp, (C.N_CH, b - a))
    return x


def test_synthetic_grid_is_recovered():
    period, phase = C.CUE_PERIOD_S * C.SR, 613
    rec = _FakeRec(_burst_recording(period, phase), markers=[])
    mk, info = repair(rec)
    assert info["source"] == "reconstructed"
    P = int(round(period))
    off = (info["phase"] - phase) % P
    assert min(off, P - off) / C.SR * 1000 <= TOL_MS


def test_low_confidence_grid_is_flagged_but_returned():
    """No burst at all: the fold is flat, so confidence collapses. The grid is
    still handed back -- dataset.py warns rather than dropping the session."""
    rng = np.random.default_rng(1)
    rec = _FakeRec(rng.normal(0.0, 5.0, (C.N_CH, int(60 * C.CUE_PERIOD_S * C.SR))), markers=[])
    mk, info = repair(rec)
    assert info["confidence"] < C.MARKER_CONF_MIN
    assert info["source"] == "low_confidence"
    assert len(mk) >= 50, "a low-confidence grid must still be returned"


def test_packet_drops_make_reconstruction_unreliable():
    period = C.CUE_PERIOD_S * C.SR
    rec = _FakeRec(_burst_recording(period, 100), markers=[], packet_drops=17)
    mk, info = repair(rec)
    assert info["source"] == "unreliable"
    assert len(mk) == 0


def test_validate_markers_flags_double_press():
    period = C.CUE_PERIOD_S * C.SR
    good = np.arange(60) * period + 100
    doubled = np.sort(np.append(good, good[10] + int(0.3 * C.SR))).astype(int)
    rec = _FakeRec(np.zeros((C.N_CH, int(good[-1] + period))), markers=doubled)
    v = validate_markers(rec)
    assert not v["ok"] and v["irregular"] >= 1


def test_grid_markers_does_not_accumulate_rounding_drift():
    """Grid points must be rounded off a float multiple, not summed integers."""
    period, phase = 1250.6, 37
    mk = grid_markers(200_000, period, phase)
    expected = phase + np.arange(len(mk)) * period
    assert np.abs(mk - expected).max() <= 0.5
