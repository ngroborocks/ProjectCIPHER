"""Module 6 — the reason array must explain every trial, kept or dropped."""
import numpy as np
import pytest
from emg_pipeline import config as C
from emg_pipeline.qc import trial_mask, RULE_ORDER, REASON_OK


def clean(n=40, amp=20.0, seed=0):
    """n epochs of plausible EMG: same peak scale, so nothing trips a rule."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((n, C.N_CH, C.EPOCH_LEN)) * amp).astype(np.float32)


def grid(n, period_s=C.CUE_PERIOD_S):
    return (np.arange(n) * period_s * C.SR).astype(int)


def test_reason_length_dtype_and_vocabulary():
    X = clean()
    keep, counts, reason = trial_mask(X, grid(len(X)))
    assert reason.shape == (len(X),)
    assert set(np.unique(reason)) <= {REASON_OK, *RULE_ORDER}


def test_clean_session_is_all_ok():
    X = clean()
    keep, counts, reason = trial_mask(X, grid(len(X)))
    assert keep.all() and (reason == REASON_OK).all()
    assert sum(counts.values()) == 0


@pytest.mark.parametrize("cause,mutate,extra", [
    # peak well past QC_PEAK_MULT x the session median peak
    ("amplitude", lambda X, m: X.__setitem__((7, 3, 100), 50 * np.abs(X).max()), {}),
    # one channel with no signal at all -> lost contact
    ("flat", lambda X, m: X.__setitem__((11, 5, slice(None)), 0.0), {}),
    # cue 20 arrives less than QC_MIN_IMI_S after cue 19 -> double press
    ("imi", None, {}),
    # a dropped packet lands inside trial 14's window
    ("packet", None, {}),
])
def test_each_rule_names_itself(cause, mutate, extra):
    X = clean(); m = grid(len(X)); kw = {}
    if mutate is not None:
        mutate(X, m)
        bad = 7 if cause == "amplitude" else 11
    elif cause == "imi":
        bad = 20
        m[bad] = m[bad - 1] + int((C.QC_MIN_IMI_S - 0.5) * C.SR)
    else:
        bad = 14
        kw["packet_drop_idx"] = np.array([m[bad] + C.EPOCH_LEN // 2])
    keep, counts, reason = trial_mask(X, m, **kw)
    assert reason[bad] == cause, (cause, reason[bad])
    assert counts[cause] >= 1
    assert not keep[bad]


def test_reason_agrees_with_keep_and_counts():
    """'ok' exactly where keep is True; each count == that reason's tally."""
    X = clean()
    X[3, 0, 10] = 60 * np.abs(X).max()      # amplitude
    X[9, 2, :] = 0.0                        # flat
    m = grid(len(X)); m[25] = m[24] + int(1.0 * C.SR)   # imi
    keep, counts, reason = trial_mask(X, m, packet_drop_idx=np.array([m[30] + 5]))
    assert np.array_equal(keep, reason == REASON_OK)
    for name in RULE_ORDER:
        assert int((reason == name).sum()) == counts[name]
    assert int(keep.sum()) + sum(counts.values()) == len(X)


def test_first_rule_in_order_wins_when_a_trial_trips_two():
    """A trial that is both over-amplitude and flat is charged to 'amplitude' only."""
    X = clean()
    X[5, 0, 10] = 60 * np.abs(X).max()      # amplitude on ch0 ...
    X[5, 4, :] = 0.0                        # ... and a dead ch4 on the same trial
    keep, counts, reason = trial_mask(X, grid(len(X)))
    assert reason[5] == "amplitude"
    assert counts["amplitude"] == 1 and counts["flat"] == 0
    assert int(keep.sum()) + sum(counts.values()) == len(X)
