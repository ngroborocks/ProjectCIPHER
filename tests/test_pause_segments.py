"""Pause-aware marker handling: no valid cue lost, no phantom cue invented.

The real-data tests run against the word sessions in $CIPHER_DATA and skip when
it is absent. They pin the four failures that motivated this work:
  (a) control markers never become trials
  (b) a session with a multi-minute pause validates instead of being rejected
  (c) no phantom cues are invented across a pause (Harshith Time: 75, not 166)
  (d) the per-reason drop report accounts for every cue, exactly once
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from emg_pipeline import config as C
from emg_pipeline.io_brainflow import Recording, read_brainflow_csv
from emg_pipeline.marker_repair import (
    cue_segments, drop_pause_edges, grid_markers, repair, segment_of, validate_markers,
)
from emg_pipeline.qc import imi_threshold_s, trial_mask

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

PAUSE = C.MARKER_CODES["PAUSE"]
RESUME = C.MARKER_CODES["RESUME"]


# ------------------------------------------------------------ synthetic -----

def fake_rec(n_samples, cues, control=(), sr=C.SR):
    """A Recording carrying only the fields the marker/QC code reads."""
    idx = np.array([i for i, _ in control], int)
    code = np.array([c for _, c in control], float)
    return Recording(path=None, signals=np.zeros((C.N_CH, n_samples)),
                     markers=np.asarray(cues, int),
                     timestamps=np.arange(n_samples) / sr,
                     packet_drops=0, sr_est=float(sr),
                     control_idx=idx, control_code=code)


def grid(n, period_s=C.CUE_PERIOD_S, start=1000):
    return (start + np.arange(n) * period_s * C.SR).astype(int)


def test_no_control_markers_means_one_segment_spanning_the_file():
    """The digit-era path: segmentation must be a no-op."""
    rec = fake_rec(300 * C.SR, grid(50))
    assert cue_segments(rec) == [(0, 300 * C.SR)]
    assert (segment_of(rec.markers, cue_segments(rec)) == 0).all()
    assert drop_pause_edges(rec.markers, rec)[1].size == 0


def test_pause_splits_into_two_segments_and_validates():
    """(b) a 400 s pause must not make the grid invalid."""
    before = grid(40)
    after = grid(40, start=int(before[-1] + 400 * C.SR))
    cues = np.r_[before, after]
    rec = fake_rec(int(after[-1] + 10 * C.SR), cues,
                   control=[(int(before[-1] + C.SR), PAUSE),
                            (int(after[0] - C.SR), RESUME)])
    v = validate_markers(rec)
    assert v["n_segments"] == 2
    assert v["ok"], v
    assert v["imi_max"] > 300, "the gap is still reported, just not held against it"
    assert v["irregular"] == 0


def test_same_session_without_control_markers_is_rejected():
    """Guard on the guard: the gap IS a fault when no pause explains it."""
    before = grid(40)
    after = grid(40, start=int(before[-1] + 400 * C.SR))
    rec = fake_rec(int(after[-1] + 10 * C.SR), np.r_[before, after])
    assert not validate_markers(rec)["ok"]


def test_reconstruction_never_crosses_a_pause():
    """(c) grid points landing inside a pause gap are discarded."""
    rec = fake_rec(600 * C.SR, grid(10),
                   control=[(100 * C.SR, PAUSE), (500 * C.SR, RESUME)])
    segs = cue_segments(rec)
    assert segs == [(0, 100 * C.SR), (500 * C.SR, 600 * C.SR)]
    full = grid_markers(rec.n, C.CUE_PERIOD_S * C.SR, 0)
    kept = full[segment_of(full, segs) >= 0]
    assert len(kept) < len(full)
    assert not ((kept >= 100 * C.SR) & (kept < 500 * C.SR)).any()


def test_pause_edge_drop_removes_one_cue_each_side():
    before = grid(20)
    after = grid(20, start=int(before[-1] + 300 * C.SR))
    cues = np.r_[before, after]
    rec = fake_rec(int(after[-1] + 10 * C.SR), cues,
                   control=[(int(before[-1] + C.SR), PAUSE),
                            (int(after[0] - C.SR), RESUME)])
    kept, dropped = drop_pause_edges(cues, rec)
    assert dropped.tolist() == [int(before[-1]), int(after[0])]
    assert len(kept) == len(cues) - 2


def test_unmatched_trailing_pause_closes_the_last_segment():
    """Recording stopped while paused: no segment may run past the PAUSE."""
    cues = grid(30)
    rec = fake_rec(400 * C.SR, cues, control=[(int(cues[-1] + C.SR), PAUSE)])
    segs = cue_segments(rec)
    assert len(segs) == 1 and segs[0][1] == int(cues[-1] + C.SR)


def test_cue_inside_a_pause_gap_is_an_orphan():
    """A cue where cueing was stopped is never legitimate."""
    cues = np.r_[grid(20), np.array([150 * C.SR])]
    rec = fake_rec(600 * C.SR, np.sort(cues),
                   control=[(100 * C.SR, PAUSE), (500 * C.SR, RESUME)])
    v = validate_markers(rec)
    assert v["orphan_cues"] == 1 and not v["ok"]
    _, dropped = drop_pause_edges(rec.markers, rec)
    assert 150 * C.SR in dropped.tolist()


# ---- qc: IMI within segments, threshold relative to the cue period ---------

def test_imi_threshold_defaults_to_the_flat_digit_rule():
    assert imi_threshold_s() == C.QC_MIN_IMI_S
    assert imi_threshold_s(None) == C.QC_MIN_IMI_S
    assert imi_threshold_s(C.CUE_PERIOD_S) == pytest.approx(C.QC_MIN_IMI_S, abs=0.01)


def test_short_cue_period_session_keeps_its_trials():
    """Harshith - Eat in miniature: a 4.008 s grid is not 74 double presses."""
    n = 40
    X = (np.random.default_rng(0).standard_normal((n, C.N_CH, C.EPOCH_LEN)) * 20
         ).astype(np.float32)
    m = grid(n, period_s=4.008)
    flat = trial_mask(X, m)[1]
    rel = trial_mask(X, m, cue_period_s=4.008)[1]
    assert flat["imi"] == n - 1, "the flat threshold condemns the whole session"
    assert rel["imi"] == 0, "relative to its own period nothing is a double press"


def test_imi_is_measured_within_segments():
    """The first trial after a pause has no in-segment predecessor."""
    n = 20
    X = (np.random.default_rng(1).standard_normal((n, C.N_CH, C.EPOCH_LEN)) * 20
         ).astype(np.float32)
    m = grid(n)
    m[10:] += int(300 * C.SR)
    m[10] = m[9] + int(0.5 * C.SR)          # absurdly close in absolute terms
    seg = np.r_[np.zeros(10, int), np.ones(10, int)]
    assert trial_mask(X, m)[1]["imi"] == 1, "without segments it reads as a double press"
    assert trial_mask(X, m, segment=seg)[1]["imi"] == 0, "within segments it has no predecessor"


def test_segment_length_is_validated():
    X = np.zeros((5, C.N_CH, C.EPOCH_LEN), np.float32)
    with pytest.raises(ValueError, match="segment has"):
        trial_mask(X, grid(5), segment=np.zeros(4, int))


# ------------------------------------------------------------ real data -----

def word_sessions(subject):
    root = C.DATA_ROOT / C.SUBJECTS[subject]
    if not root.exists():
        pytest.skip(f"{root} not present")
    out = []
    for p in sorted(root.rglob("*.cues.json")):
        side = json.loads(p.read_text())
        if len(side.get("cues", [])) < C.WORD_MIN_CUES:
            continue
        out.append((p, side))
    if not out:
        pytest.skip("no word sessions")
    return out


@pytest.mark.parametrize("subject", list(C.WORD_SUBJECTS))
def test_a_control_markers_never_become_trials(subject):
    """(a) no epoch is ever cut at a PAUSE/RESUME/IGNORE sample."""
    saw_control = 0
    for p, side in word_sessions(subject):
        rec = read_brainflow_csv(p.with_name(side["csv"]))
        saw_control += len(rec.control_idx)
        assert (rec.control_code >= C.MARKER_CTRL_MIN).all()
        mk, _ = repair(rec)
        assert not np.isin(mk, rec.control_idx).any(), f"{p.parent.name}: control cued"
    assert saw_control > 0, "these subjects are supposed to contain control markers"


@pytest.mark.parametrize("subject", list(C.WORD_SUBJECTS))
def test_b_every_word_session_validates(subject):
    """(b) including the ones with multi-minute pauses."""
    for p, side in word_sessions(subject):
        rec = read_brainflow_csv(p.with_name(side["csv"]))
        v = validate_markers(rec)
        assert v["ok"], f"{p.parent.name} rejected: {v}"
        _, info = repair(rec)
        assert info["source"] == "recorded", f"{p.parent.name} -> {info['source']}"


def test_b_paused_session_has_a_huge_gap_and_still_validates():
    """The specific failure: a multi-minute gap used to reject the session."""
    for p, side in word_sessions("harshith_words"):
        rec = read_brainflow_csv(p.with_name(side["csv"]))
        v = validate_markers(rec)
        if v["imi_max"] > 300:
            assert v["ok"] and v["n_segments"] >= 2
            return
    pytest.skip("no session with a >300 s pause in this tree")


@pytest.mark.parametrize("subject", list(C.WORD_SUBJECTS))
def test_c_no_phantom_cues(subject):
    """(c) the repaired cue count never exceeds what the sidecar recorded."""
    for p, side in word_sessions(subject):
        rec = read_brainflow_csv(p.with_name(side["csv"]))
        mk, _ = repair(rec)
        n_side = len(side["cues"])
        assert len(mk) <= n_side, f"{p.parent.name}: {len(mk)} cues > {n_side} in sidecar"
        assert len(mk) >= n_side - 1, f"{p.parent.name}: lost cues ({len(mk)} of {n_side})"


def test_c_harshith_time_gives_75_not_166():
    """The headline regression: the worst phantom-cue session."""
    for p, side in word_sessions("harshith_words"):
        if side["classes"][0].casefold() != "time":
            continue
        rec = read_brainflow_csv(p.with_name(side["csv"]))
        mk, info = repair(rec)
        assert info["source"] == "recorded"
        assert len(mk) == 75, f"expected 75 cues, got {len(mk)}"
        return
    pytest.skip("Harshith Time not present")


@pytest.mark.parametrize("subject", list(C.WORD_SUBJECTS))
def test_d_drop_report_accounts_for_every_cue(subject):
    """(d) sidecar cues == kept + every per-reason drop, counted once each."""
    from build_words_cache import build_session

    for p, side in word_sessions(subject):
        res = build_session(p, side)
        rep = res["drops"]
        assert res["n_cues"] == len(side["cues"])
        assert all(v >= 0 for v in rep.values())
        assert res["n_trials"] + sum(rep.values()) == res["n_cues"], (p.parent.name, rep)
