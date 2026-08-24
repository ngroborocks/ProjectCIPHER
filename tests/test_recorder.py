"""Recorder tests — the whole cue loop, with no Cyton anywhere.

Every board call goes through `recorder.FakeBoard` (BoardIO's surface), every
keypress through `recorder.ScriptedKeys`, and time through
`recorder.VirtualClock`, so a 100-second session runs instantly and
deterministically. Files land in tmp_path; nothing touches $CIPHER_DATA.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from emg_pipeline import config as C

# scripts/ is not a package; load recorder.py by path.
_spec = importlib.util.spec_from_file_location("recorder", ROOT / "scripts" / "recorder.py")
recorder = importlib.util.module_from_spec(_spec)
sys.modules["recorder"] = recorder   # @dataclass needs the module registered
_spec.loader.exec_module(recorder)


def run_session(tmp_path, classes, reps, schedule, seed=7):
    """Drive a full session on the fake board and hand back everything."""
    vc = recorder.VirtualClock()
    started = vc.now()
    plan = recorder.make_plan("sub", classes, reps, C.CUE_PERIOD_S,
                              recorder.DEFAULT_JITTER_S, seed, started,
                              port="FakeBoard")
    csv_path, sidecar_path = recorder.paths_for(tmp_path, plan.subject, started)
    board = recorder.FakeBoard(clock=vc, now=vc.now, seed=seed)
    keys = recorder.ScriptedKeys(schedule, vc)
    sidecar, ok = recorder.run_session(
        plan, board, csv_path, sidecar_path, recorder.NullDisplay(), keys,
        clock=vc, sleep=vc.sleep, now=vc.now, out=lambda *a, **k: None)
    return dict(plan=plan, board=board, sidecar=sidecar, ok=ok,
                csv=csv_path, sidecar_path=sidecar_path, keys=keys)


def max_run(seq):
    best = run = 1
    for a, b in zip(seq, seq[1:]):
        run = run + 1 if a == b else 1
        best = max(best, run)
    return best


def test_cue_list_balanced_and_no_three_in_a_row():
    """(a) exactly `reps` of every class, never three of one in a row."""
    for seed in range(20):
        rng = np.random.default_rng(seed)
        cues = recorder.build_cue_list(C.CLASSES, 10, rng)
        assert len(cues) == 10 * len(C.CLASSES)
        assert {c: cues.count(c) for c in C.CLASSES} == {c: 10 for c in C.CLASSES}
        assert max_run(cues) <= recorder.MAX_RUN
    # the pathological shapes still hold
    rng = np.random.default_rng(0)
    two = recorder.build_cue_list(["A", "B"], 25, rng)
    assert two.count("A") == two.count("B") == 25 and max_run(two) <= 2
    # a single-class session is allowed (legacy style) but unconstrained
    assert recorder.build_cue_list(["A"], 3, rng) == ["A", "A", "A"]


def test_intervals_within_period_plus_minus_jitter():
    """(b) every inter-cue interval sits inside period +/- jitter, and moves."""
    period, jitter = C.CUE_PERIOD_S, recorder.DEFAULT_JITTER_S
    rng = np.random.default_rng(3)
    iv = recorder.build_intervals(100, period, jitter, rng)
    assert len(iv) == 99
    assert min(iv) >= period - jitter and max(iv) <= period + jitter
    assert np.std(iv) > 0.1                      # actually jittered, not a grid
    assert abs(np.mean(iv) - period) < 0.15
    # and the plan the session runs on carries them unchanged
    plan = recorder.make_plan("s", ["A", "B"], 5, period, jitter, 1, 1.7e9)
    assert all(period - jitter <= x <= period + jitter for x in plan.intervals)


def test_pause_inserts_90_91_and_no_cue_between(tmp_path):
    """(c) [p]/[r] write PAUSE/RESUME and no cue fires while paused."""
    r = run_session(tmp_path, ["Zero", "One", "Two"], 2,
                    {1: [("p", 0.2), ("r", 3.0)]})
    codes = [v for _, v in r["board"].markers]
    assert codes.count(recorder.PAUSE_CODE) == 1
    assert codes.count(recorder.RESUME_CODE) == 1
    lo, hi = codes.index(recorder.PAUSE_CODE), codes.index(recorder.RESUME_CODE)
    assert lo < hi
    between = codes[lo + 1:hi]
    assert not any(recorder.is_cue_code(v, 3) for v in between), between
    # sample indices tell the same story
    pause_s = next(s for s, v in r["board"].markers if v == recorder.PAUSE_CODE)
    resume_s = next(s for s, v in r["board"].markers if v == recorder.RESUME_CODE)
    assert not [s for s, v in r["board"].cue_markers(3) if pause_s < s < resume_s]
    pauses = r["sidecar"].data["pauses"]
    assert pauses == [{"pause_sample": pause_s, "resume_sample": resume_s}]
    # all 6 cues still happen, and the resume waits a full interval
    assert len(r["sidecar"].data["cues"]) == 6
    gap = (r["sidecar"].data["cues"][2]["sample"] - resume_s) / C.SR
    assert gap >= C.CUE_PERIOD_S - recorder.DEFAULT_JITTER_S - 0.1


def test_ignore_voids_two_before_and_two_after(tmp_path):
    """(d) [x] after cue 5 of 20 voids exactly cues 4,5,6,7 (0-based)."""
    r = run_session(tmp_path, ["Zero", "One", "Two", "Three"], 5,
                    {5: [("x", 0.2)]})
    cues = r["sidecar"].data["cues"]
    assert len(cues) == 20
    voided = {i for i, c in enumerate(cues) if c["ignored"]}
    assert voided == {4, 5, 6, 7}
    for i in sorted(voided):
        assert "ignore" in cues[i]["reason"].lower()
    assert all(c["reason"] is None for i, c in enumerate(cues) if i not in voided)
    # the IGNORE marker itself is in the raw record, once
    assert [v for _, v in r["board"].markers].count(recorder.IGNORE_CODE) == 1
    # voided cues were still shown and still recorded (timing stays uniform)
    assert all(isinstance(cues[i]["sample"], int) for i in voided)
    assert r["sidecar"].data["pending_ignored"] == []


def test_sidecar_round_trips_and_matches_inserted_markers(tmp_path):
    """(e) sidecar labels == the markers FakeBoard actually received."""
    r = run_session(tmp_path, ["Zero", "One", "Two"], 3,
                    {2: [("p", 0.2), ("r", 2.0)], 4: [("x", 0.3)]})
    data = json.loads(Path(r["sidecar_path"]).read_text())      # from disk
    assert data == r["sidecar"].data
    cue_markers = r["board"].cue_markers(len(data["classes"]))
    assert len(cue_markers) == len(data["cues"]) == 9
    for (sample, code), cue in zip(cue_markers, data["cues"]):
        assert cue["sample"] == sample
        assert cue["label"] == data["classes"][recorder.class_from_code(code)]
    assert [c["label"] for c in data["cues"]] == r["plan"].cues
    assert data["seed"] == r["plan"].seed and data["classes"] == r["plan"].classes
    # and the end-of-session CSV cross-check agreed
    assert r["ok"] is True
    assert recorder.cross_check(r["csv"], data, out=lambda *a, **k: None)


def test_sidecar_matches_task12_spec(tmp_path):
    """(f) the sidecar carries every key Task 12 promises, correctly typed."""
    r = run_session(tmp_path, ["Zero", "One"], 3, {1: [("x", 0.2)]})
    data = json.loads(Path(r["sidecar_path"]).read_text())
    assert recorder.validate_sidecar(data) == []
    for key in ("subject", "started_unix", "seed", "cue_period_s", "jitter_s",
                "classes", "cues", "pauses", "notes"):
        assert key in data, key
    assert isinstance(data["subject"], str) and isinstance(data["seed"], int)
    assert isinstance(data["started_unix"], float)
    assert isinstance(data["cue_period_s"], float) and isinstance(data["jitter_s"], float)
    assert data["classes"] == ["Zero", "One"] and isinstance(data["notes"], str)
    for cue in data["cues"]:
        assert set(cue) == set(recorder.SIDECAR_CUE_KEYS)
        assert isinstance(cue["sample"], int) and cue["sample"] >= 0
        assert cue["label"] in data["classes"]
        assert isinstance(cue["t_unix"], float) and isinstance(cue["ignored"], bool)
        assert cue["reason"] is None or isinstance(cue["reason"], str)
    for p in data["pauses"]:
        assert set(p) == set(recorder.SIDECAR_PAUSE_KEYS)
    # a missing key is caught rather than silently accepted
    broken = dict(data); broken.pop("classes")
    assert recorder.validate_sidecar(broken)
