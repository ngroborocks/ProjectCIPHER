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


# =========================================================================
# Task 14 — fullscreen GUI presentation (no display server, no Cyton)
# =========================================================================
def test_cue_on_s_is_a_display_window_inside_config(tmp_path):
    """(g) CUE_ON_S lives in config and is shorter than the shortest interval,
    so the cue text always clears before the next cue fires."""
    assert isinstance(C.CUE_ON_S, float)
    assert 0.0 < C.CUE_ON_S < C.CUE_PERIOD_S - recorder.DEFAULT_JITTER_S


def _states_of(tmp_path, classes, reps, schedule, seed=7):
    """Run a headless session and hand back every display state it emitted."""
    vc = recorder.VirtualClock()
    started = vc.now()
    plan = recorder.make_plan("sub", classes, reps, C.CUE_PERIOD_S,
                              recorder.DEFAULT_JITTER_S, seed, started,
                              port="FakeBoard")
    csv_path, sidecar_path = recorder.paths_for(tmp_path, plan.subject, started)
    board = recorder.FakeBoard(clock=vc, now=vc.now, seed=seed)
    disp = recorder.NullDisplay()
    keys = recorder.ScriptedKeys(schedule, vc)
    recorder.run_session(plan, board, csv_path, sidecar_path, disp, keys,
                         clock=vc, sleep=vc.sleep, now=vc.now,
                         out=lambda *a, **k: None)
    return disp.states, plan


def test_cue_shows_word_for_cue_on_s_then_fixation_cross(tmp_path):
    """(h) the word is shown (mode CUE) only within CUE_ON_S of a cue; the rest
    of every interval is mode REST with no word — the state a GUI draws a cross
    for. Word never leaks the *next* cue: CUE-mode words are already-issued."""
    states, plan = _states_of(tmp_path, ["Zero", "One", "Two"], 2, {})
    modes = {s["mode"] for s in states}
    assert "CUE" in modes and "REST" in modes, modes
    for s in states:
        if s["mode"] == "CUE":
            assert s["word"] in plan.classes
        elif s["mode"] == "REST":
            assert s["word"] == ""
    # both a paused-independent CUE and a REST occur after the first cue
    assert any(s["mode"] == "REST" for s in states)
    # raw fields a GUI needs are present and typed
    last = states[-1]
    for k in ("frac", "done", "total", "elapsed_s", "eta_s", "stds"):
        assert k in last
    assert 0.0 <= last["frac"] <= 1.0


def test_paused_state_reports_paused_mode(tmp_path):
    """(i) while paused the mode is PAUSED (the GUI draws big 'PAUSED'), and no
    CUE/REST leaks through until resume."""
    states, _ = _states_of(tmp_path, ["Zero", "One", "Two"], 2,
                           {1: [("p", 0.2), ("r", 3.0)]})
    assert any(s["mode"] == "PAUSED" for s in states)
    for s in states:
        if s["mode"] == "PAUSED":
            assert s["paused"] is True
            assert s["word"] == "PAUSED"


def test_cue_font_px_puts_five_chars_in_half_the_width():
    """(j) auto-size: five reference chars fill ~half the screen width, capped
    by height, floored on tiny screens. Pure — no window opened."""
    for w, h in [(1920, 1080), (2560, 1440), (3840, 2160), (1366, 768)]:
        px = recorder.cue_font_px(w, h)
        by_height = int(h * 0.6)
        if px < by_height:                       # width governs the size
            got = 5 * recorder.GUI_CHAR_FRAC * px  # advance of a 5-char cue
            assert abs(got - 0.5 * w) <= 5, (w, h, px, got)
        else:                                    # height cap governs
            assert px == by_height, (w, h, px)
    # height cap dominates on very wide screens
    assert recorder.cue_font_px(10000, 500) == int(500 * 0.6)
    # floor holds on a tiny screen
    assert recorder.cue_font_px(100, 100) == recorder.GUI_MIN_FONT_PX


def test_contact_gate_logic_matches_flat_and_railed_rule():
    """(k) the GUI gate's per-channel pass/fail uses the same flat/railed rule
    as contact_check(): flat below QC_FLAT_UV, railed above RAIL_MEAN_UV."""
    stds = np.full(C.N_CH, 20.0)
    means = np.zeros(C.N_CH)
    assert recorder.contact_problems(stds, means) == []
    assert all(recorder.channel_passes(stds[i], means[i]) for i in range(C.N_CH))
    # a flat channel fails
    flat = stds.copy(); flat[3] = 0.5 * C.QC_FLAT_UV
    probs = recorder.contact_problems(flat, means)
    assert any("ch4" in p and "flat" in p for p in probs)
    assert not recorder.channel_passes(flat[3], means[3])
    # a railed channel fails
    rail = means.copy(); rail[5] = 2 * recorder.RAIL_MEAN_UV
    probs = recorder.contact_problems(stds, rail)
    assert any("ch6" in p and "railed" in p for p in probs)
    assert not recorder.channel_passes(stds[5], rail[5])
    # near-rail (Omar Three) is only a warning: it still passes
    near = means.copy(); near[0] = recorder.NEAR_RAIL_MEAN_UV + 1.0
    assert recorder.contact_problems(stds, near) == []
    assert recorder.channel_passes(stds[0], near[0])


def test_gui_keys_are_fifo_and_lowercased():
    """(l) tkinter bindings feed GuiKeys; it drains FIFO like the real reader."""
    k = recorder.GuiKeys()
    assert k.get() is None
    k.push("P"); k.push("x"); k.push("")   # empty ignored
    assert k.get() == "p"
    assert k.get() == "x"
    assert k.get() is None
    assert not hasattr(k, "on_cue_done")   # keeps Session's scripted hook dormant


def test_tkdisplay_offers_the_display_surface_without_opening_a_window():
    """(m) TkDisplay is a drop-in for Display plus contact_gate — checked at the
    class level so CI needs no display server."""
    for name in ("start", "update", "stop", "message", "contact_gate"):
        assert callable(getattr(recorder.TkDisplay, name)), name


class _FakeGateDisplay(recorder.NullDisplay):
    """A display that owns a contact_gate, to drive run_session's gate branch
    without tkinter."""

    def __init__(self, result):
        super().__init__()
        self._result = result
        self.gated = False

    def contact_gate(self, board, sleep=None, out=None):
        self.gated = True
        return self._result


def _run_with_display(tmp_path, display, classes=("Zero", "One"), reps=2, seed=7):
    vc = recorder.VirtualClock()
    started = vc.now()
    plan = recorder.make_plan("sub", list(classes), reps, C.CUE_PERIOD_S,
                              recorder.DEFAULT_JITTER_S, seed, started,
                              port="FakeBoard")
    csv_path, sidecar_path = recorder.paths_for(tmp_path, plan.subject, started)
    board = recorder.FakeBoard(clock=vc, now=vc.now, seed=seed)
    keys = recorder.ScriptedKeys({}, vc)
    sidecar, ok = recorder.run_session(
        plan, board, csv_path, sidecar_path, display, keys,
        clock=vc, sleep=vc.sleep, now=vc.now, out=lambda *a, **k: None)
    return sidecar, ok, sidecar_path


def test_gate_override_is_logged_into_the_sidecar_notes(tmp_path):
    """(n) clicking Start on a failing gate proceeds and records the override in
    the sidecar notes, with the flagged channels."""
    disp = _FakeGateDisplay((True, True, ["ch3 flat: std 0.10 uV < 0.5"]))
    sidecar, ok, _ = _run_with_display(tmp_path, disp)
    assert disp.gated
    assert sidecar is not None
    notes = sidecar.data["notes"].lower()
    assert "overrid" in notes and "ch3" in sidecar.data["notes"]
    assert ok is True   # the session still ran and cross-checked


def test_gate_close_aborts_cleanly(tmp_path):
    """(o) closing the gate window (proceed=False) aborts before any cue and
    leaves an 'aborted at contact gate' note on disk."""
    disp = _FakeGateDisplay((False, False, ["no data flowing"]))
    sidecar, ok, sidecar_path = _run_with_display(tmp_path, disp)
    assert sidecar is None and ok is False
    data = json.loads(Path(sidecar_path).read_text())
    assert data["cues"] == []
    assert "aborted at contact gate" in data["notes"]


def test_gate_start_is_always_armed_and_flags_override_on_failure():
    """(n2) warn-but-allow: clicking the gate's Start ALWAYS proceeds; arming no
    longer depends on the channels passing. The click is logged as an override
    exactly when one or more channels are railed/flat."""
    stds = np.full(C.N_CH, 20.0)
    means = np.zeros(C.N_CH)
    # every channel passes: proceed, and it is not an override
    assert recorder.gate_click_outcome(stds, means) == (True, False)
    # a flat channel still proceeds, but the start is flagged as an override
    flat = stds.copy(); flat[2] = 0.0
    assert recorder.gate_click_outcome(flat, means) == (True, True)
    # a railed channel: same -- proceeds, flagged as an override
    rail = means.copy(); rail[5] = 2 * recorder.RAIL_MEAN_UV
    assert recorder.gate_click_outcome(stds, rail) == (True, True)
    # proceed stays True no matter how many channels fail
    assert recorder.gate_click_outcome(np.zeros(C.N_CH), means) == (True, True)


def test_gate_warning_line_counts_railed_or_flat_channels():
    """(n3) the gate shows a clear red warning naming how many channels are
    railed/flat (data unusable there), and nothing when every channel passes."""
    stds = np.full(C.N_CH, 20.0)
    means = np.zeros(C.N_CH)
    assert recorder.gate_warning_line(stds, means) == ""
    bad = stds.copy(); bad[1] = 0.0; bad[4] = 0.0        # two flat channels
    line = recorder.gate_warning_line(bad, means)
    assert line.startswith("2 channels railed/flat")
    assert "data will be unusable on those channels" in line
    # a railed channel counts as failing too
    rail = means.copy(); rail[0] = 2 * recorder.RAIL_MEAN_UV
    assert recorder.gate_warning_line(stds, rail).startswith("1 channels railed/flat")
    # before any data flows it is its own message, not a channel count
    assert "no data" in recorder.gate_warning_line(stds, means, have=False).lower()


def test_default_port_is_com5_and_port_flag_overrides():
    """(p) the hardcoded serial-port default is COM5 (the terminal prompt
    default), and --port overrides it without prompting."""
    assert recorder.DEFAULT_PORT == "COM5"

    class _Args:
        subject = "sub"; classes = "Zero,One"; reps = None
        period = None; jitter = None; port = None

    # accept every default (empty input) -> the port default is COM5
    cfg = recorder.interview(_Args, input_fn=lambda *_: "",
                             out=lambda *a, **k: None)
    assert cfg["port"] == "COM5"
    # --port wins in the terminal path and is never prompted for
    _Args.port = "COM9"
    cfg2 = recorder.interview(_Args, input_fn=lambda *_: "",
                              out=lambda *a, **k: None)
    assert cfg2["port"] == "COM9"


# =========================================================================
# Task 14 follow-up — GUI startup dialog + automatic session paths
# =========================================================================
def test_session_dir_has_subject_date_setname_and_is_unique(tmp_path):
    """(h) the auto output dir carries subject, date and setname, and two
    sessions started in the SAME minute get distinct, both-existing dirs."""
    from datetime import datetime
    started = 1_700_000_000.0                       # a fixed wall-clock instant
    day = datetime.fromtimestamp(started).strftime("%Y-%m-%d")
    d1, w1 = recorder.make_session_dir("harshith", "digits", started, data_root=tmp_path)
    d2, w2 = recorder.make_session_dir("harshith", "digits", started, data_root=tmp_path)
    for d in (d1, d2):
        assert "harshith_interleaved" in d.parts    # subject
        assert day in d.parts                        # date
        assert d.name.startswith("digits_")          # setname_HHMM
        assert d.exists()
    assert d1 != d2                                  # unique within one minute
    assert w1 is None and w2 is None                 # data_root given -> no warning


def test_session_dir_defaults_to_project_data_dir_without_a_warning(tmp_path, monkeypatch):
    """(h') with CIPHER_DATA unset the session defaults into the project's own
    data/ folder (DEFAULT_DATA_ROOT) and no warning is raised -- it is a stable,
    intentional default, not the old CWD-relative ./recordings/ fallback."""
    monkeypatch.delenv("CIPHER_DATA", raising=False)
    fake_root = tmp_path / "data"                     # don't touch the real data/
    monkeypatch.setattr(recorder, "DEFAULT_DATA_ROOT", fake_root)
    d, warn = recorder.make_session_dir("omar", "words", 1_700_000_000.0)
    assert fake_root in d.parents                     # lands under the project data root
    assert "omar_interleaved" in d.parts and d.name.startswith("words_")
    assert warn is None
    assert d.exists()


def test_dialog_state_requires_a_nonempty_subject():
    """(j) validation lives in the state machine, so it is checked with no real
    Tk: an empty (or whitespace) subject can never proceed."""
    st = recorder.DialogState()
    assert st.subject == "" and not st.can_proceed()
    with pytest.raises(ValueError):
        st.resolve()
    st.subject = "   "
    assert not st.can_proceed()                      # whitespace only is still empty
    st.subject = "harshith"
    assert st.can_proceed()
    cfg = st.resolve()
    assert cfg["subject"] == "harshith" and cfg["reps"] == recorder.DEFAULT_REPS


def test_dialog_setname_tracks_the_radio_and_edits():
    """(j') the radio pre-fills the class box (digits/words), and any edit flips
    the setname to 'custom'; duplicate classes cannot proceed."""
    st = recorder.DialogState(subject="harshith", wordset="digits")
    assert st.classes() == list(C.CLASSES) and st.setname() == "digits"
    st.choose("words")
    assert st.classes() == recorder.WORD_SET and st.setname() == "words"
    st.words = "alpha,beta,gamma"                    # edited away from a preset
    assert st.setname() == "custom" and st.can_proceed()
    st.words = "a,a,b"                               # duplicates are rejected
    assert not st.can_proceed()


def test_gui_interview_and_end_screen_exist_without_a_display():
    """(m') the GUI dialog and end screen are wired without opening a window."""
    assert callable(recorder.gui_interview)
    for name in ("close", "end_screen"):
        assert callable(getattr(recorder.TkDisplay, name)), name


# =========================================================================
# Task 15 — visual channel toggles + hotkey legend (display only)
# =========================================================================
def test_channel_view_hide_show_is_display_only():
    """(k) 1-8 flip a channel's bar, 0 restores all, and the whole thing is
    display only: the gate's pass/fail verdict is identical with every channel
    hidden, and a genuinely failing channel still fails whether shown or hidden."""
    v = recorder.ChannelView()
    assert v.hidden == set()
    # 1-8 flip the matching channel (1-based key -> 0-based channel)
    assert v.handle_key("3") and v.is_hidden(2)
    assert v.handle_key("3") and not v.is_hidden(2)       # flip back
    for k in "1245678":                                    # hide all but ch3
        assert v.handle_key(k)
    assert v.hidden == {0, 1, 3, 4, 5, 6, 7}
    # 0 restores everything
    assert v.handle_key("0") and v.hidden == set()
    # non-visibility keys are not consumed by the view
    assert not v.handle_key("p") and not v.handle_key("h") and not v.handle_key("9")
    # display only: the gate verdict never depends on what is hidden
    stds = np.full(C.N_CH, 20.0)
    means = np.zeros(C.N_CH)
    good = recorder.gate_ok(stds, means)
    assert good is True and recorder.contact_problems(stds, means) == []
    for k in "12345678":                                   # hide every channel
        v.handle_key(k)
    assert v.hidden == set(range(C.N_CH))
    assert recorder.gate_ok(stds, means) is good           # verdict unchanged
    # and a genuinely failing channel still fails, shown or hidden
    bad = stds.copy(); bad[3] = 0.0
    assert recorder.gate_ok(bad, means) is False


def test_hidden_failing_channel_auto_unhides_when_it_blocks_start():
    """(l) a hidden channel that is failing is an invisible blocker; the view
    un-hides and flashes it so the operator can see what stops Start, while a
    hidden *passing* channel is left alone."""
    v = recorder.ChannelView()
    v.handle_key("4")                     # hide ch4 (index 3)
    v.handle_key("6")                     # hide ch6 (index 5)
    assert v.is_hidden(3) and v.is_hidden(5)
    passes = [True] * C.N_CH
    passes[3] = False                     # ch4 is failing; ch6 still passes
    revealed = v.reveal_blockers(passes, now=100.0, flash_s=0.6)
    assert revealed == [3]                # only the failing hidden channel
    assert not v.is_hidden(3)             # auto-unhidden...
    assert v.is_flashing(3, now=100.0)    # ...and flashing
    assert not v.is_flashing(3, now=100.6)   # the flash expires on its own
    assert v.is_hidden(5)                 # the passing hidden channel stays hidden
    # nothing to reveal once every hidden channel passes
    assert v.reveal_blockers([True] * C.N_CH, now=200.0, flash_s=0.6) == []
    assert v.is_hidden(5)


def test_help_overlay_auto_closes_and_never_touches_cue_timing(tmp_path):
    """(m) the H overlay self-closes after HELP_AUTO_CLOSE_S (so no cue is missed
    under it) and any key closes it; opening it mid-session changes nothing about
    the cue clock — the state-machine tick count is identical with and without."""
    ov = recorder.HelpOverlay()
    assert not ov.open
    ov.toggle(now=0.0)
    assert ov.open
    assert ov.tick(now=recorder.HELP_AUTO_CLOSE_S - 0.01) is True    # still up
    assert ov.tick(now=recorder.HELP_AUTO_CLOSE_S) is False          # timer fired
    assert not ov.open
    ov.toggle(now=0.0)                     # any key closes it early
    assert ov.open and ov.on_key() is True and not ov.open
    assert ov.on_key() is False            # nothing to close now

    # opening the overlay mid-session is display only: same ticks, same cues.
    base, _ = _states_of(tmp_path, ["Zero", "One", "Two"], 2, {})
    withov, _ = _states_of(tmp_path, ["Zero", "One", "Two"], 2,
                           {0: [("h", 0.2)], 1: [("h", 0.2), ("h", 0.5)]})
    assert len(base) == len(withov)        # identical state-machine tick count
    assert ([s["word"] for s in base if s["mode"] == "CUE"]
            == [s["word"] for s in withov if s["mode"] == "CUE"])   # same cues
    assert base[-1]["done"] == withov[-1]["done"]
    # the overlay state surfaced so a GUI can draw it, and it really did open
    assert any(s.get("help_open") for s in withov)
    assert not any(s.get("help_open") for s in base)


# =========================================================================
# Task 16 — full parameter dialog with validation (headless, DialogState)
# =========================================================================
def test_every_interview_param_has_a_dialog_counterpart():
    """(n) drift guard: the terminal interview and the GUI dialog must set the
    exact same session parameters, so a default can never be reachable from one
    path but hidden in the other (the COM3/port bug). Introspects the cfg each
    path actually produces and asserts 1:1 key coverage -- written first so it
    fails the moment the two paths drift."""
    class _Args:
        subject = "sub"; classes = "Zero,One"; reps = None
        cue_on = None; period = None; jitter = None; port = None
    term_cfg = recorder.interview(_Args, input_fn=lambda *_: "",
                                  out=lambda *a, **k: None)
    st = recorder.DialogState(subject="sub")
    st.words = "Zero,One"
    dlg_cfg = st.resolve()
    assert set(term_cfg) == set(dlg_cfg)          # neither path has an extra param
    for key in ("subject", "classes", "reps", "cue_on", "period", "jitter", "port"):
        assert key in term_cfg and key in dlg_cfg, key
    # the shared timing landed as a usable number in both, not just a present key
    assert term_cfg["cue_on"] == dlg_cfg["cue_on"] == C.CUE_ON_S


def test_dialog_validation_matrix_and_live_rest_range():
    """(o) each timing rule independently rejects a bad value and OK re-arms once
    it is fixed; port must be non-empty; the derived rest-range string is right."""
    def st(**kw):
        s = recorder.DialogState(subject="sub")   # valid subject + valid defaults
        for k, v in kw.items():
            setattr(s, k, v)
        return s
    assert st().can_proceed()                                     # baseline valid
    # cue_on must be > CUE_ON_MIN_S
    assert not st(cue_on=recorder.CUE_ON_MIN_S).can_proceed()
    assert st(cue_on=2.0).can_proceed()                           # re-arms
    # period must be >= cue_on + MIN_REST_S
    assert not st(cue_on=2.0, period=2.0 + recorder.MIN_REST_S - 0.1).can_proceed()
    assert st(cue_on=2.0, period=2.0 + recorder.MIN_REST_S).can_proceed()
    # jitter must be within [0, period - cue_on - JITTER_REST_MARGIN_S]
    hi = 5.0 - 2.0 - recorder.JITTER_REST_MARGIN_S
    assert not st(cue_on=2.0, period=5.0, jitter=-0.1).can_proceed()
    assert not st(cue_on=2.0, period=5.0, jitter=hi + 0.1).can_proceed()
    assert st(cue_on=2.0, period=5.0, jitter=hi).can_proceed()
    # port must be non-empty; a blank/unparseable numeric field is invalid too
    assert not st(port="").can_proceed() and not st(port="   ").can_proceed()
    assert st(port="COM7").can_proceed()
    assert not st(cue_on=None).can_proceed()
    # the rest readout is (period +/- jitter) - cue_on, formatted for the operator
    assert recorder.rest_range_str(2.0, 5.0, 0.5) == "rest: 2.5-3.5 s"
    assert recorder.rest_range_str(2.0, 6.0, 1.0) == "rest: 3.0-5.0 s"


def test_dialog_values_flow_into_plan_and_sidecar(tmp_path):
    """(p) the values the dialog resolves reach the SessionPlan and the sidecar,
    with cue_on_s written immediately next to cue_period_s."""
    st = recorder.DialogState(subject="harshith")
    st.cue_on, st.period, st.jitter, st.port = 1.5, 5.0, 0.4, "COM7"
    cfg = st.resolve()
    assert cfg["cue_on"] == 1.5 and cfg["port"] == "COM7"
    started = 1_700_000_000.0
    plan = recorder.make_plan(cfg["subject"], cfg["classes"], cfg["reps"],
                              cfg["period"], cfg["jitter"], 7, started,
                              port=cfg["port"], cue_on=cfg["cue_on"])
    assert plan.cue_on_s == 1.5 and plan.period_s == 5.0
    assert plan.jitter_s == 0.4 and plan.port == "COM7"
    csv_path, sidecar_path = recorder.paths_for(tmp_path, plan.subject, started)
    sc = recorder.Sidecar(sidecar_path, plan, csv_path)
    sc.write()
    disk = json.loads(Path(sidecar_path).read_text())
    assert disk["cue_on_s"] == 1.5 and disk["cue_period_s"] == 5.0
    keys = list(disk.keys())
    assert keys.index("cue_on_s") == keys.index("cue_period_s") + 1   # right beside it
