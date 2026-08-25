"""Cued EMG recording for the OpenBCI Cyton via BrainFlow.

Replaces `cyton_marker_logger.py` for every future session. It exists to fix
the four data-collection failures documented in `docs/DATA_AUDIT.md`:

* **zero-marker sessions** — four Harshith sessions recorded no markers at all
  and had to have their cue grid reconstructed from the EMG envelope. Here the
  marker is inserted by the same code that draws the cue, and a sidecar JSON is
  written next to the CSV so labels survive even if the marker channel fails
  again.
* **one-digit-per-session confound** — every digit was its own recording, so a
  classifier reaches 100 % from DC offsets alone. The default session now
  interleaves all ten classes.
* **unlogged restarts** — pause/resume/ignore are markers *and* sidecar
  entries, so the operator's interventions are in the record.
* **label-by-folder-name** — the label of every cue is written per trial.

Marker codes (`config.MARKER_CODES`, imported, never re-typed here):

    cue for class k (0-based, index into this session's class list)
                             -> CUE_BASE + k  == 1.0 .. n_classes
    PAUSE                    -> 90.0
    RESUME                   -> 91.0
    IGNORE                   -> 92.0

The legacy pipeline (`io_brainflow.read_brainflow_csv`) treats *any* nonzero
marker value as a cue onset, so **codes >= 90 must never be interpreted as
cues**. `marker_repair`/`dataset` are taught to read the sidecar and to filter
control codes in Task 12; until then, a session recorded here would hand four
spurious "cues" per pause/ignore to the old path. The sidecar is the source of
truth for labels; the marker channel remains the precise sample-accurate
anchor.

Sidecar layout — written to `<csv stem>.cues.json` beside the CSV, rewritten in
full after every cue so a crash loses at most the cue in flight:

    {"subject", "started_unix", "seed", "cue_period_s", "cue_on_s", "jitter_s",
     "classes", "cues": [{"sample", "label", "t_unix", "ignored", "reason"}],
     "pauses": [{"pause_sample", "resume_sample"}], "notes", ...}

`sample` is `BoardShim.get_board_data_count()` read immediately before
`insert_marker()`, i.e. the number of samples the board had delivered at that
moment. It is good to about one packet (~1 sample at 250 Hz) and is meant for
cross-checking and for salvaging sessions where markers fail — the marker
channel, not this field, is the anchor epoching uses. Note also that
`read_brainflow_csv` trims leading all-zero EMG rows, so CSV row indices can
sit a constant offset below these values; the end-of-session cross-check
reports that offset and the residual scatter around it.

Presentation (Task 14): the interactive session runs in a fullscreen tkinter
window (stdlib, no new dependency) — huge centred cue text for `config.CUE_ON_S`
seconds, then a fixation cross for the rest of the interval; a top progress bar,
a live per-channel contact monitor, and a pre-cue contact-gate screen that
warns on railed/flat channels but never blocks Start. Everything below the
display is unchanged: the same
`BoardIO`, marker codes, sidecar, cross-check, and cue loop that the headless
tests drive with `FakeBoard`/`ScriptedKeys`/`VirtualClock`. `--no-gui` falls
back to the in-place terminal UI (used on headless machines and in `--selftest`).

Usage:

    python scripts/recorder.py                 # interactive fullscreen GUI session
    python scripts/recorder.py --no-gui        # legacy in-place terminal UI
    python scripts/recorder.py --selftest      # 30 s FakeBoard run, no hardware
    python scripts/recorder.py --selftest --fast   # same on a virtual clock
    python scripts/recorder.py --selftest --gui    # preview the GUI on FakeBoard
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emg_pipeline import config as C
from emg_pipeline.io_brainflow import read_brainflow_csv

# ---- operator defaults ---------------------------------------------------
# config.py stays the single source of truth for *pipeline* constants (sample
# rate, cue period, class names, marker codes) and those are imported below.
# The values here are this program's interview defaults and UI timings: they
# describe how a session is run, not how the recording is interpreted, and
# nothing in emg_pipeline/ reads them.
DEFAULT_REPS      = 10        # repetitions per class
DEFAULT_JITTER_S  = 0.5       # inter-cue interval = period +/- U(-j, +j)
DEFAULT_PORT      = "COM5"    # serial port used when --port is not given
LEAD_IN_S         = 3.0       # quiet gap between "start" and the first cue
CONTACT_CHECK_S   = 5.0       # signal-quality window before cueing may begin
POLL_S            = 0.02      # keyboard / display poll interval
STD_REFRESH_S     = 2.0       # live per-channel std refresh
RAIL_MEAN_UV      = 100_000.0 # |channel mean| above this = railed electrode
NEAR_RAIL_MEAN_UV = 50_000.0  # ... above this = warn (Omar Three sat at 57 mV)
MAX_RUN           = 2         # no class may appear more than twice in a row
PLAN_ATTEMPTS     = 200       # random cue-list draws before the greedy fallback
RECORDER_VERSION  = 1

# Cue-timing validation bounds, shared by the GUI dialog and the terminal
# interview (see timing_errors) so the two entry paths enforce identical rules
# and cannot drift. Operator-UI limits, not pipeline constants: like the defaults
# above, nothing in emg_pipeline/ reads them. config.py still owns the *defaults*
# (C.CUE_ON_S, C.CUE_PERIOD_S); these only bound what the operator may dial them to.
CUE_ON_MIN_S         = 0.2   # the cue must stay on screen longer than this
MIN_REST_S           = 1.0   # rest floor: cue period must be >= cue_on + this
JITTER_REST_MARGIN_S = 0.5   # worst-case shortest interval still leaves this rest

# Second preset offered by the startup dialog (the first is C.CLASSES, digits).
# This is the 10-word vocabulary from docs/ELECTRODE_PLACEMENT.md -- an operator
# preset, NOT the pipeline's label set (that stays C.CLASSES in config). It sits
# here beside the other operator defaults because this task may touch only
# recorder.py / tests, and because nothing in emg_pipeline/ reads it.
WORD_SET = ["eat", "yes", "no", "stop", "help", "food", "pain", "left", "time", "wash"]
SETNAME_DIGITS, SETNAME_WORDS, SETNAME_CUSTOM = "digits", "words", "custom"

# ---- GUI presentation (fullscreen tkinter cueing) ------------------------
# Pure presentation, same category as the timings above: these size and colour
# the window and nothing in emg_pipeline/ or the recording reads them. The one
# cueing timing that IS part of the protocol -- how long the word stays up --
# defaults to config's C.CUE_ON_S and is a per-session parameter the operator can
# override in the startup dialog (carried on the plan as cue_on_s), never a
# constant here.
GUI_MIN_FONT_PX   = 48        # floor for the huge cue text (very small screens)
GUI_CUE_REF_CHARS = 5         # a 5-char cue should fill ~half the screen width
GUI_CHAR_FRAC     = 0.6       # bold glyph advance width as a fraction of font px
GUI_CROSS_FRAC    = 0.045     # fixation-cross half-length as a fraction of height
GUI_TOAST_S       = 1.8       # how long an [x]/pause/resume toast stays up
GUI_BAR_CAP_UV    = 50.0      # contact-gate bar reaches full width at this std
GUI_FLASH_S       = 0.6       # a hidden-but-failing gate bar flashes this long once un-hidden
HELP_AUTO_CLOSE_S = 5.0       # the H hotkey overlay self-closes so no cue is missed under it

# One-line hint shown at the bottom of every GUI screen, and the full legend the
# H/? overlay lists. Display only: none of these keys touch acquisition, the CSV,
# the sidecar, the contact-gate verdict, or the cue clock.
HINT_LINE = ("H help · P pause · R resume · X void ±2 · "
             "1-8 hide/show ch · 0 all · Esc quit")
HOTKEYS = [
    ("H  or  ?", "this help (cueing continues underneath; auto-closes in 5 s)"),
    ("P", "pause cueing (marker 90)"),
    ("R", "resume cueing (marker 91)"),
    ("X", "void the two cues either side of now (marker 92)"),
    ("1 - 8", "hide / show that channel's contact bar (display only)"),
    ("0", "show every channel again"),
    ("Q  or  Esc", "quit (press again to confirm)"),
]
GATE_HOTKEYS = [   # only meaningful on the pre-cue contact gate
    ("Start", "begin the session now -- always armed; if any channel is "
              "railed/flat the start is logged as an override"),
]

# ---- marker codes (from config; never hard-coded here) -------------------
CUE_BASE    = C.MARKER_CODES["CUE_BASE"]
PAUSE_CODE  = C.MARKER_CODES["PAUSE"]
RESUME_CODE = C.MARKER_CODES["RESUME"]
IGNORE_CODE = C.MARKER_CODES["IGNORE"]
CONTROL_CODES = (PAUSE_CODE, RESUME_CODE, IGNORE_CODE)


def cue_code(k: int) -> float:
    """Marker value for class index k (0-based within the session's classes)."""
    return float(CUE_BASE + k)


def is_cue_code(value: float, n_classes: int) -> bool:
    """True for cue markers, False for the >= 90 control codes and for 0."""
    return CUE_BASE - 0.5 <= float(value) < CUE_BASE + n_classes - 0.5


def class_from_code(value: float) -> int:
    """Inverse of cue_code()."""
    return int(round(float(value) - CUE_BASE))


# =========================================================================
# cue plan
# =========================================================================
def build_cue_list(classes, reps, rng, max_run=MAX_RUN):
    """`reps` of every class, shuffled, with no run of more than `max_run`.

    A single-class session cannot satisfy the run constraint (and reproduces
    the session confound); it is allowed, unconstrained, with a warning
    printed by the interview.
    """
    classes = list(classes)
    if reps < 1:
        raise ValueError("reps must be >= 1")
    if len(classes) == 1:
        return classes * reps
    for _ in range(PLAN_ATTEMPTS):
        seq = _draw(classes, reps, rng, max_run, greedy=False)
        if seq is not None:
            return seq
    # Weighted draws can paint themselves into a corner (only the just-used
    # class left). Always-take-the-commonest-eligible cannot, whenever any
    # valid arrangement exists at all.
    seq = _draw(classes, reps, rng, max_run, greedy=True)
    if seq is None:
        raise ValueError(f"no arrangement of {len(classes)} classes x {reps} "
                         f"reps avoids runs longer than {max_run}")
    return seq


def _draw(classes, reps, rng, max_run, greedy):
    left = {c: reps for c in classes}
    out = []
    for _ in range(reps * len(classes)):
        blocked = out[-1] if len(out) >= max_run and len(set(out[-max_run:])) == 1 else None
        pool = [c for c in classes if left[c] > 0 and c != blocked]
        if not pool:
            return None
        if greedy:
            best = max(left[c] for c in pool)
            pool = [c for c in pool if left[c] == best]
            pick = pool[int(rng.integers(len(pool)))]
        else:
            w = np.array([left[c] for c in pool], float)
            pick = pool[int(rng.choice(len(pool), p=w / w.sum()))]
        out.append(pick)
        left[pick] -= 1
    return out


def build_intervals(n_cues, period, jitter, rng):
    """Gap in seconds from cue i to cue i+1, for i in 0..n_cues-2.

    Jittered so the subject cannot learn to anticipate the cue and so the
    fixed-5-s-grid assumption `marker_repair` had to make is retired.
    """
    n = max(0, n_cues - 1)
    return [float(period + rng.uniform(-jitter, jitter)) for _ in range(n)]


@dataclass
class SessionPlan:
    subject: str
    classes: list
    reps: int
    period_s: float
    jitter_s: float
    cue_on_s: float
    seed: int
    started_unix: float
    cues: list = field(default_factory=list)       # class label per cue
    intervals: list = field(default_factory=list)  # gap after cue i
    csv_path: Path = None
    port: str = None

    @property
    def n_cues(self):
        return len(self.cues)

    @property
    def est_duration_s(self):
        return LEAD_IN_S + sum(self.intervals) + self.period_s

    def describe(self):
        m, s = divmod(int(round(self.est_duration_s)), 60)
        return (f"{len(self.classes)} classes x {self.reps} reps = "
                f"{self.n_cues} cues, ~{m:d} min {s:02d} s "
                f"(period {self.period_s:.4f} s +/- {self.jitter_s:.2f} s)")


def make_plan(subject, classes, reps, period, jitter, seed, started_unix,
              csv_path=None, port=None, cue_on=None):
    cue_on = C.CUE_ON_S if cue_on is None else cue_on
    rng = np.random.default_rng(seed)
    cues = build_cue_list(classes, reps, rng)
    intervals = build_intervals(len(cues), period, jitter, rng)
    return SessionPlan(subject=subject, classes=list(classes), reps=reps,
                       period_s=period, jitter_s=jitter, cue_on_s=cue_on,
                       seed=seed, started_unix=started_unix, cues=cues,
                       intervals=intervals, csv_path=csv_path, port=port)


# =========================================================================
# board I/O — every BrainFlow call the recorder makes lives in here
# =========================================================================
class BoardIO:
    """Thin wrapper over `BoardShim` so the session loop can be tested.

    brainflow is imported lazily: tests and `--selftest` run with FakeBoard on
    machines that have never seen a Cyton.

    Deliberately offers no `get_board_data()`: that call *drains* the ring
    buffer, which would make `get_board_data_count()` (our sidecar sample
    index) stop tracking total samples. `current_data()` peeks instead.
    """

    def __init__(self, serial_port, board_id=None):
        from brainflow.board_shim import BoardShim, BrainFlowInputParams, BoardIds
        BoardShim.enable_dev_board_logger()
        self._shim_cls = BoardShim
        self.board_id = int(BoardIds.CYTON_BOARD if board_id is None else board_id)
        params = BrainFlowInputParams()
        params.serial_port = serial_port
        self.serial_port = serial_port
        self.board = BoardShim(self.board_id, params)
        self.csv_path = None

    def prepare(self):
        self.board.prepare_session()

    def start(self, csv_path, num_samples=450000):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        # file:// streamer writes exactly the BrainFlow-RAW tab CSV that
        # io_brainflow.read_brainflow_csv reads.
        self.board.add_streamer(f"file://{self.csv_path}:w")
        # The ring buffer must outlast the session or get_board_data_count()
        # saturates and the sidecar sample indices freeze.
        self.board.start_stream(num_samples)

    def sample_count(self) -> int:
        return int(self.board.get_board_data_count())

    def insert_marker(self, code) -> None:
        self.board.insert_marker(float(code))

    def current_data(self, n) -> np.ndarray:
        return np.asarray(self.board.get_current_board_data(int(n)), dtype=float)

    def stop(self):
        self.board.stop_stream()

    def release(self):
        self.board.release_session()


class FakeBoard:
    """Hardware-free stand-in with BoardIO's surface.

    Samples advance off the injected clock, and `stop()` writes a
    BrainFlow-RAW CSV containing the markers that were inserted, so the
    end-of-session cross-check runs for real. Markers land on exactly the row
    `insert_marker` reported, which a real board only manages to within a
    packet.
    """

    def __init__(self, clock=time.monotonic, now=time.time, seed=0,
                 amplitude_uv=20.0, dc_uv=None, flat_channels=()):
        self.clock, self.now = clock, now
        self.rng = np.random.default_rng(seed)
        self.amplitude_uv = amplitude_uv
        self.dc_uv = (np.linspace(-4_000.0, 4_000.0, C.N_CH) if dc_uv is None
                      else np.asarray(dc_uv, float))
        self.flat_channels = tuple(flat_channels)
        self.markers = []            # (sample, code) in insertion order
        self.prepared = self.started = self.released = False
        self.csv_path = None
        self._t0 = self._unix0 = None
        self._n_at_stop = None

    # -- BoardIO surface ---------------------------------------------------
    def prepare(self):
        self.prepared = True

    def start(self, csv_path, num_samples=450000):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._t0, self._unix0 = self.clock(), self.now()
        self.started = True

    def sample_count(self) -> int:
        if not self.started:
            return 0
        return int((self.clock() - self._t0) * C.SR)

    def insert_marker(self, code) -> None:
        self.markers.append((self.sample_count(), float(code)))

    def current_data(self, n) -> np.ndarray:
        n = int(n)
        d = np.zeros((C.N_COLS, n))
        d[C.EMG_COLS] = self.rng.normal(0.0, self.amplitude_uv, (C.N_CH, n))
        d[C.EMG_COLS] += self.dc_uv[:, None]
        for ch in self.flat_channels:
            d[C.EMG_COLS[ch]] = self.dc_uv[ch]
        d[C.PKT_COL] = np.arange(n) % 256
        d[C.TS_COL] = self.now() - np.arange(n)[::-1] / C.SR
        return d

    def stop(self):
        self._n_at_stop = max(self.sample_count(), 1)
        self._write_csv()

    def release(self):
        self.released = True

    # -- test helpers ------------------------------------------------------
    def cue_markers(self, n_classes):
        return [(s, v) for s, v in self.markers if is_cue_code(v, n_classes)]

    def control_markers(self):
        return [(s, v) for s, v in self.markers if v in CONTROL_CODES]

    def _write_csv(self):
        n = self._n_at_stop
        d = np.zeros((n, C.N_COLS))
        d[:, C.PKT_COL] = np.arange(n) % 256
        d[:, C.EMG_COLS] = self.rng.normal(0.0, self.amplitude_uv, (n, C.N_CH))
        d[:, C.EMG_COLS] += self.dc_uv[None, :]
        for ch in self.flat_channels:
            d[:, C.EMG_COLS[ch]] = self.dc_uv[ch]
        d[:, C.TS_COL] = self._unix0 + np.arange(n) / C.SR
        used = set()
        for sample, code in self.markers:
            row = min(max(int(sample), 0), n - 1)
            while row in used and row + 1 < n:   # one marker per row
                row += 1
            used.add(row)
            d[row, C.MARK_COL] = code
        with open(self.csv_path, "w", newline="") as fh:
            np.savetxt(fh, d, delimiter="\t", fmt="%.6f")


def list_serial_ports():
    """Candidate serial ports, best effort, without adding a dependency."""
    try:                                    # pyserial, if the operator has it
        from serial.tools import list_ports
        return [p.device for p in list_ports.comports()]
    except Exception:
        pass
    if os.name == "nt":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DEVICEMAP\SERIALCOMM")
            out, i = [], 0
            while True:
                try:
                    out.append(winreg.EnumValue(key, i)[1])
                except OSError:
                    return sorted(out)
                i += 1
        except Exception:
            return []
    import glob
    out = []
    for pat in ("/dev/ttyUSB*", "/dev/ttyACM*", "/dev/cu.usbserial*"):
        out.extend(glob.glob(pat))
    return sorted(out)


# =========================================================================
# keyboard
# =========================================================================
class KeyReader:
    """Non-blocking single-key reader (msvcrt on Windows, termios elsewhere)."""

    def __init__(self):
        self._posix = None
        if os.name != "nt":
            try:
                import termios, tty
                self._fd = sys.stdin.fileno()
                self._old = termios.tcgetattr(self._fd)
                tty.setcbreak(self._fd)
                self._posix = (termios, tty)
            except Exception:
                self._posix = None

    def get(self):
        if os.name == "nt":
            import msvcrt
            if msvcrt.kbhit():
                ch = msvcrt.getch()
                try:
                    return ch.decode("ascii", "ignore").lower() or None
                except Exception:
                    return None
            return None
        if self._posix is None:
            return None
        import select
        if select.select([sys.stdin], [], [], 0)[0]:
            return sys.stdin.read(1).lower()
        return None

    def close(self):
        if self._posix is not None:
            termios = self._posix[0]
            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._old)


class ScriptedKeys:
    """Keys "pressed" on a schedule — used by the tests and by --selftest.

    `schedule` maps a completed cue index to [(key, delay_s), ...]; the key is
    delivered on the first poll at least `delay_s` after that cue fired, on the
    same clock the session uses.
    """

    def __init__(self, schedule, clock):
        self.schedule = {int(k): list(v) for k, v in schedule.items()}
        self.clock = clock
        self._armed = []             # (due_time, key)
        self.pressed = []

    def on_cue_done(self, index):
        t = self.clock()
        for key, delay in self.schedule.get(int(index), []):
            self._armed.append((t + float(delay), key))
        self._armed.sort()

    def get(self):
        now = self.clock()
        for i, (due, key) in enumerate(self._armed):
            if due <= now:
                self._armed.pop(i)
                self.pressed.append(key)
                return key
        return None

    def close(self):
        pass


# =========================================================================
# display
# =========================================================================
FONT = {
    "A": (".##.", "#..#", "####", "#..#", "#..#"),
    "B": ("###.", "#..#", "###.", "#..#", "###."),
    "C": (".###", "#...", "#...", "#...", ".###"),
    "D": ("###.", "#..#", "#..#", "#..#", "###."),
    "E": ("####", "#...", "###.", "#...", "####"),
    "F": ("####", "#...", "###.", "#...", "#..."),
    "G": (".###", "#...", "#.##", "#..#", ".###"),
    "H": ("#..#", "#..#", "####", "#..#", "#..#"),
    "I": ("###", ".#.", ".#.", ".#.", "###"),
    "J": ("..##", "...#", "...#", "#..#", ".##."),
    "K": ("#..#", "#.#.", "##..", "#.#.", "#..#"),
    "L": ("#...", "#...", "#...", "#...", "####"),
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#"),
    "O": (".##.", "#..#", "#..#", "#..#", ".##."),
    "P": ("###.", "#..#", "###.", "#...", "#..."),
    "Q": (".##.", "#..#", "#..#", "#.#.", ".#.#"),
    "R": ("###.", "#..#", "###.", "#.#.", "#..#"),
    "S": (".###", "#...", ".##.", "...#", "###."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#..#", "#..#", "#..#", "#..#", ".##."),
    "V": ("#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#.#.#", "##.##", "#...#"),
    "X": ("#...#", ".#.#.", "..#..", ".#.#.", "#...#"),
    "Y": ("#...#", ".#.#.", "..#..", "..#..", "..#.."),
    "Z": ("####", "...#", "..#.", ".#..", "####"),
    "0": (".##.", "#..#", "#..#", "#..#", ".##."),
    "1": (".#.", "##.", ".#.", ".#.", "###"),
    "2": ("###.", "...#", ".##.", "#...", "####"),
    "3": ("###.", "...#", ".##.", "...#", "###."),
    "4": ("#..#", "#..#", "####", "...#", "...#"),
    "5": ("####", "#...", "###.", "...#", "###."),
    "6": (".###", "#...", "###.", "#..#", ".##."),
    "7": ("####", "...#", "..#.", ".#..", ".#.."),
    "8": (".##.", "#..#", ".##.", "#..#", ".##."),
    "9": (".##.", "#..#", ".###", "...#", "###."),
    " ": ("..", "..", "..", "..", ".."),
}
_UNKNOWN = ("####", "#..#", "#..#", "#..#", "####")


def big_text(word, on="#", off=" "):
    """5-line block rendering of `word`, for reading across the room."""
    glyphs = [FONT.get(ch.upper(), _UNKNOWN) for ch in str(word)]
    rows = []
    for r in range(5):
        rows.append("  ".join(g[r] for g in glyphs)
                    .replace("#", on).replace(".", off))
    return rows


def fmt_hms(seconds):
    seconds = max(0, int(round(seconds)))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _enable_vt():
    """Turn on ANSI escape handling in legacy Windows consoles."""
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-11)
        mode = ctypes.c_uint32()
        if k.GetConsoleMode(h, ctypes.byref(mode)):
            k.SetConsoleMode(h, mode.value | 0x0004)
    except Exception:
        pass


def block_char(stream):
    """U+2588 if the terminal can encode it, '#' on a legacy code page."""
    try:
        "█".encode(getattr(stream, "encoding", None) or "ascii")
        return "█"
    except Exception:
        return "#"


class Display:
    """In-place terminal UI. Uses rich when installed, plain ANSI otherwise."""

    def __init__(self, stream=None, use_rich=True):
        self.stream = stream or sys.stdout
        self.on = block_char(self.stream)
        self.live = None
        self.rich = None
        if use_rich:
            try:
                from rich.console import Console
                from rich.live import Live
                from rich.text import Text
                self.rich = (Console, Live, Text)
            except Exception:
                self.rich = None
        _enable_vt()

    def start(self):
        if self.rich:
            Console, Live, _ = self.rich
            self.live = Live(console=Console(), refresh_per_second=8,
                             transient=False)
            self.live.__enter__()
        else:
            self.stream.write("\x1b[2J")

    def render(self, state):
        lines = []
        lines += big_text(state.get("word", ""), on=self.on)
        lines.append("")
        lines.append(state.get("status", ""))
        lines.append(state.get("progress", ""))
        lines.append(state.get("contact", ""))
        lines.append(state.get("keys", ""))
        for note in state.get("notes", []):
            lines.append(note)
        return lines

    def update(self, state):
        lines = self.render(state)
        if self.live is not None:
            _, _, Text = self.rich
            self.live.update(Text("\n".join(lines)))
            return
        self.stream.write("\x1b[H" + "".join(ln + "\x1b[K\n" for ln in lines) + "\x1b[J")
        self.stream.flush()

    def stop(self):
        if self.live is not None:
            self.live.__exit__(None, None, None)
            self.live = None
        else:
            self.stream.write("\n")
            self.stream.flush()

    def message(self, text):
        if self.live is not None:
            self.live.console.print(text)
        else:
            self.stream.write(text + "\n")
            self.stream.flush()


class NullDisplay(Display):
    """Silent display for tests."""

    def __init__(self):
        super().__init__(stream=None, use_rich=False)
        self.messages = []
        self.states = []

    def start(self):
        pass

    def update(self, state):
        self.states.append(dict(state))

    def stop(self):
        pass

    def message(self, text):
        self.messages.append(text)


# =========================================================================
# fullscreen GUI (tkinter, stdlib) — presentation only
# =========================================================================
# The GUI is a drop-in for Display: Session only ever calls start()/update()/
# stop()/message(), and run_session() additionally calls contact_gate() when the
# display offers one. It creates no board, marker, or sidecar state of its own.
# tkinter is imported lazily so importing this module (and the headless tests)
# never needs a display server.

def cue_font_px(screen_w, screen_h, ref_chars=GUI_CUE_REF_CHARS,
                char_frac=GUI_CHAR_FRAC):
    """Pixel font size for the huge cue text.

    Sized so a `ref_chars`-character cue fills about half the screen width
    (advance width ~= char_frac * font px for a bold sans), capped so the glyph
    still fits vertically, floored so tiny screens stay legible. Pure and
    display-free, so it is unit-tested without opening a window.
    """
    by_width = int((screen_w * 0.5) / max(1.0, ref_chars * char_frac))
    by_height = int(screen_h * 0.6)
    return max(GUI_MIN_FONT_PX, min(by_width, by_height))


def contact_problems(stds, means):
    """Flat/railed failures for the GUI gate — same rule as contact_check().

    Near-rail is only a warning there, so it is not a problem here either; a
    channel passes iff it is neither flat nor railed.
    """
    problems = []
    for ch in range(len(stds)):
        if stds[ch] < C.QC_FLAT_UV:
            problems.append(f"ch{ch + 1} flat: std {stds[ch]:.2f} uV < {C.QC_FLAT_UV}")
        elif abs(means[ch]) > RAIL_MEAN_UV:
            problems.append(f"ch{ch + 1} railed: DC {means[ch] / 1000:.0f} mV")
    return problems


def channel_passes(std, mean):
    """True when a single channel is neither flat nor railed."""
    return std >= C.QC_FLAT_UV and abs(mean) <= RAIL_MEAN_UV


def gate_ok(stds, means):
    """True iff every channel passes. No longer gates Start (the gate is
    warn-but-allow): it now decides whether clicking Start counts as an override
    and whether the red warning line shows. Pure and visibility-blind: hiding a
    bar (ChannelView) is display only and can never change this verdict, so a
    hidden failing channel is still counted, never silently excused."""
    return all(channel_passes(stds[ch], means[ch]) for ch in range(len(stds)))


def gate_click_outcome(stds, means):
    """Result of clicking the always-armed Start button: (proceed, overridden).

    Warn-but-allow: Start always proceeds. The click is logged as an override
    exactly when one or more channels are failing (railed/flat), i.e. whenever
    gate_ok() is False -- the same override flag the old "start anyway" button
    used to set. Pure, so it is unit-tested with no window."""
    return True, not gate_ok(stds, means)


def gate_warning_line(stds, means, have=True):
    """The red warning shown on the contact gate, or '' when every channel
    passes. Display only: it never changes whether Start proceeds. `have` is
    False before any data has flowed."""
    if not have:
        return "no data flowing yet — check the board connection"
    n_bad = sum(1 for ch in range(len(stds))
                if not channel_passes(stds[ch], means[ch]))
    if n_bad == 0:
        return ""
    return (f"{n_bad} channels railed/flat — data will be unusable "
            "on those channels")


def help_overlay_text(rows):
    """Body for the H/? overlay: a title, one line per (key, description) row,
    and the note that cueing keeps running underneath so the operator is not
    fooled into thinking the session paused."""
    body = "\n".join(f"{k:>13}   {d}" for k, d in rows)
    return ("HOTKEYS\n\n" + body +
            f"\n\n(any key closes · auto-closes in {int(HELP_AUTO_CLOSE_S)} s "
            "so no cue is missed)")


class ChannelView:
    """Display-only show/hide state for the per-channel contact bars.

    Keys '1'..'8' flip one channel's bar, '0' restores all. Nothing here feeds
    the gate's pass/fail logic (contact_problems / channel_passes / gate_ok) --
    a hidden channel is invisible, not excused. `reveal_blockers` un-hides (and
    briefly flashes) any hidden channel that is failing, so an invisible bar can
    never quietly block Start. Pure, so it is unit-tested with no window.
    """

    def __init__(self, n=C.N_CH):
        self.n = int(n)
        self.hidden = set()
        self.flash_until = {}          # channel -> clock time the flash ends

    def handle_key(self, key):
        """Consume '0'..'8'; return True iff `key` was a visibility key."""
        if key == "0":
            self.hidden.clear()
            return True
        if isinstance(key, str) and key in "12345678":
            ch = int(key) - 1
            if 0 <= ch < self.n:
                self.hidden.symmetric_difference_update({ch})   # flip membership
            return True
        return False

    def is_hidden(self, ch):
        return ch in self.hidden

    def unhide(self, ch, now=0.0, flash_s=0.0):
        """Force a channel visible and arm its flash."""
        self.hidden.discard(ch)
        if flash_s > 0.0:
            self.flash_until[ch] = now + flash_s

    def reveal_blockers(self, passes, now=0.0, flash_s=0.0):
        """Un-hide + flash every hidden channel that is failing (blocks Start).

        `passes[ch]` is that channel's gate verdict; passing hidden channels are
        left hidden. Returns the channels revealed, low index first.
        """
        revealed = []
        for ch in range(self.n):
            if ch in self.hidden and ch < len(passes) and not passes[ch]:
                self.unhide(ch, now, flash_s)
                revealed.append(ch)
        return revealed

    def is_flashing(self, ch, now):
        return self.flash_until.get(ch, 0.0) > now


class HelpOverlay:
    """The H / ? hotkey legend. Non-modal on purpose: opening it never pauses the
    cue loop, so it self-closes after `auto_close_s` to guarantee no cue is missed
    while it is up; any key also closes it. Pure state, unit-tested with no window.
    """

    def __init__(self, auto_close_s=HELP_AUTO_CLOSE_S):
        self.open = False
        self.auto_close_s = float(auto_close_s)
        self._close_at = None

    def toggle(self, now):
        if self.open:
            self.close()
        else:
            self.open = True
            self._close_at = now + self.auto_close_s

    def close(self):
        self.open = False
        self._close_at = None

    def on_key(self):
        """Any key while the overlay is up just closes it (and is swallowed).
        Returns True iff a key was consumed by closing."""
        if self.open:
            self.close()
            return True
        return False

    def tick(self, now):
        """Auto-close once the timer elapses; returns True while still open."""
        if self.open and self._close_at is not None and now >= self._close_at:
            self.close()
        return self.open


class GuiKeys:
    """Key source fed by tkinter key bindings; drains like KeyReader/ScriptedKeys.

    Bindings on the window push single chars in here; Session.run() pops them
    through get(). Having no on_cue_done() keeps Session's scripted-keys hook
    dormant, exactly like the real KeyReader.
    """

    def __init__(self):
        from collections import deque
        self._buf = deque()

    def push(self, key):
        if key:
            self._buf.append(str(key).lower())

    def get(self):
        return self._buf.popleft() if self._buf else None

    def close(self):
        pass


class TkDisplay:
    """Fullscreen tkinter cueing UI with Display's start/update/stop/message
    surface, plus contact_gate() for the pre-cue screen. Presentation only."""

    def __init__(self, keys=None, fullscreen=True, cursor_hide=True):
        import tkinter as tk
        from tkinter import font as tkfont
        self._tk = tk
        self.keys = keys if keys is not None else GuiKeys()
        self.cursor_hide = cursor_hide
        self._closed = False
        self._toast_until = 0.0
        self.root = tk.Tk()
        self.root.title("ProjectCIPHER recorder")
        self.root.configure(bg="black")
        if fullscreen:
            try:
                self.root.attributes("-fullscreen", True)
            except Exception:
                pass
        self.W = int(self.root.winfo_screenwidth())
        self.H = int(self.root.winfo_screenheight())
        self.canvas = tk.Canvas(self.root, bg="black", highlightthickness=0,
                                width=self.W, height=self.H)
        self.canvas.pack(fill="both", expand=True)
        px = cue_font_px(self.W, self.H)
        self.cue_font = tkfont.Font(family="Helvetica", size=-px, weight="bold")
        self.big_font = tkfont.Font(family="Helvetica",
                                    size=-max(GUI_MIN_FONT_PX, px // 3),
                                    weight="bold")
        self.small_font = tkfont.Font(family="Helvetica", size=-max(14, self.H // 55))
        self.mono_font = tkfont.Font(family="Courier", size=-max(12, self.H // 70))
        self._build_items()
        self._bind_keys()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.withdraw()

    # -- construction ------------------------------------------------------
    def _build_items(self):
        c, W, H = self.canvas, self.W, self.H
        m = int(H * 0.02)
        self.bar_x0, self.bar_x1 = m, W - m
        self.bar_y0, self.bar_y1 = m, m + int(H * 0.012)
        c.create_rectangle(self.bar_x0, self.bar_y0, self.bar_x1, self.bar_y1,
                           outline="#333", fill="#1a1a1a")
        self.i_bar_fg = c.create_rectangle(self.bar_x0, self.bar_y0, self.bar_x0,
                                           self.bar_y1, outline="", fill="#3aa76d")
        self.i_top = c.create_text(W // 2, self.bar_y1 + int(H * 0.02), text="",
                                   fill="#9a9a9a", font=self.small_font)
        self.cx, self.cy = W // 2, H // 2
        self.i_word = c.create_text(self.cx, self.cy, text="", fill="white",
                                    font=self.cue_font)
        cs = int(H * GUI_CROSS_FRAC)
        cw = max(2, H // 300)
        self.i_cross_h = c.create_line(self.cx - cs, self.cy, self.cx + cs, self.cy,
                                       fill="#666", width=cw)
        self.i_cross_v = c.create_line(self.cx, self.cy - cs, self.cx, self.cy + cs,
                                       fill="#666", width=cw)
        self.i_bottom = c.create_text(W // 2, int(H * 0.90), text="",
                                      fill="#7a7a7a", font=self.mono_font)
        self.i_toast = c.create_text(W // 2, int(H * 0.72), text="",
                                     fill="#ffd24d", font=self.small_font)
        # per-channel contact strip (keys 1-8 hide/show a bar; 0 shows all). Each
        # slot is (bg rect, fill rect, number label, x, baseline, height, width).
        self.strip = []
        sh = int(H * 0.055)
        sw = int(W * 0.6 / C.N_CH)
        sx0 = (W - sw * C.N_CH) // 2
        sy = int(H * 0.86)
        for ch in range(C.N_CH):
            x = sx0 + ch * sw
            bg = c.create_rectangle(x + 3, sy - sh, x + sw - 3, sy,
                                    outline="#333", fill="#141414")
            fg = c.create_rectangle(x + 3, sy, x + sw - 3, sy, outline="",
                                    fill="#3aa76d")
            lab = c.create_text(x + sw // 2, sy + int(H * 0.022), text=str(ch + 1),
                                fill="#9a9a9a", font=self.small_font)
            self.strip.append((bg, fg, lab, x, sy, sh, sw))
        # persistent one-line hotkey hint, on every screen
        self.i_hint = c.create_text(W // 2, int(H * 0.965), text=HINT_LINE,
                                    fill="#7a7a7a", font=self.mono_font)
        # translucent H/? overlay (stipple fakes alpha on a plain canvas)
        self.i_help_bg = c.create_rectangle(0, 0, W, H, fill="#000000",
                                            stipple="gray50", outline="")
        self.i_help_txt = c.create_text(W // 2, H // 2, justify="center",
                                        fill="#eaeaea", font=self.mono_font,
                                        text=help_overlay_text(HOTKEYS))
        for it in (self.i_cross_h, self.i_cross_v, self.i_toast,
                   self.i_help_bg, self.i_help_txt):
            self._hide(it)

    def _bind_keys(self):
        for k in ("p", "r", "x", "q", "y", "h"):
            self.root.bind(f"<KeyPress-{k}>", lambda e, kk=k: self.keys.push(kk))
            self.root.bind(f"<KeyPress-{k.upper()}>", lambda e, kk=k: self.keys.push(kk))
        # 1-8 hide/show a channel, 0 shows all (display only); ? is help too.
        for d in "012345678":
            self.root.bind(f"<KeyPress-{d}>", lambda e, kk=d: self.keys.push(kk))
        self.root.bind("<KeyPress-question>", lambda e: self.keys.push("?"))
        # Escape is the clean [q] path: first press asks to confirm, second quits.
        self.root.bind("<Escape>", lambda e: self.keys.push("q"))
        self.root.focus_set()

    # -- small helpers -----------------------------------------------------
    def _show(self, item):
        self.canvas.itemconfigure(item, state="normal")

    def _hide(self, item):
        self.canvas.itemconfigure(item, state="hidden")

    def _pump(self):
        try:
            self.root.update_idletasks()
            self.root.update()
        except Exception:
            self._closed = True

    def _on_close(self):
        self._closed = True
        self.keys.push("q")

    def _reveal(self, cursor):
        self.root.deiconify()
        self.root.lift()
        try:
            self.root.focus_force()
            self.root.configure(cursor=cursor)
        except Exception:
            pass

    # -- Display surface ---------------------------------------------------
    def start(self):
        self._reveal("none" if self.cursor_hide else "")
        self._pump()

    def update(self, state):
        c = self.canvas
        frac = max(0.0, min(1.0, float(state.get("frac", 0.0) or 0.0)))
        c.coords(self.i_bar_fg, self.bar_x0, self.bar_y0,
                 self.bar_x0 + int((self.bar_x1 - self.bar_x0) * frac), self.bar_y1)
        c.itemconfigure(self.i_top,
                        text=f"{100 * frac:4.1f}%   {state.get('done', 0)}/"
                             f"{state.get('total', 0)} cues   "
                             f"elapsed {fmt_hms(state.get('elapsed_s', 0))}   "
                             f"remaining {fmt_hms(state.get('eta_s', 0))}")
        mode = state.get("mode", "READY")
        if state.get("confirm_quit"):
            self._center("Quit?  q / Esc again to confirm", "#ff6", self.big_font)
        elif mode == "PAUSED":
            self._center("PAUSED", "#ffb84d", self.cue_font)
        elif mode == "CUE":
            self._center(str(state.get("word", "")), "white", self.cue_font)
        elif mode == "READY":
            self._center("READY", "#8fdc8f", self.big_font)
        else:  # REST — hide the word, show the fixation cross
            self._hide(self.i_word)
            self._show(self.i_cross_h)
            self._show(self.i_cross_v)
        stds = state.get("stds")
        hidden = set(state.get("hidden") or [])
        for ch, (bg, fg, lab, x, sy, sh, sw) in enumerate(self.strip):
            self._show(bg)
            self._show(lab)
            if ch in hidden:
                # collapse to a thin gray stub that still shows the number, so the
                # operator sees the channel exists and can bring it back with 1-8.
                c.coords(bg, x + 3, sy - max(3, sh // 10), x + sw - 3, sy)
                c.itemconfigure(bg, fill="#2a2a2a", outline="#333")
                c.itemconfigure(lab, fill="#666")
                self._hide(fg)
            else:
                c.coords(bg, x + 3, sy - sh, x + sw - 3, sy)
                c.itemconfigure(bg, fill="#141414", outline="#333")
                c.itemconfigure(lab, fill="#9a9a9a")
                s = stds[ch] if stds else 0.0
                frac = min(1.0, s / GUI_BAR_CAP_UV) if stds else 0.0
                c.coords(fg, x + 3, sy - int(sh * frac), x + sw - 3, sy)
                self._show(fg)
        if stds:
            txt = "   ".join((f"ch{i + 1} --" if i in hidden
                              else f"ch{i + 1}:{stds[i]:5.1f}")
                             for i in range(len(stds)))
        else:
            txt = "contact: (no data yet)"
        c.itemconfigure(self.i_bottom, text=txt)
        self._show(self.i_hint)
        if state.get("help_open"):
            self._show(self.i_help_bg)
            self._show(self.i_help_txt)
        else:
            self._hide(self.i_help_bg)
            self._hide(self.i_help_txt)
        if time.monotonic() > self._toast_until:
            self._hide(self.i_toast)
        self._pump()

    def _center(self, text, fill, font):
        self._hide(self.i_cross_h)
        self._hide(self.i_cross_v)
        self.canvas.itemconfigure(self.i_word, text=text, fill=fill, font=font)
        self._show(self.i_word)

    def message(self, text):
        self.canvas.itemconfigure(self.i_toast, text=text)
        self._show(self.i_toast)
        self._toast_until = time.monotonic() + GUI_TOAST_S
        self._pump()

    def stop(self):
        # Soft: the cue loop is over, but the window stays up so the caller can
        # show the end screen. Real teardown is close().
        self._pump()

    def close(self):
        try:
            self.root.destroy()
        except Exception:
            pass
        self._closed = True

    def end_screen(self, outdir, csv_path, sidecar_path, ok, warn=None,
                   sleep=time.sleep):
        """Final screen: the output path, prominent. Blocks until a key/click."""
        c, W, H = self.canvas, self.W, self.H
        self._reveal("")                         # cursor back for reading/closing
        for it in (self.i_word, self.i_cross_h, self.i_cross_v, self.i_bottom):
            self._hide(it)
        for (bg, fg, lab, x, sy, sh, sw) in self.strip:   # the live monitor is done
            for it in (bg, fg, lab):
                self._hide(it)
        self._show(self.i_hint)                  # keep the one-line hint present
        title = "Session saved" if ok else "Session complete - CROSS-CHECK FAILED"
        c.create_text(W // 2, int(H * 0.22), text=title,
                      fill=("#8fdc8f" if ok else "#ff6"), font=self.big_font)
        lines = [("saved to", "#9a9a9a", self.small_font),
                 (str(outdir), "#ffffff", self.mono_font),
                 (f"csv:     {Path(csv_path).name}", "#9a9a9a", self.mono_font),
                 (f"sidecar: {Path(sidecar_path).name}", "#9a9a9a", self.mono_font)]
        if warn:
            lines.append(("WARNING: " + warn, "#ffb84d", self.small_font))
        lines.append(("press any key or click to close", "#666", self.small_font))
        y = int(H * 0.40)
        for i, (text, fill, fnt) in enumerate(lines):
            c.create_text(W // 2, y + i * int(H * 0.055), text=text, fill=fill,
                          font=fnt, width=int(W * 0.92))
        self._pump()
        done = {"v": False}
        self.root.bind("<Key>", lambda e: done.__setitem__("v", True))
        self.root.bind("<Button>", lambda e: done.__setitem__("v", True))
        while not self._closed and not done["v"]:
            self._pump()
            sleep(POLL_S)

    # -- pre-cue contact gate ---------------------------------------------
    def contact_gate(self, board, sleep=time.sleep, out=print,
                     seconds=CONTACT_CHECK_S):
        """Live per-channel bars; Start is always armed (warn-but-allow).

        Failing channels show red bars and a warning line but never block Start.
        Returns (proceed, overridden, problems). `proceed` is False only if the
        operator closed the window; `overridden` is True when Start was clicked
        while one or more channels were still failing, which run_session logs
        into the sidecar notes.
        """
        tk = self._tk
        c, W, H = self.canvas, self.W, self.H
        self._reveal("")                         # cursor visible: there are buttons
        gview = ChannelView()                    # display-only 1-8 / 0 hide-show
        gov = HelpOverlay()                       # display-only H / ? legend
        for (bg, fg, lab, x, sy, sh, sw) in self.strip:   # the session strip is not
            for it in (bg, fg, lab):                       # this screen's monitor
                self._hide(it)
        flags = {"start": False, "ok": False}

        def _start():
            flags["start"] = True            # always armed: warn-but-allow

        items = [
            c.create_text(W // 2, int(H * 0.10), text="Electrode contact check",
                          fill="white", font=self.big_font),
            c.create_text(W // 2, int(H * 0.16), fill="#9a9a9a", font=self.small_font,
                          text="railed/flat channels are flagged but do not block "
                               "Start -- fix them if you can, then Start"),
        ]
        i_warn = c.create_text(W // 2, int(H * 0.215), fill="#ff6666",
                               font=self.small_font, text="")
        items.append(i_warn)
        top, rowh = int(H * 0.26), int(H * 0.058)
        barx, barw = int(W * 0.30), int(W * 0.46)
        rows = []
        for ch in range(C.N_CH):
            y = top + ch * rowh
            lbl = c.create_text(barx - int(W * 0.015), y, text=f"ch{ch + 1}",
                                anchor="e", fill="#cccccc", font=self.small_font)
            bg = c.create_rectangle(barx, y - rowh * 0.30, barx + barw,
                                    y + rowh * 0.30, outline="#444", fill="#111")
            fg = c.create_rectangle(barx, y - rowh * 0.30, barx,
                                    y + rowh * 0.30, outline="", fill="#a33")
            val = c.create_text(barx + barw + int(W * 0.02), y, anchor="w",
                                text="", fill="#cccccc", font=self.small_font)
            items += [lbl, bg, fg, val]
            rows.append((lbl, bg, fg, val, y, rowh))
        btn_start = tk.Button(self.root, text="Start", width=18,
                              command=_start, font=self.small_font)
        items.append(c.create_window(int(W * 0.50), int(H * 0.88), window=btn_start))

        # the gate shares the persistent one-line hint and has its own H overlay,
        # which additionally lists the gate's Start/override keys. Display only.
        self._show(self.i_hint)
        gov_bg = c.create_rectangle(0, 0, W, H, fill="#000000", stipple="gray50",
                                    outline="")
        gov_txt = c.create_text(W // 2, H // 2, justify="center", fill="#eaeaea",
                                font=self.mono_font,
                                text=help_overlay_text(HOTKEYS + GATE_HOTKEYS))
        self._hide(gov_bg)
        self._hide(gov_txt)
        items += [gov_bg, gov_txt]

        n_win = int(seconds * C.SR)
        proceed = overridden = False
        problems = []
        while not self._closed:
            # display-only keys: H/? legend, 1-8 / 0 hide-show. The overlay
            # swallows the next key while up; none of this touches the verdict.
            while True:
                key = self.keys.get()
                if not key:
                    break
                if gov.on_key():
                    continue
                if key in ("h", "?"):
                    gov.toggle(time.monotonic())
                else:
                    gview.handle_key(key)
            try:
                d = np.asarray(board.current_data(n_win), dtype=float)
            except Exception:
                d = np.zeros((C.N_COLS, 0))
            have = bool(d.size)
            if have:
                emg = d[C.EMG_COLS]
                stds, means = emg.std(axis=1), emg.mean(axis=1)
            else:
                stds = means = np.zeros(C.N_CH)
            problems = contact_problems(stds, means) if have else ["no data flowing"]
            flags["ok"] = have and not problems
            passes = [bool(have and channel_passes(stds[ch], means[ch]))
                      for ch in range(C.N_CH)]
            # a hidden channel that is failing would be an invisible warning:
            # un-hide it and flash it so the operator can see which channels
            # are railed/flat (they no longer block Start, only warn).
            now_m = time.monotonic()
            if not flags["ok"]:
                gview.reveal_blockers(passes, now_m, GUI_FLASH_S)
            c.itemconfigure(i_warn, text=gate_warning_line(stds, means, have))
            for ch, (lbl, bg, fg, val, y, rh) in enumerate(rows):
                if gview.is_hidden(ch) and not gview.is_flashing(ch, now_m):
                    # thin gray stub: collapsed but still visibly present
                    c.coords(bg, barx, y - rh * 0.06, barx + int(W * 0.03),
                             y + rh * 0.06)
                    c.itemconfigure(bg, fill="#222", outline="#333")
                    c.itemconfigure(lbl, fill="#666")
                    self._hide(fg)
                    self._hide(val)
                    continue
                self._show(fg)
                self._show(val)
                c.itemconfigure(lbl, fill="#cccccc")
                c.coords(bg, barx, y - rh * 0.30, barx + barw, y + rh * 0.30)
                c.itemconfigure(bg, fill="#111", outline="#444")
                frac = min(1.0, stds[ch] / GUI_BAR_CAP_UV) if have else 0.0
                c.coords(fg, barx, y - rh * 0.30, barx + barw * frac, y + rh * 0.30)
                flash = gview.is_flashing(ch, now_m)
                c.itemconfigure(fg, fill=("#ffd24d" if flash
                                          else "#3aa76d" if passes[ch] else "#a33"))
                c.itemconfigure(val, text=(f"{stds[ch]:6.1f} uV   {means[ch] / 1000:+5.1f} mV"
                                           if have else "no data"))
            if gov.tick(time.monotonic()):
                self._show(gov_bg)
                self._show(gov_txt)
            else:
                self._hide(gov_bg)
                self._hide(gov_txt)
            self._pump()
            if flags["start"]:
                # Start is always armed; a click while any channel is failing is
                # the logged override (same flag the old "start anyway" set).
                proceed, overridden = gate_click_outcome(stds, means)
                break
            sleep(POLL_S)

        try:
            btn_start.destroy()
        except Exception:
            pass
        for it in items:
            try:
                c.delete(it)
            except Exception:
                pass
        if self.cursor_hide:
            try:
                self.root.configure(cursor="none")
            except Exception:
                pass
        if self._closed:
            return False, False, problems
        return proceed, overridden, problems


# =========================================================================
# sidecar
# =========================================================================
class Sidecar:
    """The labels' source of truth. Rewritten in full after every event."""

    def __init__(self, path, plan, csv_path, notes=""):
        self.path = Path(path)
        self.plan = plan
        self.data = {
            "subject":       plan.subject,
            "started_unix":  float(plan.started_unix),
            "seed":          int(plan.seed),
            "cue_period_s":  float(plan.period_s),
            "cue_on_s":      float(plan.cue_on_s),
            "jitter_s":      float(plan.jitter_s),
            "classes":       list(plan.classes),
            "cues":          [],
            "pauses":        [],
            "notes":         notes,
            # -- beyond the Task 12 spec, for provenance and crash recovery --
            "recorder_version": RECORDER_VERSION,
            "csv":              Path(csv_path).name,
            "sample_rate":      C.SR,
            "marker_codes":     dict(C.MARKER_CODES),
            "reps":             plan.reps,
            "planned_cues":     list(plan.cues),
            "planned_intervals_s": [round(x, 6) for x in plan.intervals],
            "pending_ignored":  [],
            "partial":          True,
            "port":             plan.port,
        }

    # -- events ------------------------------------------------------------
    def add_cue(self, sample, label, t_unix, ignored=False, reason=None):
        self.data["cues"].append({"sample": int(sample), "label": str(label),
                                  "t_unix": float(t_unix),
                                  "ignored": bool(ignored),
                                  "reason": reason})
        self.write()

    def mark_ignored(self, index, reason):
        if 0 <= index < len(self.data["cues"]):
            cue = self.data["cues"][index]
            cue["ignored"] = True
            cue["reason"] = reason if cue["reason"] is None else cue["reason"]
            return True
        return False

    def add_pause(self, sample):
        self.data["pauses"].append({"pause_sample": int(sample),
                                    "resume_sample": None})
        self.write()

    def add_resume(self, sample):
        if self.data["pauses"] and self.data["pauses"][-1]["resume_sample"] is None:
            self.data["pauses"][-1]["resume_sample"] = int(sample)
        else:
            self.data["pauses"].append({"pause_sample": None,
                                        "resume_sample": int(sample)})
        self.write()

    def note(self, text):
        self.data["notes"] = (self.data["notes"] + "; " if self.data["notes"] else "") + text
        self.write()

    def write(self):
        # write-then-rename so a crash mid-write cannot truncate the labels
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(self.data, indent=2))
        os.replace(tmp, self.path)


SIDECAR_KEYS = ("subject", "started_unix", "seed", "cue_period_s", "jitter_s",
                "classes", "cues", "pauses", "notes")
SIDECAR_CUE_KEYS = ("sample", "label", "t_unix", "ignored", "reason")
SIDECAR_PAUSE_KEYS = ("pause_sample", "resume_sample")


def validate_sidecar(data, spec_keys=SIDECAR_KEYS):
    """Return the list of Task-12-spec violations (empty == valid)."""
    bad = [f"missing key {k!r}" for k in spec_keys if k not in data]
    for i, cue in enumerate(data.get("cues", [])):
        bad += [f"cue {i}: missing {k!r}" for k in SIDECAR_CUE_KEYS if k not in cue]
        if "sample" in cue and not isinstance(cue["sample"], int):
            bad.append(f"cue {i}: sample is {type(cue['sample']).__name__}, want int")
        if "label" in cue and cue["label"] not in data.get("classes", []):
            bad.append(f"cue {i}: label {cue.get('label')!r} not in classes")
    for i, p in enumerate(data.get("pauses", [])):
        bad += [f"pause {i}: missing {k!r}" for k in SIDECAR_PAUSE_KEYS if k not in p]
    return bad


# =========================================================================
# session
# =========================================================================
class Session:
    """The cue loop. Every clock, key and board call is injectable."""

    def __init__(self, plan, board, sidecar, display=None, keys=None,
                 clock=time.monotonic, sleep=time.sleep, now=time.time):
        self.plan = plan
        self.board = board
        self.sidecar = sidecar
        self.display = display if display is not None else NullDisplay()
        self.keys = keys if keys is not None else ScriptedKeys({}, clock)
        self.clock, self.sleep, self.now = clock, sleep, now
        self.paused = False
        self.quit = False
        self.confirm_quit = False
        self.issued = 0                 # cues fired so far
        self.pending_ignore = set()     # future cue indices to void
        self.ignore_reasons = {}        # cue index -> reason
        self.first_cue_t = None
        self.last_cue_t = None          # clock() when the last cue text appeared
        self.pause_total = 0.0
        self._pause_started = None
        self._stds = None
        self._stds_t = None
        self.log = []
        self.channel_view = ChannelView()   # display-only bottom-monitor hide/show
        self.overlay = HelpOverlay()        # display-only H/? hotkey legend

    # -- helpers -----------------------------------------------------------
    def _mark(self, code):
        """Sample index first, then the marker: they are one packet apart."""
        sample = self.board.sample_count()
        self.board.insert_marker(code)
        return sample

    def _interval_before(self, index):
        if index <= 0 or not self.plan.intervals:
            return self.plan.period_s
        return self.plan.intervals[min(index - 1, len(self.plan.intervals) - 1)]

    def _eta_s(self, next_due):
        remaining = self.plan.n_cues - self.issued
        if remaining <= 0:
            return 0.0
        if self.issued >= 2 and self.first_cue_t is not None:
            # measured, so pauses and any drift are already in the number
            mean_gap = (self.clock() - self.first_cue_t) / (self.issued - 1)
        else:
            mean_gap = self.plan.period_s
        return max(0.0, next_due - self.clock()) + mean_gap * (remaining - 1)

    def _refresh_stds(self):
        t = self.clock()
        if self._stds_t is not None and t - self._stds_t < STD_REFRESH_S:
            return
        try:
            d = self.board.current_data(int(STD_REFRESH_S * C.SR))
            if d.size:
                self._stds = np.asarray(d)[C.EMG_COLS].std(axis=1)
        except Exception:
            self._stds = None
        self._stds_t = t

    def _state(self, next_due):
        done, total = self.issued, self.plan.n_cues
        frac = done / total if total else 1.0
        bar = "#" * int(round(20 * frac)) + "-" * (20 - int(round(20 * frac)))
        now = self.clock()
        # The word appears WITH its marker, never before it (showing the next cue
        # early would let the subject articulate ahead of the anchor timestamp),
        # and it clears after C.CUE_ON_S so the rest window shows only a cross.
        if done == 0:
            mode, word = "READY", "READY"
        elif self.paused:
            mode, word = "PAUSED", "PAUSED"
        elif self.last_cue_t is not None and (now - self.last_cue_t) < self.plan.cue_on_s:
            mode, word = "CUE", self.plan.cues[done - 1]
        else:
            mode, word = "REST", ""
        if self.paused:
            status = "*** PAUSED ***   [r] resume"
        elif self.confirm_quit:
            status = "quit? press [q] again to confirm, any other key to continue"
        else:
            status = f"next cue in {max(0.0, next_due - now):4.1f} s"
        elapsed = 0.0 if self.first_cue_t is None else now - self.first_cue_t
        eta = self._eta_s(next_due)
        std = ("  ".join(f"{s:6.1f}" for s in self._stds)
               if self._stds is not None else "(no data)")
        return {
            "word": word,
            "mode": mode,
            "paused": self.paused,
            "confirm_quit": self.confirm_quit,
            "status": status,
            "progress": (f"[{bar}] {100 * frac:5.1f}%   {done}/{total} cues   "
                         f"elapsed {fmt_hms(elapsed)}   eta {fmt_hms(eta)}"),
            # raw values so a GUI can draw its own bar / bottom monitor
            "done": done, "total": total, "frac": frac,
            "elapsed_s": elapsed, "eta_s": eta,
            "stds": None if self._stds is None else [float(s) for s in self._stds],
            "contact": f"ch std uV:  {std}",
            "keys": "[p] pause   [r] resume   [x] ignore   [q] quit",
            "notes": self.log[-3:],
            # display-only extras a GUI draws: which bars are hidden, whether the
            # hotkey overlay is up, and the persistent one-line hint.
            "hidden": sorted(self.channel_view.hidden),
            "help_open": self.overlay.open,
            "hint": HINT_LINE,
        }

    # -- key handling ------------------------------------------------------
    def _handle_key(self, key):
        # Display-only keys first, and none of them touch the cue clock, the
        # markers, or the sidecar. While the help overlay is up the next key just
        # closes it; 1-8 / 0 hide or show a contact bar; H/? opens the legend.
        if self.overlay.on_key():
            return
        if key in ("h", "?"):
            self.overlay.toggle(self.clock())
            return
        if self.channel_view.handle_key(key):
            return
        if self.confirm_quit:
            self.confirm_quit = False
            if key in ("q", "y"):
                self.quit = True
                self._note("QUIT: session ended by operator (partial)")
            else:
                self._note("quit cancelled")
            return
        if key == "p" and not self.paused:
            sample = self._mark(PAUSE_CODE)
            self.paused = True
            self._pause_started = self.clock()
            self.sidecar.add_pause(sample)
            self._note(f"PAUSE at sample {sample}")
        elif key == "r" and self.paused:
            sample = self._mark(RESUME_CODE)
            self.paused = False
            if self._pause_started is not None:
                self.pause_total += self.clock() - self._pause_started
                self._pause_started = None
            self.sidecar.add_resume(sample)
            self._note(f"RESUME at sample {sample}")
        elif key == "x":
            self._ignore()
        elif key == "q":
            self.confirm_quit = True

    def _ignore(self):
        """Void the 2 completed cues either side of the press, and the next 2.

        Pressed after cue i completed: i-1, i (already recorded) and i+1, i+2
        (marked when they fire). Repeated presses union their ranges.
        """
        sample = self._mark(IGNORE_CODE)
        last = self.issued - 1
        reason = f"operator ignore after cue {last} (sample {sample})"
        voided = []
        for idx in (last - 1, last, last + 1, last + 2):
            if not 0 <= idx < self.plan.n_cues:
                continue
            voided.append(idx)
            self.ignore_reasons.setdefault(idx, reason)
            if idx <= last:
                self.sidecar.mark_ignored(idx, reason)
            else:
                self.pending_ignore.add(idx)
        self.sidecar.data["pending_ignored"] = sorted(self.pending_ignore)
        self.sidecar.write()
        self._note("IGNORE: voided cues " + (", ".join(map(str, voided)) or "(none)"))
        return voided

    def _note(self, text):
        self.log.append(text)
        self.display.message(text)

    # -- main loop ---------------------------------------------------------
    def run(self):
        self.display.start()
        next_due = self.clock() + LEAD_IN_S
        try:
            while self.issued < self.plan.n_cues and not self.quit:
                while not self.quit:
                    key = self.keys.get()
                    if key:
                        self._handle_key(key)
                        if self.paused:
                            next_due = None
                        elif next_due is None:
                            # one full interval of settling after a resume
                            next_due = self.clock() + self._interval_before(self.issued)
                    self._refresh_stds()
                    self.overlay.tick(self.clock())   # help overlay self-closes
                    self.display.update(self._state(next_due if next_due is not None
                                                    else self.clock()))
                    if next_due is not None and self.clock() >= next_due:
                        break
                    self.sleep(POLL_S if next_due is None
                               else max(0.0, min(POLL_S, next_due - self.clock())))
                if self.quit:
                    break
                i = self.issued
                ignored = i in self.pending_ignore
                sample = self._mark(cue_code(self.plan.classes.index(self.plan.cues[i])))
                t_unix = self.now()
                self.sidecar.add_cue(sample, self.plan.cues[i], t_unix,
                                     ignored=ignored,
                                     reason=self.ignore_reasons.get(i))
                self.pending_ignore.discard(i)
                self.sidecar.data["pending_ignored"] = sorted(self.pending_ignore)
                self.issued += 1
                self.last_cue_t = self.clock()          # word is now on screen
                if self.first_cue_t is None:
                    self.first_cue_t = self.last_cue_t
                next_due = self.clock() + self._interval_before(self.issued)
                if hasattr(self.keys, "on_cue_done"):
                    self.keys.on_cue_done(i)
        finally:
            self.display.stop()
            if self.paused:
                self.sidecar.note("session ended while paused")
        self.sidecar.data["partial"] = self.issued < self.plan.n_cues
        self.sidecar.write()
        return self.issued


# =========================================================================
# contact / flow check
# =========================================================================
def contact_check(board, sleep=time.sleep, seconds=CONTACT_CHECK_S, out=print):
    """Refuse to cue until data flows and no channel is flat or railed."""
    c0 = board.sample_count()
    sleep(seconds)
    c1 = board.sample_count()
    n = int(seconds * C.SR)
    d = np.asarray(board.current_data(n), dtype=float)
    problems = []
    if c1 <= c0:
        problems.append(f"no data flowing: sample count stuck at {c1}")
    elif c1 - c0 < 0.5 * n:
        problems.append(f"stream too slow: {c1 - c0} samples in {seconds:.0f}s "
                        f"(expected ~{n})")
    stds = means = np.zeros(C.N_CH)
    if d.size:
        emg = d[C.EMG_COLS]
        stds, means = emg.std(axis=1), emg.mean(axis=1)
    out(f"  samples in {seconds:.0f}s: {c1 - c0} (expected ~{n})")
    out(f"  {'ch':>3} {'std uV':>10} {'mean mV':>10}   verdict")
    for ch in range(C.N_CH):
        verdict = "ok"
        if stds[ch] < C.QC_FLAT_UV:
            verdict = "FLAT (no contact)"
            problems.append(f"ch{ch + 1} flat: std {stds[ch]:.2f} uV < {C.QC_FLAT_UV}")
        elif abs(means[ch]) > RAIL_MEAN_UV:
            verdict = "RAILED"
            problems.append(f"ch{ch + 1} railed: DC {means[ch] / 1000:.0f} mV")
        elif abs(means[ch]) > NEAR_RAIL_MEAN_UV:
            verdict = "near rail (warn)"
        out(f"  {ch + 1:>3} {stds[ch]:10.2f} {means[ch] / 1000:10.1f}   {verdict}")
    return (not problems), problems, stds


# =========================================================================
# end-of-session cross-check
# =========================================================================
def marker_column(path):
    """Nonzero (row index, code) pairs straight out of the written CSV."""
    df = pd.read_csv(path, sep="\t", header=None, comment="%", skip_blank_lines=True)
    d = df.dropna(how="all").values
    m = d[:, C.MARK_COL]
    idx = np.flatnonzero(m != 0)
    return idx, m[idx]


def cross_check(csv_path, sidecar_data, out=print):
    """Reload the finished CSV and confirm it agrees with the sidecar.

    PASS requires the number *and order* of cue-range markers in the CSV to
    match the cues the sidecar says were issued. min_seconds=0 because a
    partial or self-test session is legitimately short; the fragment guard is
    for the analysis path, not for a file we just wrote.
    """
    n_classes = len(sidecar_data["classes"])
    ok, lines = True, []
    try:
        rec = read_brainflow_csv(csv_path, min_seconds=0.0)
    except Exception as e:
        out(f"CROSS-CHECK FAIL: io_brainflow rejected the CSV: {e}")
        return False
    idx, codes = marker_column(csv_path)
    cue_rows = [(i, v) for i, v in zip(idx, codes) if is_cue_code(v, n_classes)]
    ctrl = [(i, v) for i, v in zip(idx, codes) if float(v) in CONTROL_CODES]
    issued = sidecar_data["cues"]

    lines.append(f"  file          {Path(csv_path).name}  "
                 f"{rec.duration_s:.1f}s  {rec.n} samples  "
                 f"{rec.packet_drops} packet drops")
    lines.append(f"  cue markers   CSV {len(cue_rows)}  sidecar {len(issued)}")
    if len(cue_rows) != len(issued):
        ok = False
        lines.append("  ^^ MISMATCH: marker channel and sidecar disagree")

    csv_labels = [sidecar_data["classes"][class_from_code(v)]
                  if 0 <= class_from_code(v) < n_classes else "?"
                  for _, v in cue_rows]
    side_labels = [c["label"] for c in issued]
    if csv_labels != side_labels:
        ok = False
        first = next((k for k in range(min(len(csv_labels), len(side_labels)))
                      if csv_labels[k] != side_labels[k]), min(len(csv_labels), len(side_labels)))
        lines.append(f"  ^^ MISMATCH: labels differ from cue {first}")
    else:
        lines.append("  labels        identical in both, in order")

    if cue_rows and len(cue_rows) == len(issued):
        resid = np.array([r for r, _ in cue_rows]) - np.array([c["sample"] for c in issued])
        off = float(np.median(resid))
        scatter = float(np.max(np.abs(resid - off))) if resid.size else 0.0
        lines.append(f"  sample anchor CSV row - sidecar sample: median {off:+.0f}, "
                     f"max deviation {scatter:.0f} samples "
                     f"({'marker lands after the count was read' if off else 'exact'})")
        if scatter > 3:
            lines.append("  ^^ WARN: markers wander from the reported samples "
                         "(> 1 packet); labels still come from the sidecar")
    if ctrl:
        names = {PAUSE_CODE: "PAUSE", RESUME_CODE: "RESUME", IGNORE_CODE: "IGNORE"}
        counts = {n: sum(1 for _, v in ctrl if names.get(float(v)) == n) for n in names.values()}
        lines.append(f"  control       {counts} (never cues; codes >= 90)")
    n_ign = sum(1 for c in issued if c["ignored"])
    lines.append(f"  ignored cues  {n_ign} of {len(issued)}")
    if rec.packet_drops:
        lines.append(f"  ^^ WARN: {rec.packet_drops} packet drops in this recording")

    for ln in lines:
        out(ln)
    out(f"CROSS-CHECK {'PASS' if ok else 'FAIL'}")
    if not ok:
        out("  *** RE-RECORD THIS SESSION. The label record is not trustworthy: "
            "the marker channel and the sidecar do not agree. ***")
    return ok


# =========================================================================
# interview
# =========================================================================
def ask(prompt, default=None, cast=str, valid=None, input_fn=input):
    while True:
        shown = f"{prompt} [{default}]: " if default is not None else f"{prompt}: "
        raw = input_fn(shown).strip()
        if not raw:
            if default is None:
                print("  required."); continue
            return default if not isinstance(default, str) else cast(default)
        try:
            val = cast(raw)
        except Exception as e:
            print(f"  not valid: {e}"); continue
        if valid and not valid(val):
            print("  out of range."); continue
        return val


def interview(args, input_fn=input, out=print):
    """Collect the session parameters; returns a dict, no side effects."""
    subject = args.subject or ask("Subject name", None, str, input_fn=input_fn)
    while not subject.strip():
        subject = ask("Subject name", None, str, input_fn=input_fn)
    subject = subject.strip()

    default_classes = args.classes or ",".join(C.CLASSES)
    raw = ask("Words/classes to record (comma-separated)", default_classes,
              str, input_fn=input_fn)
    classes = [w.strip() for w in raw.split(",") if w.strip()]
    if not classes:
        raise SystemExit("no classes given")
    if len(classes) != len(set(classes)):
        raise SystemExit(f"duplicate class in {classes}")
    if len(classes) == 1:
        out("")
        out("  " + "!" * 68)
        out("  !!  WARNING: single-class session. This is exactly the recording")
        out("  !!  pattern that produced the confound in docs/DATA_AUDIT.md:")
        out("  !!  with one digit per session a classifier reaches 100 % from")
        out("  !!  electrode DC offsets alone and learns nothing about speech.")
        out("  !!  Record interleaved classes unless you have a specific reason.")
        out("  " + "!" * 68)
        out("")

    reps   = ask("Repetitions per class", args.reps or DEFAULT_REPS, int,
                 lambda v: v > 0, input_fn=input_fn)
    # cue-on comes before period/jitter because their bounds depend on it; the
    # rules are exactly timing_errors()'s, so the terminal and GUI paths validate
    # identically and cannot drift.
    cue_on = ask("Cue on-screen seconds",
                 C.CUE_ON_S if getattr(args, "cue_on", None) is None else args.cue_on,
                 float, lambda v: v > CUE_ON_MIN_S, input_fn=input_fn)
    period = ask("Cue period seconds", args.period or C.CUE_PERIOD_S, float,
                 lambda v: v >= cue_on + MIN_REST_S, input_fn=input_fn)
    jitter = ask("Inter-cue jitter +/- seconds",
                 DEFAULT_JITTER_S if args.jitter is None else args.jitter,
                 float, lambda v: 0 <= v <= period - cue_on - JITTER_REST_MARGIN_S,
                 input_fn=input_fn)

    port = args.port
    if port is None:
        found = list_serial_ports()
        out(f"  serial ports found: {', '.join(found) if found else '(none)'}")
        port = ask("Serial port", DEFAULT_PORT, str, input_fn=input_fn)

    # Output directory is built automatically (make_session_dir), never prompted.
    return dict(subject=subject, classes=classes, reps=reps, cue_on=cue_on,
                period=period, jitter=jitter, port=port,
                setname=setname_for(classes))


def confirm_start(plan, outdir, input_fn=input, out=print):
    out("")
    out("=" * 72)
    out(f"  subject     {plan.subject}")
    out(f"  classes     {', '.join(plan.classes)}")
    out(f"  plan        {plan.describe()}")
    out(f"  seed        {plan.seed}  (session start time)")
    out(f"  port        {plan.port}")
    out(f"  output      {outdir}")
    out(f"  markers     cue = {CUE_BASE:.0f}+k, pause {PAUSE_CODE:.0f}, "
        f"resume {RESUME_CODE:.0f}, ignore {IGNORE_CODE:.0f}")
    out("=" * 72)
    out("  first 8 cues: " + " ".join(plan.cues[:8]) + (" ..." if plan.n_cues > 8 else ""))
    out("")
    return input_fn('  type "start" to begin (anything else aborts): ').strip().lower() == "start"


# =========================================================================
# startup dialog (GUI) + automatic session paths
# =========================================================================
def parse_classes(text):
    """Comma-separated text -> list of non-empty class names."""
    return [w.strip() for w in str(text).split(",") if w.strip()]


def wordset_preset(wordset):
    """Comma-joined default class text for a radio choice ('digits' | 'words')."""
    return ",".join(C.CLASSES if wordset == "digits" else WORD_SET)


def setname_for(classes):
    """Folder tag for a class list: the two presets keep their names, any edit
    is 'custom' (so labels never silently depend on which preset was touched)."""
    classes = list(classes)
    if classes == list(C.CLASSES):
        return SETNAME_DIGITS
    if classes == WORD_SET:
        return SETNAME_WORDS
    return SETNAME_CUSTOM


def rest_range(cue_on, period, jitter):
    """(min, max) seconds of rest between the cue clearing and the next cue: the
    inter-cue interval (period +/- jitter) minus the on-screen time. This is the
    number the operator actually reasons about, so the dialog shows it live."""
    return period - jitter - cue_on, period + jitter - cue_on


def rest_range_str(cue_on, period, jitter):
    """'rest: lo-hi s' for the dialog's live readout."""
    lo, hi = rest_range(cue_on, period, jitter)
    return f"rest: {lo:.1f}-{hi:.1f} s"


def timing_errors(cue_on, period, jitter):
    """Reasons the three cue timings are invalid ([] == valid). A None field
    (blank or unparseable in the dialog) counts as invalid. Shared by DialogState
    and the terminal interview so the two paths validate identically:

        cue_on > CUE_ON_MIN_S
        period >= cue_on + MIN_REST_S                    (>= 1 s rest nominally)
        0 <= jitter <= period - cue_on - JITTER_REST_MARGIN_S
                                    (shortest interval still leaves >= 0.5 s rest)

    Checked in order, so a later bound (which depends on the earlier fields) is
    only reported once the fields it needs are themselves valid."""
    if cue_on is None or cue_on <= CUE_ON_MIN_S:
        return [f"cue on-screen time must be > {CUE_ON_MIN_S:g} s"]
    if period is None or period < cue_on + MIN_REST_S:
        return [f"cue period must be >= {cue_on + MIN_REST_S:g} s "
                f"(cue-on + {MIN_REST_S:g} s of rest)"]
    hi = period - cue_on - JITTER_REST_MARGIN_S
    if jitter is None or jitter < 0 or jitter > hi:
        return [f"jitter must be between 0 and {max(0.0, hi):g} s "
                "(so the shortest interval still leaves rest)"]
    return []


class DialogState:
    """Headless model of the startup dialog.

    Holds every field the tk dialog shows -- subject, the word-set radio +
    editable class box, reps, and (in the Advanced section) cue on-screen time,
    cue period, jitter and serial port -- derives the class list / setname and
    the live rest range, and decides whether OK may proceed. The tk dialog is a
    thin shell over this, so all validation is unit-tested with no display
    server. Every parameter the terminal interview collects has a field here (the
    drift guard asserts the two paths cover the same set), so no default is
    reachable from one path but hidden in the other -- the bug that let --port
    reach the terminal interview but never the GUI.
    """

    def __init__(self, subject="", wordset="digits", reps=DEFAULT_REPS,
                 cue_on=None, period=None, jitter=None, port=None):
        self.subject = subject
        self.wordset = wordset
        self.words = wordset_preset(wordset)
        self.reps = reps
        # config owns the defaults; the dialog only overrides them per session.
        self.cue_on = C.CUE_ON_S if cue_on is None else cue_on
        self.period = C.CUE_PERIOD_S if period is None else period
        self.jitter = DEFAULT_JITTER_S if jitter is None else jitter
        self.port = DEFAULT_PORT if port is None else port

    def choose(self, wordset):
        """Radio selection: refill the editable box from that preset."""
        self.wordset = wordset
        self.words = wordset_preset(wordset)

    def classes(self):
        return parse_classes(self.words)

    def setname(self):
        return setname_for(self.classes())

    def rest_hint(self):
        """Live 'rest: lo-hi s' readout, or 'rest: --' while a timing is blank."""
        if None in (self.cue_on, self.period, self.jitter):
            return "rest: --"
        return rest_range_str(self.cue_on, self.period, self.jitter)

    def errors(self):
        """Every reason OK is disabled ([] == valid); the dialog shows errors[0]
        as its red hint. Covers subject, class list, serial port and the cue
        timings (via timing_errors, shared with the terminal interview)."""
        errs = []
        if not self.subject.strip():
            errs.append("enter a subject name")
        cls = self.classes()
        if not cls:
            errs.append("enter at least one class")
        elif len(cls) != len(set(cls)):
            errs.append(f"duplicate class in {cls}")
        if not str(self.port).strip():
            errs.append("serial port must not be empty")
        errs += timing_errors(self.cue_on, self.period, self.jitter)
        return errs

    def can_proceed(self):
        return not self.errors()

    def resolve(self):
        """cfg dict (subject, classes, reps, cue_on, period, jitter, port,
        setname), or ValueError with the first reason. Same keys the terminal
        interview returns, so the two paths cannot drift."""
        errs = self.errors()
        if errs:
            raise ValueError(errs[0])
        return dict(subject=self.subject.strip(), classes=self.classes(),
                    reps=int(self.reps), cue_on=float(self.cue_on),
                    period=float(self.period), jitter=float(self.jitter),
                    port=str(self.port).strip(), setname=self.setname())


def gui_interview(args, root=None):
    """Startup dialog shown before the fullscreen session.

    Top section (unchanged): subject, word-set radios + editable class box, reps.
    A collapsed 'Advanced' section -- the toggle button expands it -- exposes every
    remaining session parameter, each pre-filled with its current default (or the
    matching --cue-on/--period/--jitter/--port flag): cue on-screen time, cue
    period, jitter, and serial port. So everything the terminal interview can set,
    the dialog can set too -- no more silent defaults the operator can't reach.
    OK is live-validated against DialogState and stays disabled with a red reason
    while any field is invalid; the derived rest range updates as the timings
    change. Returns a cfg dict (subject, classes, reps, cue_on, period, jitter,
    port, setname) or None if cancelled.
    """
    import tkinter as tk
    owns = root is None
    root = root or tk.Tk()
    root.title("ProjectCIPHER - new session")
    try:
        root.configure(bg="#111")
    except Exception:
        pass
    st = DialogState(subject=(args.subject or ""), reps=(args.reps or DEFAULT_REPS),
                     cue_on=getattr(args, "cue_on", None), period=args.period,
                     jitter=args.jitter, port=args.port)
    if args.classes:                      # --classes seeds the editable box
        st.words = args.classes
    _, warn = data_root_or_fallback()
    result = {"cfg": None}

    lab = dict(bg="#111", fg="#dddddd")
    subject_var = tk.StringVar(value=st.subject)
    wordset_var = tk.StringVar(value=st.wordset)
    words_var = tk.StringVar(value=st.words)
    reps_var = tk.StringVar(value=str(st.reps))
    cue_on_var = tk.StringVar(value=f"{st.cue_on:g}")
    period_var = tk.StringVar(value=f"{st.period:g}")
    jitter_var = tk.StringVar(value=f"{st.jitter:g}")
    port_var = tk.StringVar(value=str(st.port))
    rest_var = tk.StringVar(value=st.rest_hint())
    err_var = tk.StringVar(value="")

    # -- top section (unchanged fields) --
    tk.Label(root, text="Subject name", **lab).grid(row=0, column=0, sticky="w",
                                                    padx=10, pady=(12, 2))
    e_sub = tk.Entry(root, textvariable=subject_var, width=34)
    e_sub.grid(row=0, column=1, sticky="w", padx=10, pady=(12, 2))
    tk.Label(root, text="Word set", **lab).grid(row=1, column=0, sticky="nw",
                                                padx=10, pady=2)
    radios = tk.Frame(root, bg="#111")
    radios.grid(row=1, column=1, sticky="w")
    for value, text in (("digits", "Digits 0-9"),
                        ("words", "Words: " + ",".join(WORD_SET))):
        tk.Radiobutton(radios, text=text, value=value, variable=wordset_var,
                       bg="#111", fg="#dddddd", selectcolor="#333",
                       activebackground="#111", activeforeground="#fff",
                       command=lambda: _on_radio()).pack(anchor="w")
    tk.Label(root, text="(edit to customise)", **lab).grid(row=2, column=0,
                                                           sticky="w", padx=10)
    tk.Entry(root, textvariable=words_var, width=52).grid(row=2, column=1,
                                                          sticky="w", padx=10, pady=2)
    tk.Label(root, text="Reps / class", **lab).grid(row=3, column=0, sticky="w",
                                                    padx=10, pady=2)
    tk.Spinbox(root, from_=1, to=99, width=6, textvariable=reps_var).grid(
        row=3, column=1, sticky="w", padx=10, pady=2)

    # -- Advanced section: collapsed by default; every field the terminal
    # interview offers beyond the top section lives here, pre-filled with its
    # default so the operator can reach it (the COM3/port gap). --
    adv_btn = tk.Button(root, width=34, command=lambda: _toggle_adv())
    adv_btn.grid(row=4, column=0, columnspan=2, sticky="w", padx=10, pady=(8, 2))
    adv = tk.Frame(root, bg="#111")
    adv.grid(row=5, column=0, columnspan=2, sticky="w")
    for i, (text, var) in enumerate((("Cue on-screen time (s)", cue_on_var),
                                     ("Cue period (s)", period_var),
                                     ("Jitter +/- (s)", jitter_var),
                                     ("Serial port", port_var))):
        tk.Label(adv, text=text, **lab).grid(row=i, column=0, sticky="w",
                                             padx=10, pady=2)
        tk.Entry(adv, textvariable=var, width=16).grid(row=i, column=1, sticky="w",
                                                       padx=10, pady=2)

    # the derived rest range stays visible even while Advanced is collapsed --
    # it is the number the operator actually cares about.
    tk.Label(root, textvariable=rest_var, bg="#111", fg="#8fdc8f").grid(
        row=6, column=0, columnspan=2, sticky="w", padx=10)
    tk.Label(root, textvariable=err_var, bg="#111", fg="#ff6666", wraplength=470,
             justify="left").grid(row=7, column=0, columnspan=2, sticky="w", padx=10)
    if warn:
        tk.Label(root, text="WARNING: " + warn, bg="#111", fg="#ffb84d",
                 wraplength=470, justify="left").grid(row=8, column=0, columnspan=2,
                                                      sticky="w", padx=10, pady=(2, 4))
    btns = tk.Frame(root, bg="#111")
    btns.grid(row=9, column=0, columnspan=2, pady=10)
    ok_btn = tk.Button(btns, text="OK - start", width=14, command=lambda: _on_ok())
    ok_btn.pack(side="left", padx=6)
    tk.Button(btns, text="Cancel", width=10, command=lambda: _on_cancel()).pack(
        side="left", padx=6)

    def _num(var):
        try:
            return float(var.get())
        except Exception:
            return None                   # blank/garbage -> invalid (timing_errors)

    def _sync():
        st.subject = subject_var.get()
        st.words = words_var.get()
        st.port = port_var.get()
        try:
            st.reps = max(1, int(float(reps_var.get())))
        except Exception:
            st.reps = DEFAULT_REPS
        st.cue_on = _num(cue_on_var)
        st.period = _num(period_var)
        st.jitter = _num(jitter_var)

    def _refresh(*_):
        _sync()
        errs = st.errors()
        ok_btn.configure(state=("normal" if not errs else "disabled"))
        err_var.set("" if not errs else errs[0])
        rest_var.set(st.rest_hint())

    def _toggle_adv():
        if adv.winfo_manager():            # currently shown -> collapse
            adv.grid_remove()
            adv_btn.configure(text="> Advanced  (cue timing, jitter, port)")
        else:
            adv.grid()
            adv_btn.configure(text="v Advanced  (hide)")

    def _on_radio():
        st.choose(wordset_var.get())
        words_var.set(st.words)           # refill box; the trace re-runs _refresh
        _refresh()

    def _on_ok():
        _sync()
        try:
            result["cfg"] = st.resolve()  # already carries cue_on/period/jitter/port
        except ValueError as e:
            err_var.set(str(e))
            return
        root.quit()

    def _on_cancel():
        result["cfg"] = None
        root.quit()

    for v in (subject_var, words_var, reps_var, cue_on_var, period_var,
              jitter_var, port_var):
        v.trace_add("write", _refresh)
    root.protocol("WM_DELETE_WINDOW", _on_cancel)
    adv.grid_remove()                     # start collapsed
    adv_btn.configure(text="> Advanced  (cue timing, jitter, port)")
    e_sub.focus_set()
    _refresh()
    root.mainloop()
    if owns:
        try:
            root.destroy()
        except Exception:
            pass
    return result["cfg"]


# Sessions default to the project's own data/ folder. This file is
# scripts/recorder.py, so parents[1] is the repo root; the default is therefore
# <repo>/data no matter what the current working directory is. CIPHER_DATA still
# overrides it for operators who keep their recordings somewhere else.
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = REPO_ROOT / "data"


def data_root_or_fallback():
    """(root, warn): where sessions are written. CIPHER_DATA wins if set;
    otherwise sessions land in the project's own data/ folder (DEFAULT_DATA_ROOT)
    -- a stable, intentional default, so warn is None either way."""
    root = os.environ.get("CIPHER_DATA")
    if root:
        return Path(root), None
    return DEFAULT_DATA_ROOT, None


def make_session_dir(subject, setname, started_unix, data_root=None):
    """Build and create the session directory, never prompted:

        <root>/<subject>_interleaved/<YYYY-MM-DD>/<setname>_<HHMM>/

    A '_2', '_3' ... suffix is added if another session already started this
    minute, so two sessions never collide. Returns (outdir, warn); warn is an
    optional message for callers to surface (currently always None -- the
    default data root needs no warning).
    """
    warn = None
    if data_root is None:
        data_root, warn = data_root_or_fallback()
    dt = datetime.fromtimestamp(started_unix)
    parent = Path(data_root) / f"{subject}_interleaved" / dt.strftime("%Y-%m-%d")
    base = f"{setname}_{dt.strftime('%H%M')}"
    outdir, i = parent / base, 2
    while outdir.exists():
        outdir = parent / f"{base}_{i}"
        i += 1
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir, warn


# =========================================================================
# virtual clock (tests and --selftest --fast)
# =========================================================================
class VirtualClock:
    """Monotonic clock whose only way forward is sleep(); makes tests instant."""

    MIN_TICK = 1e-3

    def __init__(self, t0=1000.0, unix0=1.7e9):
        self.t = float(t0)
        self.unix0 = float(unix0)

    def __call__(self):
        return self.t

    def sleep(self, seconds):
        self.t += max(float(seconds), self.MIN_TICK)

    def now(self):
        return self.unix0 + (self.t - 1000.0)


# =========================================================================
# entry points
# =========================================================================
def paths_for(outdir, subject, started_unix):
    stamp = datetime.fromtimestamp(started_unix).strftime("%Y-%m-%d_%H%M%S")
    csv = Path(outdir) / f"{subject}_{stamp}.csv"
    return csv, csv.with_suffix(".cues.json")


def run_session(plan, board, csv_path, sidecar_path, display, keys,
                clock=time.monotonic, sleep=time.sleep, now=time.time,
                out=print, check_contact=True, notes=""):
    """Prepare -> stream -> contact check -> cue loop -> cross-check."""
    board.prepare()
    board.start(csv_path,
                num_samples=max(450000, int(plan.est_duration_s * C.SR * 1.5)))
    sidecar = Sidecar(sidecar_path, plan, csv_path, notes=notes)
    sidecar.write()
    ok = True
    try:
        if check_contact:
            # A GUI display runs the gate as an interactive screen; anything
            # else (terminal, NullDisplay in the tests) uses the text gate. Same
            # flat/railed rule either way.
            gate = getattr(display, "contact_gate", None)
            if gate is not None:
                proceed, overridden, problems = gate(board, sleep=sleep, out=out)
                if not proceed:
                    sidecar.note("aborted at contact gate (operator closed the window)")
                    return None, False
                if overridden:
                    sidecar.note("contact gate OVERRIDDEN by operator (start anyway)"
                                 + ("; flagged: " + "; ".join(problems)
                                    if problems else ""))
            else:
                out("\nsignal check (5 s) - per-channel std is a crude contact proxy:")
                ok, problems, _ = contact_check(board, sleep=sleep, out=out)
                if not ok:
                    out("\nCONTACT CHECK FAILED:")
                    for p in problems:
                        out(f"  - {p}")
                    out("Refusing to cue. Fix the electrodes and run again.")
                    sidecar.note("aborted: contact check failed")
                    return None, False
                out("  contact check PASSED\n")
        session = Session(plan, board, sidecar, display=display, keys=keys,
                          clock=clock, sleep=sleep, now=now)
        issued = session.run()
    finally:
        board.stop()
        board.release()
    out("")
    out(f"session finished: {issued}/{plan.n_cues} cues issued"
        + ("  (PARTIAL - operator quit early)" if issued < plan.n_cues else ""))
    n_ign = sum(1 for c in sidecar.data["cues"] if c["ignored"])
    out(f"  ignored cues: {n_ign}   pauses: {len(sidecar.data['pauses'])}")
    out(f"  csv:     {csv_path}")
    out(f"  sidecar: {sidecar_path}")
    bad = validate_sidecar(sidecar.data)
    if bad:
        out("  SIDECAR INVALID: " + "; ".join(bad))
    out("")
    passed = cross_check(csv_path, sidecar.data, out=out)
    return sidecar, (passed and not bad)


def selftest(args, out=print):
    """30 s FakeBoard session: 6 cues, one pause, one ignore, cross-check."""
    outdir = Path(args.outdir) if args.outdir else \
        Path(tempfile.mkdtemp(prefix="recorder_selftest_"))
    gui = getattr(args, "gui", False)
    if args.fast and not gui:
        vc = VirtualClock(unix0=time.time())
        clock, sleep, now = vc, vc.sleep, vc.now
    else:
        # --gui is an interactive human preview, so it needs a real clock.
        clock, sleep, now = time.monotonic, time.sleep, time.time
    started = now()
    seed = int(started)
    # 3 classes x 2 reps is the 30 s default; --classes/--reps make it as long
    # as a real session, which is how you rehearse a protocol without a Cyton.
    classes = ([w.strip() for w in args.classes.split(",") if w.strip()]
               if args.classes else ["Zero", "One", "Two"])
    reps   = args.reps or 2
    period = args.period or C.CUE_PERIOD_S
    jitter = DEFAULT_JITTER_S if args.jitter is None else args.jitter
    cue_on = getattr(args, "cue_on", None)
    if gui:
        # A full preview runs the real startup dialog first (Advanced section,
        # live validation + rest range), so every parameter it now exposes is
        # exercised without a Cyton; its values then drive the FakeBoard run.
        try:
            cfg = gui_interview(args)
        except Exception as e:
            out(f"  startup dialog unavailable ({e}); using selftest defaults.")
        else:
            if cfg is None:
                out("cancelled at the startup dialog.")
                return 1
            classes, reps = cfg["classes"], cfg["reps"]
            cue_on, period, jitter = cfg["cue_on"], cfg["period"], cfg["jitter"]
    plan = make_plan("selftest", classes, reps, period, jitter,
                     seed, started, port="FakeBoard", cue_on=cue_on)
    csv_path, sidecar_path = paths_for(outdir, plan.subject, started)
    plan.csv_path = csv_path
    board = FakeBoard(clock=clock, now=now, seed=seed)
    out(f"--selftest: FakeBoard, {plan.describe()}")
    out(f"  clock: {'real time (interactive GUI)' if gui else 'virtual' if args.fast else 'real time (~35 s)'}")
    out(f"  output dir: {outdir}")
    if gui:
        try:
            display = TkDisplay()
            keys = display.keys       # human drives it: click Start, press p/r/x/Esc
        except Exception as e:
            out(f"  GUI unavailable ({e}); falling back to terminal display.")
            gui = False
    if not gui:
        # after cue 1: pause, resume 3 s later.  after cue 3: ignore.
        keys = ScriptedKeys({1: [("p", 0.2), ("r", 3.0)], 3: [("x", 0.2)]}, clock)
        display = NullDisplay() if args.quiet else Display(use_rich=not args.no_rich)
    try:
        sidecar, ok = run_session(plan, board, csv_path, sidecar_path, display, keys,
                                 clock=clock, sleep=sleep, now=now, out=out,
                                 notes="scripts/recorder.py --selftest (FakeBoard)")
        if gui and sidecar is not None:
            display.end_screen(outdir, csv_path, sidecar_path, ok)
    finally:
        if gui:
            try:
                display.close()
            except Exception:
                pass
    if sidecar is None:
        return 1
    voided = [c["label"] for c in sidecar.data["cues"] if c["ignored"]]
    if not gui:
        out(f"  keys pressed: {keys.pressed}   ignored cue labels: {voided}")
    else:
        out(f"  ignored cue labels: {voided}")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true",
                    help="run a FakeBoard session end to end; no hardware")
    ap.add_argument("--fast", action="store_true",
                    help="--selftest on a virtual clock (instant)")
    ap.add_argument("--quiet", action="store_true", help="no live UI")
    ap.add_argument("--no-rich", action="store_true", help="force plain ANSI UI")
    ap.add_argument("--gui", action="store_true",
                    help="preview the fullscreen GUI on FakeBoard (with --selftest)")
    ap.add_argument("--no-gui", action="store_true",
                    help="use the legacy in-place terminal UI instead of the GUI")
    ap.add_argument("--subject", default=None)
    ap.add_argument("--classes", default=None, help="comma-separated")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--period", type=float, default=None)
    ap.add_argument("--jitter", type=float, default=None)
    ap.add_argument("--cue-on", type=float, default=None, dest="cue_on",
                    help=f"seconds the cue word stays on screen (default {C.CUE_ON_S}); "
                         "pre-fills the dialog and the terminal interview")
    ap.add_argument("--port", default=None,
                    help=f"serial port (default {DEFAULT_PORT}); "
                         "overrides the GUI and terminal defaults")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--notes", default="", help="free text stored in the sidecar")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest(args)

    # --- collect session parameters ---
    # GUI is the default: a small tk dialog. --no-gui (or a headless machine, or
    # a dialog failure) falls back to the terminal interview.
    use_gui = not args.no_gui
    cfg = None
    if use_gui:
        try:
            cfg = gui_interview(args)
        except Exception as e:
            print(f"GUI dialog unavailable ({e}); falling back to the terminal interview.")
            use_gui = False
    if not use_gui:
        cfg = interview(args)
    if cfg is None:
        print("cancelled.")
        return 1
    print(f"serial port: {cfg['port']}")

    started = time.time()
    seed = int(started)
    setname = cfg.get("setname") or setname_for(cfg["classes"])

    # --- output directory: built automatically, never prompted ---
    if args.outdir:
        outdir = Path(args.outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        warn = None
    else:
        outdir, warn = make_session_dir(cfg["subject"], setname, started)
    notes = args.notes
    if warn:
        print("WARNING: " + warn)
        notes = (notes + "; " if notes else "") + warn

    plan = make_plan(cfg["subject"], cfg["classes"], cfg["reps"], cfg["period"],
                     cfg["jitter"], seed, started, port=cfg["port"],
                     cue_on=cfg["cue_on"])
    csv_path, sidecar_path = paths_for(outdir, plan.subject, started)
    plan.csv_path = csv_path

    # --- build the UI (the contact-gate Start replaces confirm_start in GUI) ---
    display = keys = None
    if use_gui:
        try:
            display = TkDisplay()
            keys = display.keys
        except Exception as e:
            print(f"GUI unavailable ({e}); falling back to the terminal UI.")
            use_gui = False
    if not use_gui:
        if not confirm_start(plan, outdir):
            print("aborted.")
            return 1
        keys = KeyReader()
        display = Display(use_rich=not args.no_rich)

    try:
        board = BoardIO(cfg["port"])
    except Exception as e:
        print(f"could not open the board on {cfg['port']!r}: {e}")
        keys.close()
        if use_gui:
            display.close()
        return 1
    try:
        sc, ok = run_session(plan, board, csv_path, sidecar_path, display, keys,
                             out=print, notes=notes)
        print("")
        print(f"OUTPUT: {outdir}")
        if use_gui and sc is not None:
            display.end_screen(outdir, csv_path, sidecar_path, ok, warn=warn)
    finally:
        keys.close()
        if use_gui:
            try:
                display.close()
            except Exception:
                pass
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
