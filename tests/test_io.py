"""Module 2 tests — read_brainflow_csv on synthetic BrainFlow-RAW files.

Every file is written to tmp_path; nothing here touches $CIPHER_DATA.
"""
import io

import numpy as np
import pytest

from emg_pipeline import config as C
from emg_pipeline.io_brainflow import read_brainflow_csv

GUI_HEADER = [
    "%OpenBCI Raw EXG Data",
    "%Number of channels = 8",
    "%Sample Rate = 250 Hz",
    "%Board = OpenBCI_GUI$BoardCytonSerial",
]


def make_rows(n_rows, packet=None, n_cols=C.N_COLS, seed=0):
    """A plausible BrainFlow-RAW block: packet counter, 8 EXG, timestamp, marker.

    n_cols < C.N_COLS truncates from the right (a malformed export).
    """
    rng = np.random.default_rng(seed)
    d = np.zeros((n_rows, C.N_COLS))
    d[:, C.PKT_COL] = np.arange(n_rows) % 256 if packet is None else packet
    d[:, C.EMG_COLS] = rng.normal(0.0, 20.0, (n_rows, C.N_CH))
    d[:, C.TS_COL] = 1.7e9 + np.arange(n_rows) / C.SR
    d[::int(C.CUE_PERIOD_S * C.SR), C.MARK_COL] = 1.0
    return d[:, :n_cols]


def write_csv(path, d, header=False, trailing_blank=False):
    buf = io.StringIO()
    np.savetxt(buf, d, delimiter="\t", fmt="%.6f")
    text = ("\n".join(GUI_HEADER) + "\n" if header else "") + buf.getvalue()
    if trailing_blank:
        text += "\n"
    path.write_text(text)
    return path


def test_valid_file_parses(tmp_path):
    """(a) correct shape parses — including a '%' header and a trailing empty line."""
    n = 61 * C.SR
    p = write_csv(tmp_path / "ok.csv", make_rows(n), header=True, trailing_blank=True)
    rec = read_brainflow_csv(p)
    assert rec.signals.shape == (C.N_CH, n)
    assert rec.signals.dtype == np.float64
    assert rec.timestamps.shape == (n,)
    assert rec.n == n
    assert rec.duration_s == pytest.approx(61.0)
    assert len(rec.markers) == int(np.ceil(n / (C.CUE_PERIOD_S * C.SR)))
    assert rec.packet_drops == 0
    assert rec.sr_est == pytest.approx(C.SR, abs=0.5)


def test_wrong_column_count_raises(tmp_path):
    """(b) a 23-column file is rejected."""
    p = write_csv(tmp_path / "narrow.csv", make_rows(61 * C.SR, n_cols=C.N_COLS - 1))
    with pytest.raises(ValueError, match="cols"):
        read_brainflow_csv(p)


def test_fragment_raises(tmp_path):
    """(c) a 30 s file is rejected as a fragment."""
    p = write_csv(tmp_path / "short.csv", make_rows(30 * C.SR))
    with pytest.raises(ValueError, match="fragment"):
        read_brainflow_csv(p)


def test_packet_wrap_is_not_a_drop(tmp_path):
    """(d) the 255 -> 0 wrap of the Cyton packet counter is not a drop."""
    n = 61 * C.SR                                    # ~59 wraps
    packet = np.arange(n) % 256
    assert (np.diff(packet) < 0).sum() >= 50, "test file must contain wraps"
    p = write_csv(tmp_path / "wrap.csv", make_rows(n, packet=packet))
    rec = read_brainflow_csv(p)
    assert rec.packet_drops == 0
    assert rec.packet_drop_idx.size == 0
    assert not any("packet drops" in s for s in rec.notes)


def test_skipped_packet_is_a_drop(tmp_path):
    """(e) a missing packet (…6, 8…) is counted, and located."""
    n = 61 * C.SR
    packet = np.delete(np.arange(n + 1) % 256, 7000)[:n]   # packet 7000 never arrived
    p = write_csv(tmp_path / "drop.csv", make_rows(n, packet=packet))
    rec = read_brainflow_csv(p)
    assert rec.packet_drops == 1
    assert rec.packet_drop_idx.tolist() == [6999]
    assert any("1 packet drops" in s for s in rec.notes)


def test_leading_zero_rows_are_dropped(tmp_path):
    """(f) BrainFlow's amplifier-settling rows (all 8 EXG exactly 0) are trimmed.

    Left in place, remove_dc() turns each into an impulse the size of the
    channel's DC offset. Everything downstream indexes samples, so markers,
    timestamps and the packet counter must all shift with the signal.
    """
    n, k = 61 * C.SR, 3
    d = make_rows(n)
    d[:k, C.EMG_COLS] = 0.0                              # settling rows
    d[:k, C.MARK_COL] = 0.0                              # ...and their markers
    expect = np.flatnonzero(d[:, C.MARK_COL] != 0) - k

    rec = read_brainflow_csv(write_csv(tmp_path / "lead.csv", d))

    assert rec.n == n - k
    assert rec.timestamps.shape == (n - k,)
    assert (rec.signals[:, 0] != 0).all(), "first kept sample is still a zero row"
    assert rec.markers.tolist() == expect.tolist(), "markers not re-indexed"
    assert rec.packet_drops == 0, "trimming must not look like a dropped packet"
    assert any("leading all-zero" in s for s in rec.notes)


# ---- control markers (Task 12 filter) ------------------------------------

def _with_markers(n_rows, marks):
    """A valid block whose marker column holds exactly `marks` {row: code}."""
    d = make_rows(n_rows)
    d[:, C.MARK_COL] = 0.0
    for row, code in marks.items():
        d[row, C.MARK_COL] = code
    return d


def test_control_codes_are_not_cues(tmp_path):
    """(g) PAUSE/RESUME/IGNORE never appear in rec.markers."""
    n = 61 * C.SR
    cue = C.MARKER_CODES["CUE_BASE"]
    marks = {1000: cue, 2000: C.MARKER_CODES["PAUSE"], 3000: C.MARKER_CODES["RESUME"],
             4000: cue, 5000: C.MARKER_CODES["IGNORE"], 6000: cue}
    rec = read_brainflow_csv(write_csv(tmp_path / "ctrl.csv", _with_markers(n, marks)))
    assert rec.markers.tolist() == [1000, 4000, 6000]
    assert rec.control_idx.tolist() == [2000, 3000, 5000]
    assert rec.pauses.tolist() == [2000]
    assert rec.resumes.tolist() == [3000]
    assert rec.ignores.tolist() == [5000]
    assert any("control markers excluded" in s for s in rec.notes)


def test_multi_class_cue_codes_are_all_cues(tmp_path):
    """(h) CUE_BASE + k for several k are cues; only >= MARKER_CTRL_MIN is control."""
    n = 61 * C.SR
    base = C.MARKER_CODES["CUE_BASE"]
    marks = {1000 + 500 * k: base + k for k in range(9)}
    marks[9000] = C.MARKER_CODES["PAUSE"]
    rec = read_brainflow_csv(write_csv(tmp_path / "multi.csv", _with_markers(n, marks)))
    assert len(rec.markers) == 9, "every CUE_BASE + k must count as a cue"
    assert rec.control_idx.tolist() == [9000]


def test_digit_era_file_is_unchanged(tmp_path):
    """(i) a file carrying only CUE_BASE has no control events and all cues."""
    n = 61 * C.SR
    d = make_rows(n)                       # make_rows writes CUE_BASE only
    rec = read_brainflow_csv(write_csv(tmp_path / "digit.csv", d))
    assert rec.control_idx.size == 0 and rec.control_code.size == 0
    assert rec.markers.tolist() == np.flatnonzero(d[:, C.MARK_COL] != 0).tolist()
    assert not any("control markers" in s for s in rec.notes)
