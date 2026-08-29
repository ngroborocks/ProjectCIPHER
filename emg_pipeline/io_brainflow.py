"""Module 2 — read one BrainFlow-RAW CSV into a typed record.

Rejects files that are obviously broken (fragments, wrong shape) so the
rest of the pipeline never sees them.
"""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import pandas as pd
from . import config as C


@dataclass
class Recording:
    path: Path
    signals: np.ndarray          # (8, N) float64, uV
    markers: np.ndarray          # (M,) sample indices of CUE rows -- never control
    timestamps: np.ndarray       # (N,)
    packet_drops: int
    sr_est: float
    packet_drop_idx: np.ndarray = field(default_factory=lambda: np.array([], int))
    notes: list = field(default_factory=list)
    # Control events (code >= C.MARKER_CTRL_MIN): operator actions, not stimuli.
    # Kept beside the cues so marker_repair can segment the session at pauses,
    # and never returned in `markers`, so nothing downstream can epoch one.
    control_idx: np.ndarray = field(default_factory=lambda: np.array([], int))
    control_code: np.ndarray = field(default_factory=lambda: np.array([], float))
    # The code written at each row of `markers`, i.e. C.MARKER_CODES["CUE_BASE"]
    # + k for class k of the SESSION'S OWN class list. Digit-era files write a
    # bare CUE_BASE for every cue, so this is all-ones there and carries no
    # information; the cued recorder writes the real class index, which lets a
    # builder cross-check the sidecar label it trusts against the marker the
    # hardware actually recorded. Additive: nothing reads it unless it asks.
    cue_code: np.ndarray = field(default_factory=lambda: np.array([], float))

    @property
    def n(self): return self.signals.shape[1]
    @property
    def duration_s(self): return self.n / C.SR

    def _ctrl(self, name):
        code = C.MARKER_CODES[name]
        return self.control_idx[self.control_code == code]

    @property
    def pauses(self): return self._ctrl("PAUSE")
    @property
    def resumes(self): return self._ctrl("RESUME")
    @property
    def ignores(self): return self._ctrl("IGNORE")


def read_brainflow_csv(path, min_seconds=60.0) -> Recording:
    path = Path(path)
    # comment="%" skips OpenBCI GUI export headers; dropna(how="all") drops a
    # trailing empty / whitespace-only line, which pandas reads as an all-NaN row.
    df = pd.read_csv(path, sep="\t", header=None, comment="%", skip_blank_lines=True)
    d = df.dropna(how="all").values
    if d.ndim != 2 or d.shape[1] < C.N_COLS:
        raise ValueError(f"{path.name}: expected {C.N_COLS} cols, got {d.shape}")
    # BrainFlow emits amplifier-settling rows where all 8 EXG channels are
    # exactly 0. remove_dc() later turns each into an impulse the size of the
    # channel's DC offset (up to 36 mV), which rings through the notches and
    # pollutes the spectrum. Trim them here, before anything indexes samples.
    nonzero = np.flatnonzero((d[:, C.EMG_COLS] != 0).any(axis=1))
    n_lead = int(nonzero[0]) if nonzero.size else d.shape[0]
    if n_lead:
        d = d[n_lead:]
    if d.shape[0] < min_seconds * C.SR:
        raise ValueError(f"{path.name}: only {d.shape[0]/C.SR:.1f}s, fragment")
    sig = d[:, C.EMG_COLS].T.astype(np.float64)
    # Split the marker column by CODE, not merely by "nonzero". A cue is
    # CUE_BASE + k for class k; everything at or above C.MARKER_CTRL_MIN is a
    # PAUSE/RESUME/IGNORE the operator raised and must never become a trial.
    # Digit-era files only ever carry CUE_BASE, so `markers` is unchanged there.
    mv  = d[:, C.MARK_COL]
    nz  = np.flatnonzero(mv != 0)
    is_ctrl = mv[nz] >= C.MARKER_CTRL_MIN
    mk  = nz[~is_ctrl]
    ctrl_idx, ctrl_code = nz[is_ctrl], mv[nz[is_ctrl]]
    ts  = d[:, C.TS_COL]
    drop_idx = np.flatnonzero((np.diff(d[:, C.PKT_COL]) % 256) != 1)
    drops = int(len(drop_idx))
    span = ts[-1] - ts[0]
    sr_est = d.shape[0] / span if span > 0 else float("nan")
    rec = Recording(path, sig, mk, ts, drops, sr_est, packet_drop_idx=drop_idx,
                    control_idx=ctrl_idx, control_code=ctrl_code,
                    cue_code=mv[mk])
    if ctrl_idx.size:
        seen = {name: int((ctrl_code == code).sum())
                for name, code in C.MARKER_CODES.items() if code >= C.MARKER_CTRL_MIN}
        rec.notes.append("control markers excluded from cues: "
                         + ", ".join(f"{k} {v}" for k, v in seen.items() if v))
    if n_lead:
        rec.notes.append(f"dropped {n_lead} leading all-zero EMG rows")
    if abs(sr_est - C.SR) > 2:
        rec.notes.append(f"timestamp-derived rate {sr_est:.1f} Hz != {C.SR} (stream gap?)")
    if drops:
        rec.notes.append(f"{drops} packet drops")
    return rec


def label_from_path(path) -> str | None:
    parts = Path(path).parts
    hits = [p for p in parts if p in C.CLASSES]
    if not hits:
        return None
    # Folder like Four/Five/... is ambiguous: take the deepest class folder.
    return hits[-1]
