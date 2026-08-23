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
    markers: np.ndarray          # (M,) sample indices of nonzero marker rows
    timestamps: np.ndarray       # (N,)
    packet_drops: int
    sr_est: float
    packet_drop_idx: np.ndarray = field(default_factory=lambda: np.array([], int))
    notes: list = field(default_factory=list)

    @property
    def n(self): return self.signals.shape[1]
    @property
    def duration_s(self): return self.n / C.SR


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
    mk  = np.flatnonzero(d[:, C.MARK_COL] != 0)
    ts  = d[:, C.TS_COL]
    drop_idx = np.flatnonzero((np.diff(d[:, C.PKT_COL]) % 256) != 1)
    drops = int(len(drop_idx))
    span = ts[-1] - ts[0]
    sr_est = d.shape[0] / span if span > 0 else float("nan")
    rec = Recording(path, sig, mk, ts, drops, sr_est, packet_drop_idx=drop_idx)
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
