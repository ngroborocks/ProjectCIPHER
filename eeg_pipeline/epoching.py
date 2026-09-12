"""EEG module 5 — marker -> fixed windows.

Same fixed-window cut as emg_pipeline.epoching, plus optional baseline
correction: the spec's EEG branch (§4) subtracts the pre-cue 200 ms mean from
each channel. The returned epoch is still exactly C.EPOCH long (192 samples);
the baseline window is read from samples *before* the marker and only shifts
each channel's DC level, it is not part of the emitted window.
"""
import numpy as np
from . import config as C


def cut(x, markers, window=C.EPOCH, baseline=None):
    """x: (ch, N) filtered. Returns (trials, ch, L), kept marker indices.

    window   : (start_s, end_s) relative to the marker; L = (end-start)*SR.
    baseline : (start_s, end_s) relative to the marker, or None. When given,
               each channel has the mean of that pre-cue window subtracted. A
               trial is dropped if either the epoch OR its baseline window runs
               off the recording, so every kept trial is fully baseline-able.
    """
    off = int(window[0] * C.SR); L = int((window[1] - window[0]) * C.SR)
    if baseline is not None:
        b0 = int(baseline[0] * C.SR); b1 = int(baseline[1] * C.SR)
    X, kept = [], []
    for m in markers:
        s = m + off
        lo = s if baseline is None else min(s, m + b0)
        hi = (s + L) if baseline is None else max(s + L, m + b1)
        if lo < 0 or hi > x.shape[1]:
            continue
        epoch = x[:, s:s + L]
        if baseline is not None:
            base = x[:, m + b0:m + b1].mean(axis=1, keepdims=True)
            epoch = epoch - base
        X.append(epoch); kept.append(m)
    return np.asarray(X, dtype=np.float32), np.asarray(kept)
