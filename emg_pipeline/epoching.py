"""Module 5 — marker -> fixed windows."""
import numpy as np
from . import config as C


def cut(x, markers, window=C.EPOCH):
    """x: (ch, N) filtered. Returns (trials, ch, L), kept marker indices."""
    off = int(window[0] * C.SR); L = int((window[1] - window[0]) * C.SR)
    X, kept = [], []
    for m in markers:
        s = m + off
        if s < 0 or s + L > x.shape[1]:
            continue
        X.append(x[:, s:s + L]); kept.append(m)
    return np.asarray(X, dtype=np.float32), np.asarray(kept)
