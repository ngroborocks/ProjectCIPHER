"""Module 8 — hand-crafted EMG features for the classical models."""
import numpy as np
from scipy import signal
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from . import config as C


def burst_window(X):
    """(n, ch, 375) epochs [0,1.5] -> (n, ch, 250) burst [0.2,1.2]."""
    a = int((C.BURST[0] - C.EPOCH[0]) * C.SR)
    return X[:, :, a:a + C.BURST_LEN]


def hudgins(X, dead=0.01):
    """MAV, RMS, log-WL, ZC, SSC per channel -> (n, ch*5)."""
    out = []
    for ep in X:
        thr = dead * ep.std(axis=1, keepdims=True)
        mav = np.abs(ep).mean(1)
        rms = np.sqrt((ep ** 2).mean(1))
        wl = np.log(np.abs(np.diff(ep, axis=1)).sum(1) + 1e-9)
        s = np.sign(ep) * (np.abs(ep) > thr)
        zc = (np.diff(s, axis=1) != 0).sum(1)
        d = np.diff(ep, axis=1)
        ssc = (np.diff(np.sign(d), axis=1) != 0).sum(1)
        out.append(np.concatenate([mav, rms, wl, zc, ssc]))
    return np.asarray(out, np.float64)


def ar_coeffs(X, order=4):
    """Burg AR coefficients per channel -> (n, ch*order)."""
    from scipy.linalg import solve_toeplitz
    out = []
    for ep in X:
        row = []
        for c in ep:
            c = c - c.mean()
            r = np.correlate(c, c, "full")[len(c) - 1:len(c) + order] / len(c)
            a = solve_toeplitz(r[:order], r[1:order + 1])
            row.append(a)
        out.append(np.concatenate(row))
    return np.asarray(out)


def bandpower(X, bands=((20, 40), (40, 60), (60, 80), (80, 110))):
    f, p = signal.welch(X, fs=C.SR, nperseg=min(128, X.shape[-1]), axis=-1)
    feats = [np.log(p[:, :, (f >= lo) & (f < hi)].mean(-1) + 1e-12) for lo, hi in bands]
    return np.concatenate(feats, axis=1)


class Riemann:
    """Covariance -> tangent space (fit on train)."""
    def __init__(self): self.ts = TangentSpace(metric="riemann")
    def fit(self, X): self.ts.fit(Covariances("oas").transform(X.astype(np.float64))); return self
    def transform(self, X): return self.ts.transform(Covariances("oas").transform(X.astype(np.float64)))
    def fit_transform(self, X): return self.fit(X).transform(X)


FEATURE_SETS = {
    "hudgins":    lambda X: hudgins(burst_window(X)),
    "hudgins+ar": lambda X: np.hstack([hudgins(burst_window(X)), ar_coeffs(burst_window(X))]),
    "bandpower":  lambda X: bandpower(burst_window(X)),
    "riemann":    None,   # stateful; handled in classical.py
}
