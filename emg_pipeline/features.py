"""Module 8 — hand-crafted EMG features for the classical models.

hudgins() and ar_coeffs() are batched: every trial is reduced in one NumPy
call, no Python loop over the first axis. The original per-trial loops are
kept below as `_hudgins_loop` / `_ar_coeffs_loop`; they are the reference
implementations that tests/test_features.py checks the fast paths against,
and nothing in the pipeline calls them.
"""
import numpy as np
from scipy import signal
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from . import config as C
from .filters import envelope

# Points kept per channel by the 'envelope' feature set. A shape choice for
# one feature vector, not an acquisition constant, so it lives here with
# ar_coeffs(order=) and hudgins(dead=) rather than in config.py.
ENV_POINTS = 25


def burst_window(X):
    """(n, ch, 375) epochs [0,1.5] -> (n, ch, 250) burst [0.2,1.2]."""
    a = int((C.BURST[0] - C.EPOCH[0]) * C.SR)
    return X[:, :, a:a + C.BURST_LEN]


# ---- Hudgins time-domain set --------------------------------------------

def hudgins(X, dead=0.01):
    """MAV, RMS, log-WL, ZC, SSC per channel -> (n, ch*5).

    Batched over trials. Every reduction runs along the (contiguous) time
    axis, exactly as the per-trial loop did, so the arithmetic is unchanged.
    """
    X = np.asarray(X)
    thr = dead * X.std(axis=2, keepdims=True)
    mav = np.abs(X).mean(2)
    rms = np.sqrt((X ** 2).mean(2))
    d = np.diff(X, axis=2)
    wl = np.log(np.abs(d).sum(2) + 1e-9)
    s = np.sign(X) * (np.abs(X) > thr)
    zc = (np.diff(s, axis=2) != 0).sum(2)
    ssc = (np.diff(np.sign(d), axis=2) != 0).sum(2)
    return np.concatenate([mav, rms, wl, zc, ssc], axis=1).astype(np.float64)


def _hudgins_loop(X, dead=0.01):
    """Reference implementation: the original one-trial-at-a-time version."""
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


# ---- AR(4) ---------------------------------------------------------------

def _autocorr(X, order):
    """Biased autocorrelation lags 0..order of mean-removed X -> (n, ch, order+1).

    Same estimator as np.correlate(c, c, 'full')[N-1:N+order] / N: sum of the
    overlapping product, divided by the full signal length.
    """
    c = X - X.mean(axis=2, keepdims=True)
    N = c.shape[2]
    r = np.empty(c.shape[:2] + (order + 1,), np.float64)
    for k in range(order + 1):
        r[..., k] = (c[:, :, : N - k] * c[:, :, k:]).sum(2) / N
    return r


def ar_coeffs(X, order=4):
    """Yule-Walker AR coefficients per channel -> (n, ch*order).

    Batched Levinson-Durbin: `order` vectorised recursion steps over all
    (trial, channel) rows at once, replacing one scipy solve_toeplitz call per
    channel per trial. Solves the same normal equations, so the coefficients
    match the Toeplitz solve to floating-point noise.
    """
    X = np.asarray(X, np.float64)
    r = _autocorr(X, order)
    rows = r.reshape(-1, order + 1)
    n_rows = rows.shape[0]
    a = np.zeros((n_rows, order), np.float64)
    e = rows[:, 0].copy()
    for k in range(1, order + 1):
        acc = rows[:, k] - (a[:, : k - 1] * rows[:, k - 1: 0: -1]).sum(1)
        refl = acc / np.where(e == 0.0, 1.0, e)      # flat channel -> 0, not nan
        prev = a[:, : k - 1].copy()
        a[:, k - 1] = refl
        if k > 1:
            a[:, : k - 1] = prev - refl[:, None] * prev[:, ::-1]
        e = e * (1.0 - refl ** 2)
    return a.reshape(X.shape[0], -1)


def _ar_coeffs_loop(X, order=4):
    """Reference implementation: the original solve_toeplitz-per-channel version."""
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


# ---- spectral ------------------------------------------------------------

def bandpower(X, bands=((20, 40), (40, 60), (60, 80), (80, 110))):
    f, p = signal.welch(X, fs=C.SR, nperseg=min(128, X.shape[-1]), axis=-1)
    feats = [np.log(p[:, :, (f >= lo) & (f < hi)].mean(-1) + 1e-12) for lo, hi in bands]
    return np.concatenate(feats, axis=1)


def envelope_feats(X, points=ENV_POINTS):
    """C.ENV_LP envelope, decimated to `points` per channel -> (n, ch*points).

    filters.envelope() is the same rectify + low-pass QC and marker_repair
    use, so the activation shape here is the one the rest of the pipeline
    means by 'envelope'. Decimation is a boxcar mean over equal bins, which
    is why nothing is lost by dropping from 250 samples to 25 points: the
    envelope has no energy above C.ENV_LP.
    """
    env = envelope(np.asarray(X, np.float64))
    n, ch, L = env.shape
    q = L // points
    if q < 1:
        raise ValueError(f"epoch of {L} samples cannot give {points} envelope points")
    return env[:, :, : q * points].reshape(n, ch, points, q).mean(-1).reshape(n, ch * points)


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
    "envelope":   lambda X: envelope_feats(burst_window(X)),
    "riemann":    None,   # stateful; handled in classical.py
}
