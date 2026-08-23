"""Module 3 — continuous-signal filtering.

Chain (always in this order, always on the full recording before epoching):
    DC remove -> notch 60 -> notch 120 -> 20-110 Hz Butterworth (SOS) -> zero-phase
"""
from pathlib import Path

import numpy as np
from scipy import signal
from . import config as C


def remove_dc(x):
    return x - x.mean(axis=-1, keepdims=True)


def notch(x, f0, q=C.NOTCH_Q):
    b, a = signal.iirnotch(f0, q, fs=C.SR)
    # iirnotch is 2nd order -> convert to SOS for consistency / filtfilt
    sos = signal.tf2sos(b, a)
    return signal.sosfiltfilt(sos, x, axis=-1)


def bandpass(x, band=C.BAND, order=C.BAND_ORDER):
    sos = signal.butter(order, band, btype="band", fs=C.SR, output="sos")
    return signal.sosfiltfilt(sos, x, axis=-1)


def emg_filter(x):
    """Full chain. x: (channels, samples). Returns filtered copy."""
    x = remove_dc(np.asarray(x, dtype=np.float64))
    for f0 in C.NOTCHES:
        x = notch(x, f0)
    return bandpass(x)


def envelope(x_filtered, lp=C.ENV_LP):
    """Rectified + low-passed activation. For QC / marker repair / plots only."""
    sos = signal.butter(2, lp, fs=C.SR, output="sos")
    return signal.sosfiltfilt(sos, np.abs(x_filtered), axis=-1)


def mains_ratio(x, seconds=60):
    """Diagnostic: 60 Hz power / 20-100 Hz power. >1 means mains dominates.

    Valid on raw *and* filtered signals: the numerator window is
    +/-MAINS_METRIC_HALF_BW around 60 Hz, narrow enough to sit inside the
    notch. A wider window would average in shoulder bins the notch barely
    touches, which floors the metric near 0.3 no matter how clean the signal.
    """
    seg = x[:, : int(seconds * C.SR)]
    f, p = signal.welch(seg, fs=C.SR, nperseg=512, axis=-1)
    m60 = np.abs(f - C.NOTCHES[0]) <= C.MAINS_METRIC_HALF_BW
    band = (f > 20) & (f < 100)
    return p[:, m60].mean(-1) / p[:, band].mean(-1)


def plot_chain(rec, out=None, nperseg=2048):
    """Raw vs filtered Welch PSD for one real Recording -> results/filter_check.png.

    Diagnostic only: nothing in the pipeline depends on this. matplotlib is
    imported lazily so the module stays importable without a display stack.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    raw = np.asarray(rec.signals, dtype=np.float64)
    filt = emg_filter(raw)
    f, p_raw = signal.welch(remove_dc(raw), fs=C.SR, nperseg=nperseg, axis=-1)
    _, p_filt = signal.welch(filt, fs=C.SR, nperseg=nperseg, axis=-1)

    out = Path(out) if out is not None else C.RESULTS_DIR / "filter_check.png"
    out.parent.mkdir(parents=True, exist_ok=True)

    # deepest class folder on the path, so a nested .../Recordings/Recordings/ still names itself
    hits = [q for q in rec.path.parts if q in C.CLASSES]
    who = hits[-1] if hits else rec.path.stem

    mu_raw, mu_filt = p_raw.mean(0), p_filt.mean(0)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.semilogy(f, mu_raw, lw=1.0, color="0.55", label="raw (DC removed)")
    ax.semilogy(f, mu_filt, lw=1.2, color="C0", label="after emg_filter()")
    for f0 in C.NOTCHES:
        ax.axvline(f0, color="C3", ls=":", lw=1.0)
    for edge in C.BAND:
        ax.axvline(edge, color="C2", ls="--", lw=1.0)
    ax.set_xlim(0, C.SR / 2)
    ax.set_ylim(mu_raw.max() * 1e-7, mu_raw.max() * 3)   # stopbands reach 1e-14; clip the view
    ax.set_xlabel("Hz")
    ax.set_ylabel(r"PSD  ($\mu V^2$/Hz)")
    ax.set_title(f"{who} — mean of {raw.shape[0]} channels\n"
                 f"notch {C.NOTCHES}, band {C.BAND} Hz order {C.BAND_ORDER}")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out
