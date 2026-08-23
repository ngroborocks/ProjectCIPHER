"""Module 3 tests — emg_filter() measured, not assumed.

60 s of white noise with four planted tones, then Welch PSD before/after.
Nothing here reads $CIPHER_DATA; the cutoffs and order come from config.py
and are never overridden.
"""
import numpy as np
import pytest
from scipy import signal

from emg_pipeline import config as C
from emg_pipeline.filters import emg_filter

DURATION_S = 60.0
NOISE_UV = 10.0          # broadband EMG-like background
BIG_UV = 1000.0          # 60 / 120 Hz mains and its first harmonic
SMALL_UV = 10.0          # 40 Hz "EMG" tone, mid-passband
LOW_UV = 200.0           # 5 Hz motion/drift tone
NPERSEG = 4096           # 0.061 Hz bins: the 2 Hz-wide notches are resolved


def tone(t, f0, amp):
    return amp * np.sin(2 * np.pi * f0 * t)


@pytest.fixture(scope="module")
def probe():
    """(raw, filtered, freqs, psd_raw, psd_filt) for one synthetic channel."""
    n = int(DURATION_S * C.SR)
    t = np.arange(n) / C.SR
    rng = np.random.default_rng(C.SEED)
    raw = (rng.normal(0.0, NOISE_UV, (1, n))
           + tone(t, 60.0, BIG_UV)
           + tone(t, 120.0, BIG_UV)
           + tone(t, 40.0, SMALL_UV)
           + tone(t, 5.0, LOW_UV))
    filt = emg_filter(raw)
    f, p_raw = signal.welch(raw, fs=C.SR, nperseg=NPERSEG, axis=-1)
    _, p_filt = signal.welch(filt, fs=C.SR, nperseg=NPERSEG, axis=-1)
    return raw, filt, f, p_raw[0], p_filt[0]


def attenuation_db(f, p_raw, p_filt, f0):
    """Power drop at the bin nearest f0, in dB (positive = attenuated)."""
    i = int(np.argmin(np.abs(f - f0)))
    return 10.0 * np.log10(p_raw[i] / p_filt[i])


def test_mains_and_harmonic_attenuated(probe):
    """(a) 60 Hz and 120 Hz are killed by > 40 dB."""
    _, _, f, p_raw, p_filt = probe
    for f0 in C.NOTCHES:
        db = attenuation_db(f, p_raw, p_filt, f0)
        print(f"{f0:6.1f} Hz  {db:7.1f} dB")
        assert db > 40.0, f"{f0} Hz only attenuated {db:.1f} dB"


def test_passband_tone_survives(probe):
    """(b) 40 Hz sits mid-passband and loses < 1 dB."""
    _, _, f, p_raw, p_filt = probe
    db = attenuation_db(f, p_raw, p_filt, 40.0)
    print(f"  40.0 Hz  {db:7.2f} dB")
    assert db < 1.0, f"40 Hz attenuated {db:.2f} dB — passband is not flat"


def test_drift_attenuated(probe):
    """(c) 5 Hz drift is below the 20 Hz edge and drops > 30 dB."""
    _, _, f, p_raw, p_filt = probe
    db = attenuation_db(f, p_raw, p_filt, 5.0)
    print(f"   5.0 Hz  {db:7.1f} dB")
    assert db > 30.0, f"5 Hz only attenuated {db:.1f} dB"


def test_output_is_zero_mean(probe):
    """(d) the chain removes DC: |mean| is negligible against the output scale."""
    _, filt, _, _, _ = probe
    m, s = float(filt.mean()), float(filt.std())
    print(f"mean {m:.4g} uV, std {s:.4g} uV, ratio {abs(m) / s:.2e}")
    assert abs(m) < 0.01 * s


def test_impulse_response_is_symmetric():
    """(e) sosfiltfilt is zero-phase: impulse energy splits evenly in time."""
    n, k = 20_000, 5_000
    imp = np.zeros((1, n))
    imp[0, k] = 1.0
    y = emg_filter(imp)[0]
    before = float((y[:k] ** 2).sum())
    after = float((y[k + 1:] ** 2).sum())
    asym = abs(before - after) / (0.5 * (before + after))
    print(f"energy before {before:.6g}, after {after:.6g}, asymmetry {asym:.2e}")
    assert asym < 0.05, f"response is not symmetric ({asym:.1%} apart) — not zero-phase"
