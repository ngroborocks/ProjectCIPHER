"""Module 8 tests — the batched feature paths against the original loops.

hudgins() and ar_coeffs() were rewritten to reduce every trial in one NumPy
call. The originals survive in features.py as `_hudgins_loop` /
`_ar_coeffs_loop` purely so these tests can pin the fast paths to them.

Real trials are used where the cache exists, because synthetic noise does not
exercise the near-singular autocorrelation matrices a quiet EMG channel
produces. Only `split == "train"` rows are ever touched (CLAUDE.md: never read
test rows outside --final-test).
"""
import time

import numpy as np
import pytest

from emg_pipeline import config as C
from emg_pipeline.dataset import load_subject
from emg_pipeline.features import (FEATURE_SETS, ENV_POINTS, _ar_coeffs_loop,
                                   _hudgins_loop, ar_coeffs, burst_window,
                                   envelope_feats, hudgins)

N_SAMPLE = 50
TOL = 1e-6
HUDGINS_BUDGET_S = 0.5
AR_BUDGET_S = 2.0


def _train_bursts(name="harshith"):
    """Burst windows of the TRAIN portion only, float64."""
    p = C.CACHE_DIR / f"{name}.npz"
    if not p.is_file():
        pytest.skip(f"{p} not built; run python scripts/build_cache.py {name}")
    X, _, _, _, split, _ = load_subject(name)
    X = X[split == "train"]                      # sealed rows never enter a test
    return burst_window(X)


@pytest.fixture(scope="module")
def bursts():
    return _train_bursts()


@pytest.fixture(scope="module")
def sample(bursts):
    idx = np.random.default_rng(C.SEED).choice(len(bursts), N_SAMPLE, replace=False)
    return bursts[idx].astype(np.float64)


def test_hudgins_matches_the_loop(sample):
    """(a) batched Hudgins == per-trial Hudgins on 50 random trials."""
    fast, ref = hudgins(sample), _hudgins_loop(sample)
    assert fast.shape == (N_SAMPLE, sample.shape[1] * 5)
    err = np.abs(fast - ref).max()
    assert err <= TOL, f"max |batched - loop| = {err:.3e}"


def test_ar_matches_the_loop(sample):
    """(b) batched Levinson == scipy solve_toeplitz per channel."""
    fast, ref = ar_coeffs(sample), _ar_coeffs_loop(sample)
    assert fast.shape == (N_SAMPLE, sample.shape[1] * 4)
    err = np.abs(fast - ref).max()
    assert err <= TOL, f"max |batched - loop| = {err:.3e}"


def test_ar_on_float32_input_agrees_to_promotion_noise(bursts):
    """The cache is float32; the loop stayed in float32, the batched path promotes.

    Not a discrepancy to fix: solve_toeplitz on a float32 autocorrelation is
    the less accurate of the two. Feeding both the same float64 trials (the
    test above) shows the algorithms agree to 1e-14; on the raw float32 trials
    the gap is float32 round-off in the *reference*, ~1e-6.
    """
    idx = np.random.default_rng(C.SEED).choice(len(bursts), N_SAMPLE, replace=False)
    s32 = bursts[idx]
    assert s32.dtype == np.float32
    err = np.abs(ar_coeffs(s32) - _ar_coeffs_loop(s32)).max()
    assert err <= 1e-4, f"max |batched - loop| on float32 = {err:.3e}"
    assert np.abs(hudgins(s32) - _hudgins_loop(s32)).max() == 0.0   # bit-identical


def test_batched_paths_are_fast_enough(bursts):
    """(c) hudgins under 0.5 s and ar under 2 s for ~1000 trials."""
    X = bursts
    while len(X) < 994:                       # keep the budget honest on a short cache
        X = np.concatenate([X, bursts])
    X = np.ascontiguousarray(X[:994])
    hudgins(X[:8]); ar_coeffs(X[:8])          # warm up numpy/scipy imports
    t0 = time.perf_counter(); hudgins(X); t_h = time.perf_counter() - t0
    t0 = time.perf_counter(); ar_coeffs(X); t_a = time.perf_counter() - t0
    assert t_h < HUDGINS_BUDGET_S, f"hudgins {len(X)} trials took {t_h:.3f}s"
    assert t_a < AR_BUDGET_S, f"ar_coeffs {len(X)} trials took {t_a:.3f}s"


def test_envelope_feature_set(bursts):
    """The 'envelope' set is registered and gives ENV_POINTS points per channel."""
    assert "envelope" in FEATURE_SETS
    X = bursts[:16]
    f = envelope_feats(X)
    assert f.shape == (16, C.N_CH * ENV_POINTS) == (16, 200)
    assert np.isfinite(f).all()
    assert (f >= 0).all(), "a rectified low-passed envelope cannot go negative"

    # decimation is a boxcar mean, so each point is the mean of its own bin
    from emg_pipeline.filters import envelope
    env = envelope(X.astype(np.float64))
    q = env.shape[2] // ENV_POINTS
    assert np.allclose(f.reshape(16, C.N_CH, ENV_POINTS)[:, :, 0], env[:, :, :q].mean(-1))

    # and the registered lambda cuts the burst window itself, from full epochs
    Xf, _, _, _, split, _ = load_subject("harshith")
    full = Xf[split == "train"][:4]
    assert full.shape[2] == C.EPOCH_LEN
    assert FEATURE_SETS["envelope"](full).shape == (4, C.N_CH * ENV_POINTS)
