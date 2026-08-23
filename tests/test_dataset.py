"""Module 7 tests — the sealed split, the two fold generators, Normalizer.

These run against the built cache (`cache/<subject>.npz`): the split is a
property of the built dataset, not of a synthetic array, so a fabricated one
would only test the arithmetic. They skip when the cache is absent.

Only the `split`, `session` and `order` columns of the sealed block are ever
read — never `X[split == "test"]` — so running this file does not spend the
held-out set (CLAUDE.md: never read test rows outside `--final-test`).
"""
import numpy as np
import pytest

from emg_pipeline import config as C
from emg_pipeline.dataset import Normalizer, folds, load_subject


def _cached(name):
    p = C.CACHE_DIR / f"{name}.npz"
    if not p.is_file():
        pytest.skip(f"{p} not built; run python scripts/build_cache.py {name}")
    return load_subject(name)


@pytest.fixture(scope="module")
def harshith():
    return _cached("harshith")


def test_test_block_is_the_last_fraction_of_every_session():
    """(a) round(TEST_FRAC * n) sealed trials per session, and the LAST by order."""
    sessions_checked = 0
    for name in sorted(C.SUBJECTS):
        if not (C.CACHE_DIR / f"{name}.npz").is_file():
            continue
        _, y, sess, order, split, _ = load_subject(name)
        for s in np.unique(sess):
            idx = np.flatnonzero(sess == s)
            idx = idx[np.argsort(order[idx])]          # session in time order
            n_test = int(round(C.TEST_FRAC * len(idx)))
            is_test = split[idx] == "test"
            assert int(is_test.sum()) == n_test, (
                f"{name} session {s}: {int(is_test.sum())} test trials, "
                f"expected round({C.TEST_FRAC} * {len(idx)}) = {n_test}")
            assert n_test > 0, f"{name} session {s}: nothing sealed"
            # contiguous tail: every test trial after every train trial
            assert is_test[-n_test:].all() and not is_test[:-n_test].any(), (
                f"{name} session {s}: sealed block is not the tail "
                f"({np.flatnonzero(is_test).tolist()})")
            assert order[idx[is_test]].min() > order[idx[~is_test]].max()
            sessions_checked += 1
    if sessions_checked == 0:
        pytest.skip("no cache built; run python scripts/build_cache.py")
    assert sessions_checked >= 10, f"only {sessions_checked} sessions checked"


def test_blocked_folds_never_see_a_test_trial(harshith):
    """(b) blocked CV partitions the train portion and nothing else."""
    _, y, sess, order, split, _ = harshith
    tr = np.flatnonzero(split == "train")
    held = []
    n_folds = 0
    for f_tr, f_te in folds(y[tr], sess[tr], order[tr], mode="blocked"):
        n_folds += 1
        assert len(f_tr) and len(f_te)
        assert not np.intersect1d(f_tr, f_te).size, "fold train/test overlap"
        # folds index into the arrays they were handed; map back to the cache
        both = tr[np.concatenate([f_tr, f_te])]
        assert (split[both] == "train").all(), (
            f"fold {n_folds} touched {(split[both] == 'test').sum()} sealed trials")
        held.append(tr[f_te])
    assert n_folds == 5
    assert np.array_equal(np.sort(np.concatenate(held)), tr), (
        "the 5 held-out blocks must cover every train trial exactly once")


def test_session_folds_split_on_disjoint_sessions(harshith):
    """(c) session mode yields 5 folds whose test groups are disjoint sessions."""
    _, y, sess, order, split, _ = harshith
    tr = np.flatnonzero(split == "train")
    s_tr = sess[tr]
    groups = []
    for f_tr, f_te in folds(y[tr], s_tr, order[tr], mode="session"):
        te_s = {int(v) for v in np.unique(s_tr[f_te])}
        tr_s = {int(v) for v in np.unique(s_tr[f_tr])}
        assert te_s and te_s.isdisjoint(tr_s), (
            f"session {te_s & tr_s} appears on both sides of the fold")
        assert (split[tr[f_te]] == "train").all()
        groups.append(te_s)
    assert len(groups) == 5, f"{len(groups)} folds, expected 5"
    for i, a in enumerate(groups):
        for b in groups[i + 1:]:
            assert a.isdisjoint(b), f"session {a & b} held out twice"
    assert set().union(*groups) == {int(v) for v in np.unique(s_tr)}


def test_normalizer_keeps_its_fit_statistics(harshith):
    """(d) z-scores what it was fit on; other data gets those same stats."""
    X, _, sess, _, split, _ = harshith
    tr = np.flatnonzero(split == "train")
    fit_part = X[tr[:10]]
    other_sess = np.flatnonzero(sess[tr] != sess[tr[0]])
    other = X[tr[other_sess[:10]]]

    norm = Normalizer().fit(fit_part)
    mu0, sd0 = norm.mu.copy(), norm.sd.copy()
    z = norm.transform(fit_part)
    assert z.shape == fit_part.shape
    assert np.allclose(z.mean(axis=(0, 2)), 0.0, atol=1e-5)
    assert np.allclose(z.std(axis=(0, 2)), 1.0, rtol=1e-4)   # sd carries +1e-7

    z_other = norm.transform(other)
    assert np.array_equal(norm.mu, mu0) and np.array_equal(norm.sd, sd0), \
        "transform() must not refit"
    assert np.array_equal(norm.transform(fit_part), z), \
        "transforming other data changed the result for the fit data"
    assert np.array_equal(z_other, (other - mu0) / sd0), \
        "other data must be scaled by the fit statistics, not its own"
    # non-vacuous: the other session really does have different statistics
    assert not np.allclose(Normalizer().fit(other).sd, sd0, rtol=1e-3)


def test_folds_refuses_sealed_rows_when_given_the_split(harshith):
    """(e) the seal is structural: hand folds() the full arrays and it raises."""
    _, y, sess, order, split, _ = harshith
    sealed = np.flatnonzero(split == "test")
    assert sealed.size, "cache has no sealed rows to guard"

    for mode in ("blocked", "session"):
        # no iteration here: the guard must fire at call time, not on the
        # first next(), or the error surfaces far from the offending call
        with pytest.raises(ValueError) as err:
            folds(y, sess, order, mode=mode, split=split)
        msg = str(err.value)
        assert str(sealed.size) in msg, msg          # how many leaked
        assert str(int(sealed[0])) in msg, msg       # and which rows

    with pytest.raises(ValueError):                  # split must line up with y
        folds(y, sess, order, split=split[:-1])

    tr = np.flatnonzero(split == "train")            # the honest call still works
    assert len(list(folds(y[tr], sess[tr], order[tr], split=split[tr]))) == 5
