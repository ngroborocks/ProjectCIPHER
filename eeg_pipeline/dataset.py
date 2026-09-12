"""EEG module 7 — open the epochs, and the sealed train/test split.

Sibling of emg_pipeline.dataset. Reads/writes cache/eeg_<subject>.npz with the
loader contract from docs/EMG_EEG_review_and_CNN_LSTM_spec.md §5.8:

    X        (N, 14, 192) float32   filtered, baseline-corrected, UN-normalised
    y        (N,)         int64      class index
    session  (N,)         int64      group id for GroupKFold (session/block)
    order    (N,)         int64      trial index within its session (time order)
    split    (N,)         'train'|'test'   last TEST_FRAC of each session = test
    meta     json string            provenance

Normalisation is NOT done here; it happens inside each CV fold using
training-fold statistics (see Normalizer), exactly as on the EMG side — a
per-epoch z-score would throw away the amplitude information the model needs.

Two ways to produce the cache:
  * `build_from_epochs(...)`  — you already have epoch arrays (the normal path
    once an EEG reader exists; feed it the output of `epoch_recording`).
  * `build_synthetic(...)`    — no hardware yet: writes a cache of synthetic,
    weakly class-correlated noise so the model + training loop + CV run end to
    end today. Clearly flagged `"synthetic": true` in meta so it can never be
    mistaken for real data.

`epoch_recording()` is the continuous-recording -> epochs hook: once the EEG
capture format is wired up (README), filter the raw array, hand it and the cue
markers here, and pass the result to `build_from_epochs`.
"""
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold
from . import config as C
from .filters import eeg_filter
from .epoching import cut


# =========================================================================
# continuous recording -> epochs  (the real-data hook)
# =========================================================================
def epoch_recording(signals, markers, baseline=C.BASELINE):
    """Filter a continuous EEG recording and cut cue-locked epochs.

    signals : (C.N_CH, N) raw EEG, one row per montage channel (C.CH_NAMES order)
    markers : sample indices of cue onsets (control codes already removed)
    Returns (epochs (T, C.N_CH, C.EPOCH_LEN) float32, kept_marker_indices).
    """
    xf = eeg_filter(signals)
    return cut(xf, markers, baseline=baseline)


# =========================================================================
# build / open the cache
# =========================================================================
def _seal_split(session, test_frac=C.TEST_FRAC):
    """Last `test_frac` (in time/order) of each session -> 'test', rest 'train'."""
    split = np.full(len(session), "train", dtype=object)
    for s in np.unique(session):
        idx = np.flatnonzero(session == s)
        n_test = int(round(test_frac * len(idx)))
        if n_test:
            split[idx[-n_test:]] = "test"
    return split.astype(str)


def build_from_epochs(name, X, y, session, order=None, meta=None,
                      out_dir=C.CACHE_DIR):
    """Write cache/eeg_<name>.npz from ready-made epoch arrays (§5.8 contract).

    X       : (N, C.N_CH, C.EPOCH_LEN) float32, UN-normalised
    y       : (N,) int64 class indices (0..len(C.CLASSES)-1)
    session : (N,) int64 group id per trial (session or block)
    order   : (N,) int64 time order within session; defaults to arrival order
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    session = np.asarray(session, dtype=np.int64)
    if X.shape[1:] != (C.N_CH, C.EPOCH_LEN):
        raise ValueError(f"X is {X.shape}, expected (N, {C.N_CH}, {C.EPOCH_LEN})")
    if not (len(X) == len(y) == len(session)):
        raise ValueError("X, y, session must have the same length")
    if order is None:
        order = np.zeros(len(y), np.int64)
        for s in np.unique(session):
            idx = np.flatnonzero(session == s)
            order[idx] = np.arange(len(idx))
    order = np.asarray(order, dtype=np.int64)
    split = _seal_split(session)
    meta = {**(meta or {}), "classes": C.CLASSES, "sr": C.SR, "n_ch": C.N_CH,
            "epoch": list(C.EPOCH), "epoch_len": C.EPOCH_LEN}
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"eeg_{name}.npz"
    np.savez_compressed(path, X=X, y=y, session=session, order=order,
                        split=split, meta=json.dumps(meta))
    print(f"  saved {path}  X={X.shape}  test={int((split=='test').sum())}")
    return path


def load_subject(name, cache_dir=C.CACHE_DIR):
    """Open the cached EEG epochs. Raises FileNotFoundError with a hint."""
    path = Path(cache_dir) / f"eeg_{name}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Build it first: real epochs via "
            f"build_from_epochs(), or a runnable placeholder via "
            f"`python -m eeg_pipeline.dataset --synthetic {name}`.")
    z = np.load(path, allow_pickle=True)
    return (z["X"], z["y"], z["session"], z["order"], z["split"],
            json.loads(str(z["meta"])))


def train_test(name):
    """(X, y, session, order, split) for the train portion, then the sealed one.

    The split column travels with each portion so callers can hand it to
    folds(), which refuses to build a fold out of a sealed trial.
    """
    X, y, s, o, split, meta = load_subject(name)
    tr = split == "train"; te = split == "test"
    return ((X[tr], y[tr], s[tr], o[tr], split[tr]),
            (X[te], y[te], s[te], o[te], split[te]), meta)


# =========================================================================
# synthetic stand-in — lets the whole chain run before EEG data exists
# =========================================================================
def build_synthetic(name="synthetic", n_sessions=5, reps=20, seed=C.SEED,
                    out_dir=C.CACHE_DIR):
    """Write a synthetic cache so model/training/CV run end to end TODAY.

    Each class gets a faint, fixed per-channel low-frequency template buried in
    pink-ish noise, so accuracy lands a bit above chance — enough to prove the
    pipeline learns, not to mean anything. `session` is a real grouping so
    session-grouped CV exercises the honest split. meta marks it synthetic.
    """
    rng = np.random.default_rng(seed)
    n_classes = len(C.CLASSES)
    t = np.linspace(0, C.EPOCH[1] - C.EPOCH[0], C.EPOCH_LEN, endpoint=False)
    # one smooth template per (class, channel): sum of a few low EEG-band tones
    templates = np.zeros((n_classes, C.N_CH, C.EPOCH_LEN), np.float32)
    for k in range(n_classes):
        for ch in range(C.N_CH):
            f = rng.uniform(*C.BAND)
            phase = rng.uniform(0, 2 * np.pi)
            templates[k, ch] = np.sin(2 * np.pi * f * t + phase)
    X, y, session, order = [], [], [], []
    for sess in range(n_sessions):
        gain = rng.uniform(0.25, 0.45)          # class signal strength this session
        n_this = 0
        labels = np.repeat(np.arange(n_classes), reps)
        rng.shuffle(labels)
        for lab in labels:
            noise = rng.standard_normal((C.N_CH, C.EPOCH_LEN)).astype(np.float32)
            noise = np.cumsum(noise, axis=1)    # random walk -> 1/f-ish drift
            noise -= noise.mean(axis=1, keepdims=True)
            noise /= noise.std() + 1e-7
            X.append(gain * templates[lab] + noise)
            y.append(int(lab)); session.append(sess); order.append(n_this)
            n_this += 1
    X = np.stack(X); y = np.array(y, np.int64)
    session = np.array(session, np.int64); order = np.array(order, np.int64)
    meta = {"synthetic": True,
            "note": "placeholder noise, NOT real EEG - see eeg_pipeline/README.md"}
    return build_from_epochs(name, X, y, session, order, meta, out_dir)


# =========================================================================
# normalisation + cross-validation folds  (same contract as the EMG side)
# =========================================================================
class Normalizer:
    """Per-channel z-score with TRAIN statistics. Keeps amplitude information."""
    def fit(self, X):
        self.mu = X.mean(axis=(0, 2), keepdims=True)
        self.sd = X.std(axis=(0, 2), keepdims=True) + 1e-7
        return self
    def transform(self, X): return (X - self.mu) / self.sd
    def fit_transform(self, X): return self.fit(X).transform(X)


def folds(y, session, order, mode="session", n_splits=5, split=None):
    """Yield (train_idx, test_idx) over the TRAIN portion only.

    session : GroupKFold on session id — the honest protocol, and the EEG
              default: once digits are interleaved, train/test never share a
              session (spec §4/§5.6).
    blocked : temporal n_splits blocks within each session (reduces
              adjacent-trial leak while classes == sessions).
    split   : optional per-row split labels; a single 'test' row raises, so the
              seal is structural, not a caller convention.
    """
    if split is not None:
        split = np.asarray(split)
        if len(split) != len(y):
            raise ValueError(f"split has {len(split)} rows but y has {len(y)}")
        bad = np.flatnonzero(split == "test")
        if bad.size:
            shown = ", ".join(str(int(i)) for i in bad[:10])
            if bad.size > 10:
                shown += f", ... ({bad.size - 10} more)"
            raise ValueError(
                f"folds() was handed {bad.size} sealed trials (split == 'test') "
                f"at indices [{shown}]; cross-validation runs on the train "
                f"portion only (see train_test())")
    return _folds(y, session, order, mode, n_splits)


def _folds(y, session, order, mode, n_splits):
    if mode == "session":
        yield from GroupKFold(n_splits).split(y, y, groups=session)
    elif mode == "blocked":
        blk = np.empty(len(y), int)
        for s in np.unique(session):
            idx = np.flatnonzero(session == s)
            idx = idx[np.argsort(order[idx])]
            blk[idx] = (np.arange(len(idx)) * n_splits) // len(idx)
        for k in range(n_splits):
            yield np.flatnonzero(blk != k), np.flatnonzero(blk == k)
    elif mode == "stratified":   # leaky; for reference only
        yield from StratifiedKFold(n_splits, shuffle=True, random_state=C.SEED).split(y, y)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="build or inspect the EEG epoch cache")
    ap.add_argument("--synthetic", metavar="NAME", nargs="?", const="synthetic",
                    help="write a synthetic placeholder cache under this subject name")
    ap.add_argument("--stats", metavar="NAME", help="open a cache and print its shape")
    a = ap.parse_args()
    if a.synthetic:
        build_synthetic(a.synthetic)
    if a.stats:
        X, y, s, o, split, meta = load_subject(a.stats)
        print(f"eeg_{a.stats}: X={X.shape}  classes={len(np.unique(y))}  "
              f"sessions={len(np.unique(s))}  "
              f"train={int((split=='train').sum())} test={int((split=='test').sum())}")
        print(f"  meta: {meta}")
    if not (a.synthetic or a.stats):
        ap.print_help()
