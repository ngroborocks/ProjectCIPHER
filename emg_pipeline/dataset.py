"""Module 7 — build the cached dataset and the sealed train/test split.

Outputs cache/<subject>.npz with
    X        (N, 8, 375) float32   filtered, UN-normalised epochs [0, 1.5 s]
    y        (N,)        int64     class index
    session  (N,)        int64     one id per source file
    order    (N,)        int64     trial index within its session (time order)
    split    (N,)        'train'|'test'   last TEST_FRAC of each session = test
    meta     json string           per-session provenance (markers source, QC counts)

QC is audited, not just applied. X holds only the trials that survived, but the
pre-QC picture is kept alongside it, over EVERY epoched trial of every session
that made it into X (dropped ones included), in epoch order:
    qc_keep    (M,) bool   True = this trial is in X
    qc_reason  (M,) str    'ok' | 'amplitude' | 'flat' | 'imi' | 'packet'
    qc_session (M,) int64  session id, same numbering as `session`
    qc_order   (M,) int64  epoch index within its session, pre-QC
So X[k] is qc row `np.flatnonzero(qc_keep)[k]`, and scripts/plot_dropped.py can
re-cut any rejected trial from the raw CSV and show what was thrown away.

Normalisation is NOT done here; it happens inside each CV fold using
training-fold statistics (see normalize()).
"""
import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupKFold, StratifiedKFold
from . import config as C
from .io_brainflow import read_brainflow_csv, label_from_path
from .filters import emg_filter
from .marker_repair import repair
from .epoching import cut
from .qc import trial_mask


def discover(subject_dir):
    """Pick, per class, the CSV with the most samples that reads cleanly."""
    best = {}
    for p in sorted(Path(subject_dir).rglob("*.csv")):
        lab = label_from_path(p)
        if lab is None:
            continue
        try:
            rec = read_brainflow_csv(p)
        except ValueError as e:
            print(f"  skip {p.relative_to(subject_dir)}: {e}")
            continue
        if lab not in best or rec.n > best[lab].n:
            best[lab] = rec
    return best


def build_subject(name, out_dir=C.CACHE_DIR, min_trials=50):
    root = C.DATA_ROOT / C.SUBJECTS[name]
    recs = discover(root)
    X, y, sess, order, meta = [], [], [], [], {}
    qc_keep, qc_reason, qc_sess, qc_order = [], [], [], []
    for sid, lab in enumerate(C.CLASSES):
        if lab not in recs:
            print(f"  {lab:6}: no usable file"); continue
        rec = recs[lab]
        markers, minfo = repair(rec)
        if minfo["source"] == "low_confidence":
            print(f"  {lab:6}: WARNING reconstructed grid, fold confidence "
                  f"{minfo['confidence']:.2f} < {C.MARKER_CONF_MIN}: no clear "
                  f"cue-locked burst, trial timing for this session is suspect")
        if len(markers) < min_trials:
            print(f"  {lab:6}: markers {minfo['source']} ({len(markers)}), skipping"); continue
        xf = emg_filter(rec.signals)
        ep, kept = cut(xf, markers)
        keep, reasons, reason = trial_mask(ep, kept, xf, rec.packet_drop_idx)   # hardware counter, not host timestamps
        ep = ep[keep]
        if len(ep) < min_trials:
            print(f"  {lab:6}: only {len(ep)} trials after QC, skipping"); continue
        qc_keep.append(keep); qc_reason.append(reason)
        qc_sess.append(np.full(len(keep), sid)); qc_order.append(np.arange(len(keep)))
        X.append(ep); y += [C.CLASS_IDX[lab]] * len(ep)
        sess += [sid] * len(ep); order += list(range(len(ep)))
        meta[lab] = {"file": str(rec.path.relative_to(root)), "markers": minfo,
                     "qc_dropped": reasons, "n_trials": int(len(ep)),
                     "notes": rec.notes}
        print(f"  {lab:6}: {len(ep):3d} trials  markers={minfo['source']:13}  qc={reasons}")
    X = np.concatenate(X); y = np.array(y); sess = np.array(sess); order = np.array(order)
    qc_keep = np.concatenate(qc_keep); qc_reason = np.concatenate(qc_reason)
    qc_sess = np.concatenate(qc_sess); qc_order = np.concatenate(qc_order)
    assert int(qc_keep.sum()) == len(y), "qc_keep disagrees with the trials in X"
    split = seal_split(sess)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{name}.npz", X=X, y=y, session=sess,
                        order=order, split=split.astype(str), meta=json.dumps(meta),
                        qc_keep=qc_keep, qc_reason=qc_reason.astype(str),
                        qc_session=qc_sess, qc_order=qc_order)
    print(f"  saved {out_dir / (name + '.npz')}  X={X.shape}  test={int((split=='test').sum())}")
    return X, y, sess, order, split, meta


def seal_split(session):
    """Per-row 'train' / 'test' label: the LAST TEST_FRAC of every session, in time.

    The one sealing rule, shared by build_subject() and the two word-cache
    builders under scripts/, so it cannot drift between them. Rows must
    already be in time order within each session, which is how every
    builder appends them.
    """
    session = np.asarray(session)
    split = np.full(len(session), "train", dtype=object)
    for s in np.unique(session):
        idx = np.flatnonzero(session == s)
        n_test = int(round(C.TEST_FRAC * len(idx)))
        split[idx[-n_test:]] = "test"           # LAST block in time is sealed
    return split


def load_subject(name, cache_dir=C.CACHE_DIR):
    z = np.load(Path(cache_dir) / f"{name}.npz", allow_pickle=True)
    return (z["X"], z["y"], z["session"], z["order"], z["split"], json.loads(str(z["meta"])))


def train_test(name):
    """(X, y, session, order, split) for the train portion, then the sealed one.

    The split column travels with each portion so callers can hand it to
    folds(), which refuses to build a fold out of a sealed trial.
    """
    X, y, s, o, split, meta = load_subject(name)
    tr = split == "train"; te = split == "test"
    return ((X[tr], y[tr], s[tr], o[tr], split[tr]),
            (X[te], y[te], s[te], o[te], split[te]), meta)


class Normalizer:
    """Per-channel z-score with TRAIN statistics. Keeps amplitude information."""
    def fit(self, X):
        self.mu = X.mean(axis=(0, 2), keepdims=True)
        self.sd = X.std(axis=(0, 2), keepdims=True) + 1e-7
        return self
    def transform(self, X): return (X - self.mu) / self.sd
    def fit_transform(self, X): return self.fit(X).transform(X)


def folds(y, session, order, mode="blocked", n_splits=5, split=None):
    """Yield (train_idx, test_idx) over the TRAIN portion only.

    blocked : temporal n_splits blocks within each session (use while
              class == session; reduces adjacent-trial leak).
    session : GroupKFold on session id (use once classes are interleaved
              across sessions; the honest protocol).
    split   : optional per-row split labels for the rows being handed in.
              When given, a single split == "test" row raises ValueError, so
              the seal stops being a caller convention and becomes structural.
              Checked eagerly, at call time, not on first iteration.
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


def stats(name, cache_dir=C.CACHE_DIR):
    """Print trials per class per split for a cached subject, and return them.

    Only *counts* the sealed rows -- it never hands back or reads X[test] -- so
    this is safe to run at any point before the final test.
    """
    X, y, sess, order, split, meta = load_subject(name, cache_dir)
    present = [c for c in C.CLASSES if (y == C.CLASS_IDX[c]).any()]
    print(f"{name}: {len(y)} trials, {len(present)} classes, "
          f"{X.shape[1]} ch x {X.shape[2]} samples, TEST_FRAC={C.TEST_FRAC}")
    print(f"{'class':8}{'session':>8}{'train':>7}{'test':>6}{'total':>7}{'test%':>7}")
    table = {}
    for c in present:
        m = y == C.CLASS_IDX[c]
        n_tr = int((split[m] == "train").sum())
        n_te = int((split[m] == "test").sum())
        sids = sorted({int(v) for v in sess[m]})
        table[c] = {"train": n_tr, "test": n_te, "total": n_tr + n_te, "sessions": sids}
        print(f"{c:8}{','.join(map(str, sids)):>8}{n_tr:7d}{n_te:6d}{n_tr + n_te:7d}"
              f"{100 * n_te / (n_tr + n_te):7.1f}")
    n_tr = int((split == "train").sum()); n_te = int((split == "test").sum())
    print(f"{'TOTAL':8}{'':>8}{n_tr:7d}{n_te:6d}{len(y):7d}{100 * n_te / len(y):7.1f}")
    return table


if __name__ == "__main__":
    import sys
    for _name in (sys.argv[1:] or sorted(C.SUBJECTS)):
        stats(_name)
