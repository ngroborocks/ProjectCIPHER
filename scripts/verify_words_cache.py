"""Integrity audit for the word caches: corruption, duplication, provenance.

    python scripts/verify_words_cache.py

Read-only. Validates cache/<word subject>.npz against the raw CSVs and sidecars.
It reads the sealed rows' *values* to check them for corruption and duplication,
which spends nothing: no label is predicted, no model is fit, no choice is made.
Every check prints PASS or FAIL; exit code is nonzero if anything failed.
"""
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emg_pipeline import config as C
from emg_pipeline.dataset import load_subject
from emg_pipeline.io_brainflow import read_brainflow_csv
from emg_pipeline.filters import emg_filter
from emg_pipeline.epoching import cut

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_words_cache import build_session, sessions

FAILS = []


def check(ok, label, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(label)
    return ok


def row_hashes(X):
    """One stable hash per trial, for exact-duplicate detection."""
    return [hashlib.blake2b(np.ascontiguousarray(t, dtype=np.float32).tobytes(),
                            digest_size=16).hexdigest() for t in X]


# ---------------------------------------------------------------- source -----

def audit_source_tree(name):
    root = C.DATA_ROOT / C.SUBJECTS[name]
    print(f"\n--- source tree: {root}")
    csvs = sorted(root.rglob("*.csv"))
    sides = sorted(root.rglob("*.cues.json"))
    check(len(csvs) == len(sides), "one sidecar per CSV",
          f"{len(csvs)} CSV, {len(sides)} sidecar")

    # A CSV reachable by two paths (nested copy, stray duplicate) would be
    # epoched twice. Compare by content hash, not by name.
    digests = {}
    for p in csvs:
        h = hashlib.blake2b(p.read_bytes(), digest_size=16).hexdigest()
        digests.setdefault(h, []).append(p.name)
    dupes = {h: v for h, v in digests.items() if len(v) > 1}
    check(not dupes, "no byte-identical duplicate CSVs in the tree", str(dupes) if dupes else "")

    # Exactly one non-fragment session per word, and each word claimed once.
    per_word = defaultdict(list)
    for p, word, side, cues in sessions(root):
        per_word[word].append((p.parent.name, len(cues)))
    multi = {w: v for w, v in per_word.items() if len(v) > 1}
    check(not multi, "one non-fragment session per word",
          "; ".join(f"{w}: {v}" for w, v in multi.items()) if multi else
          f"{len(per_word)} words")
    return per_word


# ----------------------------------------------------------------- cache -----

def audit_cache(name):
    print(f"\n=== {name}")
    X, y, sess, order, split, meta = load_subject(name)
    n = len(y)

    # --- corruption -------------------------------------------------------
    check(np.isfinite(X).all(), "no NaN / Inf in X",
          f"{int((~np.isfinite(X)).sum())} bad samples" if not np.isfinite(X).all() else f"{X.size:,} samples")
    check(X.dtype == np.float32, "X dtype float32", str(X.dtype))
    check(X.shape[1:] == (C.N_CH, C.EPOCH_LEN), "epoch shape",
          f"{X.shape} vs (n, {C.N_CH}, {C.EPOCH_LEN})")
    sd = X.std(axis=2)
    check((sd > 0).all(), "no all-constant channel in any trial",
          f"{int((sd == 0).sum())} flat (trial, channel) pairs")
    check(len({len(y), len(sess), len(order), len(split)}) == 1,
          "y / session / order / split lengths agree")

    # --- duplication ------------------------------------------------------
    h = row_hashes(X)
    dup = {k: v for k, v in Counter(h).items() if v > 1}
    check(not dup, "no exact duplicate trials",
          f"{len(dup)} repeated trials" if dup else f"{n} unique of {n}")

    # A duplicated *session* would show as a repeated (session, order) key.
    keys = list(zip(sess.tolist(), order.tolist()))
    check(len(set(keys)) == n, "(session, order) is unique per trial",
          f"{n - len(set(keys))} collisions")

    # --- labels -----------------------------------------------------------
    lab_of_sess = defaultdict(set)
    for s_, y_ in zip(sess.tolist(), y.tolist()):
        lab_of_sess[s_].add(y_)
    check(all(len(v) == 1 for v in lab_of_sess.values()),
          "each session carries exactly one label")
    check(all(s_ == next(iter(v)) for s_, v in lab_of_sess.items()),
          "session id == word index (one word per session)")
    check(set(y.tolist()) <= set(C.WORD_CLASS_IDX.values()),
          "all labels are valid word indices")

    # --- split ------------------------------------------------------------
    check(set(np.unique(split)) <= {"train", "test"}, "split values are train/test only")
    tr = split == "train"; te = split == "test"
    check(int(tr.sum()) + int(te.sum()) == n, "train + test == all rows")
    tail_ok, frac_ok = True, True
    for s_ in np.unique(sess):
        idx = np.flatnonzero(sess == s_)
        if not (np.diff(order[idx]) > 0).all():
            tail_ok = False
        t = np.flatnonzero(split[idx] == "test")
        if not (t.size and t.min() == len(idx) - t.size and t.max() == len(idx) - 1):
            tail_ok = False
        if abs(t.size / len(idx) - C.TEST_FRAC) > 0.02:
            frac_ok = False
    check(tail_ok, "sealed rows are the contiguous tail in cue order, every session")
    check(frac_ok, f"each session seals TEST_FRAC={C.TEST_FRAC} within 2 pts")
    # train and test rows must not share a trial
    htr, hte = set(np.array(h)[tr].tolist()), set(np.array(h)[te].tolist())
    check(not (htr & hte), "no trial appears in both train and test",
          f"{len(htr & hte)} shared" if (htr & hte) else "")

    # --- qc sidecar arrays ------------------------------------------------
    z = np.load(C.CACHE_DIR / f"{name}.npz", allow_pickle=True)
    qk, qr = z["qc_keep"], z["qc_reason"]
    check(int(qk.sum()) == n, "qc_keep count == trials in X", f"{int(qk.sum())} vs {n}")
    check(((qr == "ok") == qk).all(), "qc_reason 'ok' agrees with qc_keep")
    check(len(qk) == len(z["qc_session"]) == len(z["qc_order"]), "qc arrays same length")

    # --- provenance: does each meta entry name a distinct real file? ------
    files = [m["file"] for m in meta.values()]
    check(len(set(files)) == len(files), "each word cites a distinct source CSV",
          f"{len(files) - len(set(files))} reused")
    root = C.DATA_ROOT / C.SUBJECTS[name]
    missing = [f for f in files if not (root / f).exists()]
    check(not missing, "every cited source CSV exists", str(missing) if missing else "")
    skews = [m["markers"]["max_skew_samples"] for m in meta.values()]
    check(max(skews) <= 1, "sidecar/CSV cue agreement <= 1 sample", f"max {max(skews)}")

    return X, y, sess, order, split, meta, h


# ------------------------------------------------------ re-cut spot check ----

def audit_recut(name, meta, X, y, sess, order, split):
    """Rebuild every word's epochs from the raw CSV and compare to the cache.

    The strongest check available: if the cache were misaligned, mislabelled or
    stitched from the wrong file, the arrays would not match bit for bit.
    """
    print(f"\n--- re-cut from raw CSV: {name}")
    root = C.DATA_ROOT / C.SUBJECTS[name]
    found = {}
    for p, word, side, cues in sessions(root):
        if word in found and len(cues) <= len(found[word][2]):
            continue
        found[word] = (p, side, cues)
    z = np.load(C.CACHE_DIR / f"{name}.npz", allow_pickle=True)
    qk, qs = z["qc_keep"], z["qc_session"]
    all_ok, checked = True, 0
    for word, md in meta.items():
        sid = C.WORD_CLASS_IDX[word]
        p, side, cues = found[word]
        if (root / md["file"]).resolve() != p.with_name(side["csv"]).resolve():
            check(False, f"{word}: cached file matches discovery"); all_ok = False; continue
        ep = build_session(p, side)["epochs"]
        cached = X[sess == sid]
        if ep.shape != cached.shape or not np.array_equal(ep, cached):
            diff = -1 if ep.shape != cached.shape else float(np.abs(ep - cached).max())
            check(False, f"{word}: re-cut matches cache", f"shape {ep.shape} vs {cached.shape}, maxdiff {diff}")
            all_ok = False
        checked += len(cached)
    check(all_ok, f"every word re-cuts bit-identical from its raw CSV", f"{checked} trials")


# -------------------------------------------------------- cross-cache --------

def audit_cross(caches):
    print("\n=== cross-cache")
    (n1, h1), (n2, h2) = caches
    shared = set(h1) & set(h2)
    check(not shared, f"{n1} and {n2} share no trial", f"{len(shared)} shared" if shared else "")

    # The digit caches must be untouched by this work.
    for d in ("harshith", "omar"):
        p = C.CACHE_DIR / f"{d}.npz"
        if not p.exists():
            check(False, f"{d}.npz present"); continue
        X, y, s, o, sp, _ = load_subject(d)
        exp = {"harshith": 994, "omar": None}[d]
        if exp:
            check(len(y) == exp, f"{d}.npz still {exp} trials", f"{len(y)}")
        else:
            check(len(y) > 0, f"{d}.npz readable", f"{len(y)} trials")
        check(np.isfinite(X).all(), f"{d}.npz no NaN/Inf")
        # digit caches must still use the DIGIT label space
        check(set(y.tolist()) <= set(C.CLASS_IDX.values()), f"{d}.npz labels are digit indices")


def main():
    print("=" * 74)
    print("WORD CACHE INTEGRITY AUDIT")
    print("=" * 74)
    hashes = []
    for name in C.WORD_SUBJECTS:
        audit_source_tree(name)
        X, y, sess, order, split, meta, h = audit_cache(name)
        audit_recut(name, meta, X, y, sess, order, split)
        hashes.append((name, h))
    audit_cross(hashes)
    print("\n" + "=" * 74)
    if FAILS:
        print(f"{len(FAILS)} CHECK(S) FAILED:")
        for f in FAILS:
            print(f"  - {f}")
        return 1
    print("ALL CHECKS PASSED — no corruption, no duplication, provenance verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
