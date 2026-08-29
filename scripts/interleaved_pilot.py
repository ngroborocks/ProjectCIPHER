"""Confound control, per-word channels and cross-subject transfer for the
INTERLEAVED word subject -> results/V_INTERLEAVED.json

    python scripts/interleaved_pilot.py --perm 200

The classical sweep itself is NOT here: with a session id that is a recording
rather than a word, `python -m emg_pipeline.train_classical --subject v_words
--mode {blocked,session}` is finally the right command, and it is the one run.
This script covers the parts that have no module entry point:

  * the confound control, which emg_pipeline/confound.py cannot run because it
    enumerates C.CLASSES and discovers one file per class;
  * cross-subject transfer against the one-word-per-session pilot subjects;
  * per-word top-2 channels.

Everything within a subject runs on the TRAIN portion only, through
dataset.folds(..., split=), so the sealed-split guard is structural.
--final-test is never invoked. The sealed rows are counted, never read.

The one exception is the cross-subject arm, which evaluates on ALL of the test
subject's trials: that subject contributed nothing to training and no choice was
made on them, so their sealed rows carry no selection pressure and are not spent.
This is the pilot's rule, unchanged, so the numbers are comparable.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emg_pipeline import config as C
from emg_pipeline.dataset import load_subject, folds
from emg_pipeline.filters import emg_filter
from emg_pipeline.epoching import cut
from emg_pipeline.features import FEATURE_SETS, Riemann, hudgins, burst_window
from emg_pipeline.classical import make
from emg_pipeline.evaluate import metrics
from emg_pipeline.qc import measure_jitter_s, trial_mask
from emg_pipeline.marker_repair import cue_segments, segment_of

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_interleaved_cache as BIC
import build_words_cache as BWC

# Display names only, transcribed from docs/ELECTRODE_PLACEMENT.md. Ch N = Cyton
# input pin N; do not renumber.
CHANNELS = ["Zygomaticus major (R)", "Risorius (R)", "Masseter (R)",
            "Ant. digastric (R chin)", "Submental/suprahyoid (R)",
            "Levator labii sup. (L)", "Depressor anguli oris (L)",
            "Depressor labii inf. (L)"]


# ---------------------------------------------------------------- data ------

def rows(name, split_want=None):
    X, y, s, o, sp, meta = load_subject(name)
    if split_want is None:
        return X, y, s, o, sp, meta
    m = sp == split_want
    return X[m], y[m], s[m], o[m], sp[m], meta


def featurize(fname, Xtr, Xte):
    if fname == "riemann":
        r = Riemann().fit(Xtr); return r.transform(Xtr), r.transform(Xte)
    f = FEATURE_SETS[fname]; return f(Xtr), f(Xte)


# ------------------------------------------------------- confound control ---

def load_window(name, window, dc_only=False):
    """confound.load_window() for the interleaved subject.

    Same three windows, same hudgins/LDA, same sealing rule as everywhere else.
    What differs from emg_pipeline/confound.py is only session discovery and the
    cue times: a session is a RECORDING holding all ten words, and the trials are
    the exact set build_interleaved_cache keeps, re-cut at this window with this
    window's own QC pass.

    Returns features, word labels, RECORDING ids, order, split. Note `y` and `s`
    are now different quantities -- in the one-word-per-session pilot they were
    the same array, which is the whole confound.
    """
    root = C.DATA_ROOT / C.SUBJECTS[name]
    X, y, s, o, sp = [], [], [], [], []
    for sid, (p, side, cues) in enumerate(BIC.sessions(root)):
        mk, label_of, rec, _ = BIC.session_markers(p, side)
        xf = emg_filter(rec.signals)
        ep, kept = cut(xf, mk, window)
        segs = cue_segments(rec)
        period_s = float(np.median(np.diff(kept))) / C.SR if len(kept) > 1 else float("nan")
        keep, _, _ = trial_mask(ep, kept, xf, rec.packet_drop_idx,
                                segment=segment_of(kept, segs),
                                cue_period_s=period_s,
                                cue_jitter_s=measure_jitter_s(kept))
        ep, kept = ep[keep], kept[keep]
        lab = np.array([C.WORD_CLASS_IDX[label_of[int(m)]] for m in kept])
        # sealing rule, transcribed from dataset.build_subject()
        n_test = int(round(C.TEST_FRAC * len(ep)))
        n = len(ep) - n_test
        sp.append(np.full(n, "train", dtype="<U5"))
        if dc_only:
            raw = rec.signals; L = ep.shape[2]; off = int(window[0] * C.SR)
            X.append(np.asarray([np.r_[raw[:, m + off:m + off + L].mean(1),
                                       raw[:, m + off:m + off + L].std(1)]
                                 for m in kept[:n]]))
        else:
            X.append(hudgins(ep[:n]))
        y += lab[:n].tolist(); s += [sid] * n; o += list(range(n))
    return (np.concatenate(X), np.array(y), np.array(s), np.array(o),
            np.concatenate(sp))


def confound(name, modes=("blocked", "session")):
    print(f"\n{name}: confound control, hudgins+LDA")
    out = {}
    for key, label, win, dc in (
            ("burst", f"BURST {list(C.BURST)} (real model)", C.BURST, False),
            ("rest",  f"REST  {list(C.REST)} (should be ~chance)", C.REST, False),
            ("dc",    "DC-only mean/std (pure session fingerprint)", C.BURST, True)):
        F, y, s, o, sp = load_window(name, win, dc)
        out[key] = {}
        got = []
        for mode in modes:
            accs = [metrics(y[te], make("lda").fit(F[tr], y[tr]).predict(F[te]))["acc"]
                    for tr, te in folds(y, s, o, mode, split=sp)]
            out[key][mode] = {"acc": float(np.mean(accs)), "sd": float(np.std(accs))}
            got.append(f"{mode} {np.mean(accs)*100:5.1f}%")
        out[key]["n"] = int(len(y))
        print(f"  {label:46} " + "   ".join(got))
    for mode in modes:
        out.setdefault("burst_minus_rest", {})[mode] = (
            out["burst"][mode]["acc"] - out["rest"][mode]["acc"])
    out["chance"] = 1.0 / len(C.WORD_CLASSES)
    return out


# ------------------------------------------------------- cross-subject ------

def _words_present(name):
    _, y, _, _, _, _ = load_subject(name)
    return [w for w in C.WORD_CLASSES if (y == C.WORD_CLASS_IDX[w]).any()]


def cross(src, dst, recentre=False):
    """Train on src's TRAIN portion; evaluate on ALL of dst's trials.

    Identical in rule to scripts/words_pilot.py cross(), so the V numbers sit
    beside the pilot's on the same footing.
    """
    words = [w for w in _words_present(src) if w in _words_present(dst)]
    Xtr, ytr, _, _, _, _ = rows(src, "train")
    Xte, yte, _, _, _, _ = rows(dst)
    keep_tr = np.isin(ytr, [C.WORD_CLASS_IDX[w] for w in words])
    keep_te = np.isin(yte, [C.WORD_CLASS_IDX[w] for w in words])
    Xtr, ytr, Xte, yte = Xtr[keep_tr], ytr[keep_tr], Xte[keep_te], yte[keep_te]
    classes = np.array([C.WORD_CLASS_IDX[w] for w in words])
    out = {}
    for fn, mn in (("hudgins", "lda"), ("hudgins", "svm_rbf"),
                   ("hudgins+ar", "lda"), ("riemann", "lda"), ("riemann", "lda9+svm")):
        Ftr, Fte = featurize(fn, Xtr, Xte)
        if recentre:
            Ftr = (Ftr - Ftr.mean(0)) / (Ftr.std(0) + 1e-9)
            Fte = (Fte - Fte.mean(0)) / (Fte.std(0) + 1e-9)
        m = make(mn, len(classes)).fit(Ftr, ytr)
        r = metrics(yte, m.predict(Fte), labels=classes)
        n, p0 = len(yte), 1.0 / len(words)
        r["p_binom"] = float(binomtest(int(round(r["acc"] * n)), n, p0,
                                       alternative="greater").pvalue)
        out[f"{fn}/{mn}"] = r
        print(f"  {src:15} -> {dst:15} {fn:11} {mn:9} acc={r['acc']*100:5.1f}%"
              f"  f1={r['f1']:.3f}  p={r['p_binom']:.3g}")
    out["_n_train"] = int(len(ytr)); out["_n_test"] = int(len(yte))
    out["_chance"] = 1.0 / len(words); out["_words"] = words
    return out


# ------------------------------------------------------------ channels ------

def top2_channels(name):
    """Per word, the 2 channels that separate it best from the other words.

    Cohen's d on log burst RMS, one word vs the rest, TRAIN rows only.
    """
    X, y, _, _, _, _ = rows(name, "train")
    rms = np.log(np.sqrt((burst_window(X) ** 2).mean(2)) + 1e-9)
    out = []
    for w in C.WORD_CLASSES:
        m = y == C.WORD_CLASS_IDX[w]
        if not m.any():
            continue
        a, b = rms[m], rms[~m]
        sd = np.sqrt(((m.sum() - 1) * a.var(0, ddof=1) +
                      ((~m).sum() - 1) * b.var(0, ddof=1)) / (len(rms) - 2))
        d = (a.mean(0) - b.mean(0)) / (sd + 1e-9)
        rank = np.argsort(-np.abs(d))[:2]
        out.append({"word": w, "ch": [int(r) + 1 for r in rank],
                    "d": [float(d[r]) for r in rank]})
    return out


# ------------------------------------------------- per-session accuracy -----

def per_session(name, feature="riemann", model="lda9+svm"):
    """Leave-one-session-out accuracy, session by session.

    The spread across held-out recordings is the thing --mode session is
    actually measuring, and a mean +/- sd hides it.
    """
    X, y, s, o, sp, _ = rows(name, "train")
    classes = np.unique(y)
    out = []
    for tr, te in folds(y, s, o, "session", n_splits=len(np.unique(s)), split=sp):
        Ftr, Fte = featurize(feature, X[tr], X[te])
        m = make(model, len(classes)).fit(Ftr, y[tr])
        r = metrics(y[te], m.predict(Fte), labels=classes)
        held = sorted({int(v) for v in s[te]})
        out.append({"held_out": held, "n": int(len(te)), "acc": float(r["acc"]),
                    "f1": float(r["f1"])})
        print(f"  held-out session {held}  n={len(te):3d}  acc={r['acc']*100:5.1f}%"
              f"  f1={r['f1']:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="v_words")
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "V_INTERLEAVED.json"))
    a = ap.parse_args()
    R = {"subject": a.subject}

    print("=" * 78); print("STEP 3  confound control -- THE key result")
    t0 = time.time()
    R["confound"] = confound(a.subject)
    R["confound_pilot"] = {}
    for n in C.WORD_SUBJECTS:            # the one-word-per-session comparison
        R["confound_pilot"][n] = None    # taken from results/WORDS_PILOT.json

    print("\n" + "=" * 78); print("STEP 3b  leave-one-session-out, session by session")
    R["per_session"] = per_session(a.subject)

    print("\n" + "=" * 78); print("STEP 5  cross-subject transfer")
    R["cross"] = {}
    for src, dst in ((a.subject, "harshith_words"), ("harshith_words", a.subject),
                     (a.subject, "b_words"), ("b_words", a.subject)):
        print(f"\n  raw features")
        R["cross"][f"{src}->{dst}"] = cross(src, dst)
        print(f"  per-subject recentred features")
        R["cross"][f"{src}->{dst}+rc"] = cross(src, dst, recentre=True)

    print("\n" + "=" * 78); print("STEP 6  per-word top-2 channels")
    R["top2"] = top2_channels(a.subject)
    for r in R["top2"]:
        print(f"  {r['word']:6} Ch{r['ch'][0]} ({r['d'][0]:+.2f}), "
              f"Ch{r['ch'][1]} ({r['d'][1]:+.2f})")

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1, default=float))
    print(f"\n({time.time()-t0:.0f}s)  raw results -> {out}")
    return R


if __name__ == "__main__":
    main()
