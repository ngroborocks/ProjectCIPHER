"""Word pilot: sweep, confound control and cross-subject transfer -> results/WORDS_PILOT.md

    python scripts/words_pilot.py

Reads cache/harshith_words.npz and cache/b_words.npz (scripts/build_words_cache.py).
Everything within a subject runs on the TRAIN portion only, through
dataset.folds(..., split=) so the sealed-split guard is structural. --final-test
is never invoked on a word subject; the sealed word rows are counted, never read.

The one exception is the cross-subject arm, which evaluates on ALL of the test
subject's trials: that subject contributed nothing to training and no choice was
made on them, so their sealed rows carry no selection pressure and are not spent.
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
from emg_pipeline.dataset import load_subject, train_test, folds
from emg_pipeline.io_brainflow import read_brainflow_csv
from emg_pipeline.filters import emg_filter
from emg_pipeline.epoching import cut
from emg_pipeline.features import FEATURE_SETS, Riemann, hudgins, burst_window
from emg_pipeline.classical import make, MODELS
from emg_pipeline.evaluate import metrics, summarize, permutation_chance

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_words_cache import sessions, session_markers

# Display names only, transcribed from docs/ELECTRODE_PLACEMENT.md. Ch N = Cyton
# input pin N; do not renumber.
CHANNELS = ["Zygomaticus major (R)", "Risorius (R)", "Masseter (R)",
            "Ant. digastric (R chin)", "Submental/suprahyoid (R)",
            "Levator labii sup. (L)", "Depressor anguli oris (L)",
            "Depressor labii inf. (L)"]

FEATURES = ["hudgins", "hudgins+ar", "bandpower", "riemann"]
# 'ensemble' is soft-voting over an RF and so is the one cell that moves between
# runs. It is reported, but excluded from "best model" so a lucky draw cannot
# take the headline slot.
NONDETERMINISTIC = {"ensemble"}


# ---------------------------------------------------------------- data ------

def subset(name, words):
    """(X, y, session, order, split) for a word subject, restricted to `words`."""
    X, y, s, o, sp, meta = load_subject(name)
    want = {C.WORD_CLASS_IDX[w] for w in words}
    m = np.isin(y, list(want))
    return X[m], y[m], s[m], o[m], sp[m], meta


def train_rows(name, words):
    X, y, s, o, sp, meta = subset(name, words)
    t = sp == "train"
    return X[t], y[t], s[t], o[t], sp[t], meta


def present_words(name):
    _, y, _, _, _, _ = load_subject(name)
    return [w for w in C.WORD_CLASSES if (y == C.WORD_CLASS_IDX[w]).any()]


def featurize(fname, Xtr, Xte):
    if fname == "riemann":
        r = Riemann().fit(Xtr); return r.transform(Xtr), r.transform(Xte)
    f = FEATURE_SETS[fname]; return f(Xtr), f(Xte)


# --------------------------------------------------------------- step 1 -----

def counts_table(name):
    """Per-word train/test counts and QC drops. Counts sealed rows, never reads them."""
    X, y, s, o, sp, meta = load_subject(name)
    rows = []
    for w in C.WORD_CLASSES:
        i = C.WORD_CLASS_IDX[w]; m = y == i
        if not m.any():
            rows.append({"word": w, "train": 0, "test": 0, "total": 0, "cues": 0,
                         "qc": {}, "drops": {}, "period_s": None, "segments": 0, "source": "-", "note": "no usable session"})
            continue
        md = meta[w]; mk = md["markers"]
        rows.append({"word": w, "train": int((sp[m] == "train").sum()),
                     "test": int((sp[m] == "test").sum()), "total": int(m.sum()),
                     "cues": mk["n_cues"],
                     "period_s": mk["cue_period_s"],
                     "skew": mk["max_skew_samples"],
                     "control_markers": mk["n_control_markers"],
                     "segments": mk["n_segments"],
                     "source": mk["source"],
                     "drops": md["drops"],
                     "qc": md["qc_dropped"], "note": ""})
    return rows, int((sp == "train").sum()), int((sp == "test").sum())


# --------------------------------------------------------------- step 2 -----

def sweep(name, words, perm=200, models=MODELS):
    """Blocked-CV feature x model sweep on the TRAIN portion of `words`."""
    X, y, s, o, sp, _ = train_rows(name, words)
    classes = np.array([C.WORD_CLASS_IDX[w] for w in words])
    print(f"\n{name} [{len(words)} words]: train={X.shape}  chance={100/len(words):.1f}%")
    out = {}
    for fn in FEATURES:
        for mn in models:
            t0 = time.time(); fm = []
            for tr, te in folds(y, s, o, "blocked", split=sp):
                Ftr, Fte = featurize(fn, X[tr], X[te])
                m = make(mn, len(classes)).fit(Ftr, y[tr])
                fm.append(metrics(y[te], m.predict(Fte), labels=classes))
            S = summarize(fm); out[f"{fn}/{mn}"] = S
            print(f"  {fn:11} {mn:11} acc={S['acc'][0]*100:5.1f}±{S['acc'][1]*100:4.1f}%"
                  f"  f1={S['f1'][0]:.3f}  ({time.time()-t0:.0f}s)")
    best = max((k for k in out if k.split("/")[1] not in NONDETERMINISTIC),
               key=lambda k: out[k]["acc"][0])
    print(f"  best (deterministic models only): {best}  {out[best]['acc'][0]*100:.1f}%")
    res = {"best": best, "cells": out, "chance": 100 / len(words),
           "n_train": int(len(y)), "words": list(words)}
    if perm:
        def fp(Ftr, ytr, Fte): return make("lda", len(classes)).fit(Ftr, ytr).predict(Fte)
        F = FEATURE_SETS["hudgins"](X)
        p95, pm = permutation_chance(fp, F, y, folds(y, s, o, "blocked", split=sp), perm)
        print(f"  permutation chance (hudgins/lda, {perm} shuffles): mean={pm*100:.1f}%  95th={p95*100:.1f}%")
        res["permutation"] = {"mean": pm, "p95": p95, "n": perm}
    return res


# --------------------------------------------------------------- step 3 -----

def load_window(name, words, window, dc_only=False):
    """confound.load_window() for a word subject.

    Transcribed from emg_pipeline/confound.py: same windows, same hudgins/LDA,
    same head-truncation seal. Only the session discovery and the cue times
    differ -- one word per session, cue times from the sidecar (see
    build_words_cache) instead of C.CLASSES + repair().
    """
    root = C.DATA_ROOT / C.SUBJECTS[name]
    found = {}
    for p, word, side, cues in sessions(root):
        if word in found and len(cues) <= len(found[word][2]):
            continue
        found[word] = (p, side, cues)
    X, y, s, o, sp = [], [], [], [], []
    for w in words:
        if w not in found:
            continue
        p, side, cues = found[w]
        sid = C.WORD_CLASS_IDX[w]
        mk, rec, _ = session_markers(p, side)
        xf = emg_filter(rec.signals)
        ep, kept = cut(xf, mk, window)
        if len(ep) < 50:
            print(f"  {w:6}: only {len(ep)} epochs fit {window}, skipping"); continue
        lab_all = np.full(len(ep), "train", dtype="<U5")
        n = int(len(ep) * (1 - C.TEST_FRAC)); lab_all[n:] = "test"
        ep = ep[:n]                                            # respect the sealed split
        sp.append(lab_all[:len(ep)])
        if dc_only:
            raw = rec.signals
            L = ep.shape[2]
            X.append(np.asarray([np.r_[raw[:, m:m + L].mean(1), raw[:, m:m + L].std(1)]
                                 for m in kept[:n]]))
        else:
            X.append(hudgins(ep))
        y += [sid] * n; s += [sid] * n; o += list(range(n))
    return (np.concatenate(X), np.array(y), np.array(s), np.array(o), np.concatenate(sp))


def confound(name, words):
    print(f"\n{name}: confound control, blocked CV, hudgins+LDA")
    out = {}
    for key, label, win, dc in (
            ("burst", f"BURST {list(C.BURST)} (real model)", C.BURST, False),
            ("rest",  f"REST  {list(C.REST)} (should be ~chance)", C.REST, False),
            ("dc",    "DC-only mean/std (pure session fingerprint)", C.BURST, True)):
        F, y, s, o, sp = load_window(name, words, win, dc)
        accs = [metrics(y[te], make("lda").fit(F[tr], y[tr]).predict(F[te]))["acc"]
                for tr, te in folds(y, s, o, "blocked", split=sp)]
        out[key] = float(np.mean(accs))
        print(f"  {label:46} {np.mean(accs)*100:5.1f}%")
    out["burst_minus_rest"] = out["burst"] - out["rest"]
    out["chance"] = 1.0 / len(words)
    return out


# --------------------------------------------------------------- step 4 -----

def cross(src, dst, words, recentre=False):
    """Train on src's TRAIN portion; evaluate on ALL of dst's trials.

    dst contributed nothing to training and nothing was selected on it, so its
    sealed rows carry no selection pressure -- this does not spend dst's test
    split. recentre standardises each subject's features with that subject's
    OWN mean/sd (unsupervised, no labels) before the model, the usual remedy
    for per-subject electrode-offset and gain differences.
    """
    Xtr, ytr, _, _, _, _ = train_rows(src, words)
    Xte, yte, _, _, _, _ = subset(dst, words)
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
        # One-sided binomial test against the 1/n_words chance rate. Cross-subject
        # accuracies land near chance, so "above chance" has to be argued, not eyed.
        n, p0 = len(yte), 1.0 / len(words)
        k = int(round(r["acc"] * n))
        r["p_binom"] = float(binomtest(k, n, p0, alternative="greater").pvalue)
        out[f"{fn}/{mn}"] = r
        print(f"  {src:15} -> {dst:15} {fn:11} {mn:9} acc={r['acc']*100:5.1f}%"
              f"  f1={r['f1']:.3f}  p={r['p_binom']:.3g}")
    out["_n_train"] = int(len(ytr)); out["_n_test"] = int(len(yte))
    out["_chance"] = 1.0 / len(words)
    return out


# --------------------------------------------------------------- step 5 -----

def top2_channels(name, words):
    """Per word, the 2 channels that separate it best from the other words.

    Cohen's d on log burst RMS, one word vs the rest, TRAIN rows only.
    """
    X, y, _, _, _, _ = train_rows(name, words)
    rms = np.log(np.sqrt((burst_window(X) ** 2).mean(2)) + 1e-9)   # (n, 8)
    rows = []
    for w in words:
        m = y == C.WORD_CLASS_IDX[w]
        a, b = rms[m], rms[~m]
        sd = np.sqrt(((m.sum() - 1) * a.var(0, ddof=1) +
                      ((~m).sum() - 1) * b.var(0, ddof=1)) / (len(rms) - 2))
        d = (a.mean(0) - b.mean(0)) / (sd + 1e-9)
        rank = np.argsort(-np.abs(d))[:2]
        rows.append({"word": w, "ch": [int(r) + 1 for r in rank],
                     "d": [float(d[r]) for r in rank]})
    return rows


# ---------------------------------------------------------------- report ----

def fmt_cm(cm, words):
    head = "| true \\ pred | " + " | ".join(w[:4] for w in words) + " |"
    sep = "|---" * (len(words) + 1) + "|"
    body = [f"| **{words[i]}** | " + " | ".join(str(int(v)) for v in row) + " |"
            for i, row in enumerate(cm)]
    return "\n".join([head, sep] + body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perm", type=int, default=200)
    ap.add_argument("--out", default=str(C.RESULTS_DIR / "WORDS_PILOT.md"))
    a = ap.parse_args()

    R = {}
    ten = list(C.WORD_CLASSES)
    nine = [w for w in ten if w != "Eat"]

    print("=" * 78); print("STEP 1  cache contents, sealed split")
    for n in C.WORD_SUBJECTS:
        rows, ntr, nte = counts_table(n)
        R[n] = {"counts": rows, "n_train": ntr, "n_test": nte}
        print(f"\n{n}: train={ntr} test={nte} ({100*nte/(ntr+nte):.1f}% sealed)")
        for r in rows:
            shown = ", ".join(f"{k} {v}" for k, v in r.get("drops", {}).items() if v) or "none"
            print(f"  {r['word']:6} cues={r['cues']:4d} seg={r.get('segments',0)} "
                  f"train={r['train']:4d} test={r['test']:3d}  drops: {shown}")

    print("\n" + "=" * 78); print("STEP 2  classical sweep (blocked CV, TRAIN portion only)")
    R["sweep"] = {
        "harshith_words@10": sweep("harshith_words", ten, a.perm),
        "harshith_words@9":  sweep("harshith_words", nine, a.perm),
        "b_words@10":        sweep("b_words", ten, a.perm),
    }
    for key, (name, words) in (("harshith_words@10", ("harshith_words", ten)),
                               ("harshith_words@9", ("harshith_words", nine)),
                               ("b_words@10", ("b_words", ten))):
        R["sweep"][key]["cm_words"] = words

    print("\n" + "=" * 78); print("STEP 3  confound control")
    R["confound"] = {n: confound(n, ten) for n in C.WORD_SUBJECTS}
    R["confound"]["harshith_words@9"] = confound("harshith_words", nine)

    print("\n" + "=" * 78); print("STEP 4  cross-subject transfer (ALL of the test subject's trials)")
    R["cross"] = {}
    for words, tag in ((ten, "@10"), (nine, "@9")):
        for src, dst in (("b_words", "harshith_words"), ("harshith_words", "b_words")):
            print(f"\n  [{len(words)} words] raw features")
            R["cross"][f"{src}->{dst}{tag}"] = cross(src, dst, words)
            print(f"  [{len(words)} words] per-subject recentred features")
            R["cross"][f"{src}->{dst}{tag}+rc"] = cross(src, dst, words, recentre=True)

    print("\n" + "=" * 78); print("STEP 5  per-word top-2 channels")
    R["top2"] = {}
    for n in C.WORD_SUBJECTS:
        R["top2"][n] = top2_channels(n, ten)
        print(f"\n{n}")
        for r in R["top2"][n]:
            print(f"  {r['word']:6} Ch{r['ch'][0]} ({r['d'][0]:+.2f}), Ch{r['ch'][1]} ({r['d'][1]:+.2f})")

    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(R, indent=1, default=float))
    print(f"\nraw results -> {out.with_suffix('.json')}")
    return R


if __name__ == "__main__":
    main()
