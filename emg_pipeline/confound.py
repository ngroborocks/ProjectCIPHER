"""Module 10b — is the accuracy decoding, or session identity?

Runs the same model on three windows. If REST and DC-only stay far above
chance the classifier is reading the session, not the digit.

Which sessions count is decided exactly as dataset.build_subject() decides it:
a class needs `min_trials` repaired markers and `min_trials` epochs that fit
inside the window, or it is skipped. Omar Zero and Omar Four are the reason --
both are long enough to survive discover() but yield no usable markers, so
without the guard cut() hands back an empty array and the run dies before it
prints a table.
"""
import numpy as np
from . import config as C
from .dataset import folds, discover, seal_split
from .filters import emg_filter
from .marker_repair import repair
from .epoching import cut
from .features import hudgins
from .classical import make
from .evaluate import metrics


def load_window(subject, window, dc_only=False, min_trials=50):
    root = C.DATA_ROOT / C.SUBJECTS[subject]
    recs = discover(root)             # once: it reads every CSV under the tree
    X, y, s, o, sp = [], [], [], [], []
    for sid, lab in enumerate(C.CLASSES):
        if lab not in recs: continue
        rec = recs[lab]; mk, minfo = repair(rec)
        if len(mk) < min_trials:      # same rule as dataset.build_subject()
            print(f"  {lab:6}: markers {minfo['source']} ({len(mk)}), skipping")
            continue
        xf = emg_filter(rec.signals)
        ep, kept = cut(xf, mk, window)
        if len(ep) < min_trials:      # too few cues leave room for this window
            print(f"  {lab:6}: only {len(ep)} epochs fit {window}, skipping")
            continue
        # Seal with the cache's own rule (dataset.seal_split: the last TEST_FRAC
        # of this session, in time) and keep only the head. The split labels
        # handed to folds() are the ones this truncation produces, so dropping
        # the truncation trips the guard instead of leaking silently.
        split = seal_split(np.full(len(ep), sid))
        n = int((split == "train").sum())
        ep = ep[:n]                                            # respect the sealed split
        sp.append(split[:n].astype("<U5"))
        if dc_only:
            raw = rec.signals[:, :]
            feats = [np.r_[raw[:, m:m + ep.shape[2]].mean(1), raw[:, m:m + ep.shape[2]].std(1)] for m in kept[:n]]
            X.append(np.asarray(feats))
        else:
            X.append(hudgins(ep))
        y += [C.CLASS_IDX[lab]] * n; s += [sid] * n; o += list(range(n))
    return (np.concatenate(X), np.array(y), np.array(s), np.array(o),
            np.concatenate(sp))


def cv(F, y, s, o, sp):
    accs = []
    for tr, te in folds(y, s, o, "blocked", split=sp):
        accs.append(metrics(y[te], make("lda").fit(F[tr], y[tr]).predict(F[te]))["acc"])
    return np.mean(accs)


if __name__ == "__main__":
    import argparse
    import json
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("subject", nargs="?", default="harshith")
    ap.add_argument("--json", action="store_true",
                    help="also write results/confound_<subject>.json, which "
                         "scripts/results_page.py reads")
    a = ap.parse_args()
    sub = a.subject
    print(f"{sub}: blocked CV, hudgins+LDA")
    out = {}
    for key, name, win, dc in (("burst", "BURST [0.2,1.2] (real model)", C.BURST, False),
                               ("rest", "REST  [3.0,4.0] (should be ~chance)", C.REST, False),
                               ("dc", "DC-only mean/std (pure session fingerprint)", C.BURST, True)):
        F, y, s, o, sp = load_window(sub, win, dc)
        acc = cv(F, y, s, o, sp)
        out[key] = {"acc": float(acc), "n": int(len(y))}
        print(f"  {name:46} {acc*100:5.1f}%")
    if a.json:
        out["burst_minus_rest"] = out["burst"]["acc"] - out["rest"]["acc"]
        out["chance"] = 1.0 / len(np.unique(y))
        out["model"] = "hudgins/lda, blocked 5-fold CV, train portion"
        p = C.RESULTS_DIR / f"confound_{sub}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=1))
        print(f"  -> {p}")
