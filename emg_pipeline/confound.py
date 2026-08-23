"""Module 10b — is the accuracy decoding, or session identity?

Runs the same model on three windows. If REST and DC-only stay far above
chance the classifier is reading the session, not the digit.
"""
import numpy as np
from . import config as C
from .dataset import train_test, folds, discover
from .io_brainflow import read_brainflow_csv
from .filters import emg_filter
from .marker_repair import repair
from .epoching import cut
from .features import hudgins, burst_window
from .classical import make
from .evaluate import metrics


def load_window(subject, window, dc_only=False):
    root = C.DATA_ROOT / C.SUBJECTS[subject]
    X, y, s, o = [], [], [], []
    for sid, lab in enumerate(C.CLASSES):
        recs = discover(root)
        if lab not in recs: continue
        rec = recs[lab]; mk, _ = repair(rec); xf = emg_filter(rec.signals)
        ep, kept = cut(xf, mk, window)
        n = int(len(ep) * (1 - C.TEST_FRAC)); ep = ep[:n]      # respect the sealed split
        if dc_only:
            raw = rec.signals[:, :]
            feats = [np.r_[raw[:, m:m + ep.shape[2]].mean(1), raw[:, m:m + ep.shape[2]].std(1)] for m in kept[:n]]
            X.append(np.asarray(feats))
        else:
            X.append(hudgins(ep))
        y += [C.CLASS_IDX[lab]] * n; s += [sid] * n; o += list(range(n))
    return np.concatenate(X), np.array(y), np.array(s), np.array(o)


def cv(F, y, s, o):
    accs = []
    for tr, te in folds(y, s, o, "blocked"):
        accs.append(metrics(y[te], make("lda").fit(F[tr], y[tr]).predict(F[te]))["acc"])
    return np.mean(accs)


if __name__ == "__main__":
    import sys
    sub = sys.argv[1] if len(sys.argv) > 1 else "harshith"
    print(f"{sub}: blocked CV, hudgins+LDA")
    for name, win, dc in (("BURST [0.2,1.2] (real model)", C.BURST, False),
                          ("REST  [3.0,4.0] (should be ~chance)", C.REST, False),
                          ("DC-only mean/std (pure session fingerprint)", C.BURST, True)):
        F, y, s, o = load_window(sub, win, dc)
        print(f"  {name:46} {cv(F, y, s, o)*100:5.1f}%")
