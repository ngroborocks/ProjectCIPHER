"""Module 9b — run every classical model on every feature set.

    python -m emg_pipeline.train_classical --subject harshith --mode blocked
    python -m emg_pipeline.train_classical --subject harshith --final-test --model svm_rbf --features hudgins
"""
import argparse, time
import numpy as np
from . import config as C
from .dataset import train_test, folds
from .features import FEATURE_SETS, Riemann
from .classical import make, MODELS
from .evaluate import metrics, summarize, print_cm, save, permutation_chance


def featurize(name, Xtr, Xte):
    if name == "riemann":
        r = Riemann().fit(Xtr); return r.transform(Xtr), r.transform(Xte)
    f = FEATURE_SETS[name]; return f(Xtr), f(Xte)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="harshith")
    ap.add_argument("--mode", default="blocked", choices=["blocked", "session", "stratified"])
    ap.add_argument("--features", nargs="+", default=["hudgins", "hudgins+ar", "bandpower", "riemann"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--perm", type=int, default=0, help="n permutations for chance level (hudgins+lda)")
    ap.add_argument("--final-test", action="store_true")
    ap.add_argument("--model", default="svm_rbf"); ap.add_argument("--feature", default="hudgins")
    a = ap.parse_args()
    (X, y, s, o, sp), (Xte, yte, _, _, _), meta = train_test(a.subject)
    classes = np.unique(y)
    names = C.WORD_CLASSES if a.subject in C.WORD_LABEL_SUBJECTS else C.CLASSES
    labels = [names[c] for c in classes]
    print(f"{a.subject}: train={X.shape} test={Xte.shape} classes={labels}  chance={100/len(classes):.1f}%\n")
    results = {}
    for fn in a.features:
        for mn in a.models:
            t0 = time.time(); fm = []
            for tr, te in folds(y, s, o, a.mode, split=sp):
                Ftr, Fte = featurize(fn, X[tr], X[te])
                m = make(mn, len(classes)).fit(Ftr, y[tr])
                fm.append(metrics(y[te], m.predict(Fte), labels=classes))
            S = summarize(fm); results[f"{fn}/{mn}"] = S
            print(f"  {fn:11} {mn:11} acc={S['acc'][0]*100:5.1f}±{S['acc'][1]*100:4.1f}%  f1={S['f1'][0]:.3f}  prec={S['precision'][0]:.3f}  rec={S['recall'][0]:.3f}  ({time.time()-t0:.0f}s)")
    if a.perm:
        def fp(Ftr, ytr, Fte): return make("lda", len(classes)).fit(Ftr, ytr).predict(Fte)
        F = FEATURE_SETS["hudgins"](X)
        p95, pm = permutation_chance(fp, F, y, folds(y, s, o, a.mode, split=sp), a.perm)
        print(f"\n  permutation chance (hudgins/lda, {a.perm} shuffles): mean={pm*100:.1f}%  95th={p95*100:.1f}%")
        results["permutation_chance"] = {"mean": pm, "p95": p95}
    save(C.RESULTS_DIR / f"classical_{a.subject}_{a.mode}.json", results)
    if a.final_test:
        Ftr, Fte = featurize(a.feature, X, Xte)
        m = make(a.model, len(classes)).fit(Ftr, y)
        r = metrics(yte, m.predict(Fte), labels=classes)
        print(f"\nSEALED TEST {a.feature}/{a.model}: acc={r['acc']*100:.1f}% f1={r['f1']:.3f}"); print_cm(np.array(r["cm"]), labels)
        save(C.RESULTS_DIR / f"classical_{a.subject}_TEST.json", r)


if __name__ == "__main__":
    main()
