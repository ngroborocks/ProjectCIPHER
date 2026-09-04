"""Digit-to-word transfer study for the CNN-LSTM -> results/WORDS_TRANSFER.json

Does pretraining the CNN-LSTM on digits help it decode words?

    python scripts/words_transfer.py --seeds 5

Three arms, identical folds, identical seeds, identical augmentation, so the
comparison is paired:

    scratch    Branch randomly initialised, everything trains.
               This is exactly what `train_deep.py` does today.
    finetune   Branch initialised from the digit checkpoint, everything trains.
    frozen     Branch initialised from the digit checkpoint and FROZEN (kept in
               eval() so BatchNorm running stats stay at their digit values and
               Branch dropout is off); only the head trains. Tests whether the
               digit feature extractor by itself carries word information.

The head is reinitialised in every arm: digit class identities carry no meaning
for words, so transferring `head.*` would be transferring noise.

The pretrained weights come from results/cnn_lstm_<subject>.pt, trained on DIGIT
trials only. No word trial took part in producing them, and every word arm runs
through dataset.folds(..., split=) on the TRAIN portion, so the sealed word
split is not involved. `harshith_words` is the matched-subject transfer (the
digit model is Harshith's); `b_words` is transfer across both task and subject.

The training loop below mirrors train_deep.fit() -- same optimiser, schedule,
loss, batch size, patience, and validation rule -- and imports train_deep's
augment() directly so the augmentation is literally the same code. It is
reimplemented here only because fit() always constructs a fresh CNNLSTM and
takes no hook for a pretrained or frozen Branch.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emg_pipeline import config as C
from emg_pipeline.dataset import load_subject, folds, Normalizer
from emg_pipeline.cnn_lstm import CNNLSTM
from emg_pipeline.train_deep import augment
from emg_pipeline.evaluate import metrics, summarize

ARMS = ("scratch", "finetune", "frozen")
PRETRAIN = {"harshith_words": "cnn_lstm_harshith.pt",
            "b_words": "cnn_lstm_harshith.pt"}


def build(arm, n_classes, ckpt, dev):
    """A CNNLSTM initialised for `arm`. Head is always fresh."""
    net = CNNLSTM(C.N_CH, n_classes).to(dev)
    if arm == "scratch":
        return net
    sd = torch.load(ckpt, map_location=dev)
    branch = {k[len("branch."):]: v for k, v in sd.items() if k.startswith("branch.")}
    net.branch.load_state_dict(branch, strict=True)   # raises on any key/shape mismatch
    if arm == "frozen":
        for p in net.branch.parameters():
            p.requires_grad = False
    return net


def fit(net, arm, Xtr, ytr, Xva, yva, epochs, seed, dev, bs=32, lr=1e-3, patience=20):
    """train_deep.fit()'s loop, with the net handed in rather than constructed."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    Xtr = torch.tensor(Xtr, device=dev); ytr = torch.tensor(ytr, device=dev)
    Xva = torch.tensor(Xva, device=dev); yva = torch.tensor(yva, device=dev)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        net.train()
        if arm == "frozen":
            net.branch.eval()          # keep digit BatchNorm stats and drop no units
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(Xtr), bs):
            b = perm[i:i + bs]
            xb = augment(Xtr[b], rng)
            opt.zero_grad(); lossf(net(xb), ytr[b]).backward(); opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            f1 = metrics(yva.cpu().numpy(), net(Xva).argmax(1).cpu().numpy())["f1"]
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state); net.eval()
    return net


def subsample(tr, sess, frac, seed):
    """A seeded subset of the training rows, `frac` of each session's rows."""
    if frac >= 1.0:
        return tr
    rng = np.random.default_rng(1000 + seed)
    keep = []
    for s_ in np.unique(sess[tr]):
        idx = tr[sess[tr] == s_]
        k = max(2, int(round(frac * len(idx))))
        keep.append(rng.choice(idx, size=min(k, len(idx)), replace=False))
    return np.sort(np.concatenate(keep))


def run(name, arms, fracs, seeds, epochs, dev):
    X, y, sess, order, split, _ = load_subject(name)
    t = split == "train"
    X, y, sess, order, split = X[t], y[t], sess[t], order[t], split[t]
    classes = np.unique(y); remap = {c: i for i, c in enumerate(classes)}
    y = np.vectorize(remap.get)(y)
    ckpt = C.RESULTS_DIR / PRETRAIN[name]
    print(f"\n=== {name}: {X.shape} train trials, {len(classes)} classes, "
          f"chance {100/len(classes):.1f}%  pretrain={ckpt.name}")

    fold_list = list(folds(y, sess, order, "blocked", split=split))
    out = {a: {f: [] for f in fracs} for a in arms}
    for k, (tr, te) in enumerate(fold_list):
        # validation = last 15% in time of each session in the training fold,
        # exactly as train_deep does it
        for frac in fracs:
            for seed in range(seeds):
                sub = subsample(tr, sess, frac, seed)
                va = np.zeros(len(sub), bool)
                for ss in np.unique(sess[sub]):
                    idx = np.flatnonzero(sess[sub] == ss)
                    idx = idx[np.argsort(order[sub][idx])]
                    va[idx[-max(1, int(0.15 * len(idx))):]] = True
                tr_i, va_i = sub[~va], sub[va]
                norm = Normalizer().fit(X[tr_i])
                for arm in arms:
                    t0 = time.time()
                    net = build(arm, len(classes), ckpt, dev)
                    net = fit(net, arm, norm.transform(X[tr_i]), y[tr_i],
                              norm.transform(X[va_i]), y[va_i], epochs, seed, dev)
                    with torch.no_grad():
                        pred = net(torch.tensor(norm.transform(X[te]), device=dev)).argmax(1).cpu().numpy()
                    m = metrics(y[te], pred, labels=range(len(classes)))
                    m["fold"] = k; m["seed"] = seed; m["n_train"] = int(len(tr_i))
                    out[arm][frac].append(m)
                    print(f"  fold {k} frac {frac:<4} seed {seed} {arm:9} "
                          f"acc={m['acc']*100:5.1f}%  f1={m['f1']:.3f}  ({time.time()-t0:.0f}s)")
    return out, [C.WORD_CLASSES[c] for c in classes]


def paired(a, b):
    """Paired t-test over matched (fold, seed) accuracies."""
    ka = {(m["fold"], m["seed"]): m["acc"] for m in a}
    kb = {(m["fold"], m["seed"]): m["acc"] for m in b}
    keys = sorted(set(ka) & set(kb))
    da = np.array([ka[k] for k in keys]); db = np.array([kb[k] for k in keys])
    d = db - da
    t, p = stats.ttest_rel(db, da)
    return {"n_pairs": len(keys), "mean_delta": float(d.mean()),
            "sd_delta": float(d.std(ddof=1)), "t": float(t), "p": float(p),
            "wins": int((d > 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", nargs="+", default=list(C.WORD_SUBJECTS))
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--fracs", nargs="+", type=float, default=[0.25, 0.5, 1.0])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device {dev}   arms={a.arms}   fracs={a.fracs}   seeds={a.seeds}")

    R = {"config": {"arms": a.arms, "fracs": a.fracs, "seeds": a.seeds,
                    "epochs": a.epochs, "device": dev}}
    for name in a.subjects:
        out, labels = run(name, a.arms, a.fracs, a.seeds, a.epochs, dev)
        R[name] = {"labels": labels,
                   "summary": {arm: {str(f): summarize(v) for f, v in d.items()}
                               for arm, d in out.items()},
                   "runs": {arm: {str(f): v for f, v in d.items()} for arm, d in out.items()}}
        R[name]["paired"] = {}
        for f in a.fracs:
            for arm in a.arms:
                if arm == "scratch":
                    continue
                R[name]["paired"][f"{arm}-vs-scratch@{f}"] = paired(out["scratch"][f], out[arm][f])

        print(f"\n  {name} summary (accuracy %, mean ± sd over {a.seeds} seeds × 5 folds)")
        print(f"    {'frac':<6}" + "".join(f"{arm:>16}" for arm in a.arms))
        for f in a.fracs:
            row = f"    {f:<6}"
            for arm in a.arms:
                s = R[name]["summary"][arm][str(f)]
                row += f"{100*s['acc'][0]:11.1f} ±{100*s['acc'][1]:3.1f}"
            print(row)
        for key, pv in R[name]["paired"].items():
            print(f"    {key:26} delta={100*pv['mean_delta']:+5.1f} pts  "
                  f"p={pv['p']:.3g}  wins {pv['wins']}/{pv['n_pairs']}")

    p = C.RESULTS_DIR / "WORDS_TRANSFER.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(R, indent=1, default=float))
    print(f"\nraw results -> {p}")


if __name__ == "__main__":
    main()
