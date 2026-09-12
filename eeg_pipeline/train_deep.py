"""EEG training loop for the CNN-LSTM — augmentation + early stopping.

Sibling of emg_pipeline.train_deep. Runs out of the box on the synthetic cache
so the whole chain is exercised before real EEG exists:

    python -m eeg_pipeline.dataset --synthetic synthetic   # build the cache once
    python -m eeg_pipeline.train_deep --subject synthetic   # train + CV

Against real data, build cache/eeg_<subject>.npz with dataset.build_from_epochs
and run the same command with --subject <subject>. Default CV mode is
'session' (GroupKFold) — the honest protocol the spec calls for once digits are
interleaved across sessions; 'blocked' is available while class == session.

Ablation switches, all off by default so the plain command stays the reported
configuration: --no-augment, --pool {mean,last,attn}, and --tag.
"""
import argparse, time
import numpy as np
import torch, torch.nn as nn
from . import config as C
from .dataset import train_test, folds, Normalizer
from .cnn_lstm import POOLS, CNNLSTM
from .evaluate import metrics, summarize, print_cm, save


def augment(x, rng):
    B, Cc, T = x.shape
    shift = int(rng.integers(-5, 6))          # +/-~40 ms at 128 Hz (spec §5.6)
    x = torch.roll(x, shift, dims=2)
    x = x * torch.empty(B, 1, 1, device=x.device).uniform_(0.8, 1.2)
    x = x + 0.05 * torch.randn_like(x)
    mask = (torch.rand(B, Cc, 1, device=x.device) > 0.1).float()   # channel dropout
    return x * mask


def fit(Xtr, ytr, Xva, yva, n_classes, epochs=100, bs=32, lr=1e-3, patience=20,
        seed=0, dev="cpu", verbose=False, augment_on=True, pool="mean"):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = CNNLSTM(Xtr.shape[1], n_classes, pool=pool).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    Xtr = torch.tensor(Xtr, device=dev); ytr = torch.tensor(ytr, device=dev)
    Xva = torch.tensor(Xva, device=dev); yva = torch.tensor(yva, device=dev)
    best, best_state, bad = -1, None, 0
    for ep in range(epochs):
        net.train(); perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(Xtr), bs):
            b = perm[i:i + bs]
            xb = augment(Xtr[b], rng) if augment_on else Xtr[b]
            opt.zero_grad(); loss = lossf(net(xb), ytr[b]); loss.backward(); opt.step()
        sch.step()
        net.eval()
        with torch.no_grad():
            pred = net(Xva).argmax(1)
        f1 = metrics(yva.cpu().numpy(), pred.cpu().numpy())["f1"]
        if f1 > best:
            best, bad, best_state = f1, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience: break
        if verbose and ep % 10 == 0: print(f"    ep{ep:3d} loss={loss.item():.3f} valF1={f1:.3f}")
    net.load_state_dict(best_state); net.eval()
    return net


def predict(net, X, dev="cpu"):
    with torch.no_grad():
        return net(torch.tensor(X, device=dev)).argmax(1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="synthetic")
    ap.add_argument("--mode", default="session", choices=["session", "blocked"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--final-test", action="store_true", help="train on all train data, evaluate on sealed test ONCE")
    ap.add_argument("--no-augment", action="store_true", help="ablation: train without augment()")
    ap.add_argument("--pool", default="mean", choices=POOLS, help="ablation: how Branch collapses the BiLSTM over time")
    ap.add_argument("--tag", default="", help="suffix for the results filename")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print("device", dev)
    (X, y, s, o, sp), (Xte, yte, ste, ote, _), meta = train_test(a.subject)
    if meta.get("synthetic"):
        print("  NOTE: synthetic placeholder cache - numbers are a pipeline smoke test, not EEG results")
    classes = np.unique(y); remap = {c: i for i, c in enumerate(classes)}
    y = np.vectorize(remap.get)(y); yte = np.vectorize(remap.get)(yte)
    labels = [C.CLASSES[c] for c in classes]
    print(f"augment={not a.no_augment}  pool={a.pool}  seeds={a.seeds}  "
          f"epoch_len={X.shape[2]}  mode={a.mode}  cache={C.CACHE_DIR}")
    t0 = time.time(); fm = []; fold_s = []
    for k, (tr, te) in enumerate(folds(y, s, o, a.mode, split=sp)):
        t_fold = time.time()
        # last 15% (in time) of each session in the training fold -> validation
        va = np.zeros(len(tr), bool)
        for ss in np.unique(s[tr]):
            idx = np.flatnonzero(s[tr] == ss); idx = idx[np.argsort(o[tr][idx])]
            va[idx[-max(1, int(0.15 * len(idx))):]] = True
        tr_i, va_i = tr[~va], tr[va]
        norm = Normalizer().fit(X[tr_i])
        for seed in range(a.seeds):
            t_seed = time.time()
            net = fit(norm.transform(X[tr_i]), y[tr_i], norm.transform(X[va_i]), y[va_i], len(classes),
                      a.epochs, seed=seed, dev=dev, augment_on=not a.no_augment, pool=a.pool)
            m = metrics(y[te], predict(net, norm.transform(X[te]), dev), labels=range(len(classes)))
            fm.append(m)
            print(f"  fold {k} seed {seed}: acc={m['acc']*100:.1f}% f1={m['f1']:.3f} ({time.time()-t_seed:.0f}s)")
        fold_s.append(time.time() - t_fold)
        print(f"  fold {k}: {fold_s[-1]:.0f}s wall clock for {a.seeds} seeds")
    total_s = time.time() - t0
    S = summarize(fm)
    S["fold_seconds"] = [round(v, 1) for v in fold_s]
    S["total_seconds"] = round(total_s, 1)
    S["config"] = {"augment": not a.no_augment, "pool": a.pool, "seeds": a.seeds,
                   "epochs": a.epochs, "mode": a.mode, "epoch_len": int(X.shape[2]),
                   "synthetic": bool(meta.get("synthetic")), "cache_dir": str(C.CACHE_DIR)}
    print(f"\nEEG CNN-LSTM {a.mode} CV: acc={S['acc'][0]*100:.1f}±{S['acc'][1]*100:.1f}%  "
          f"f1={S['f1'][0]:.3f}  ({total_s:.0f}s total; per fold {S['fold_seconds']})")
    print_cm(np.array(S["cm"]), labels)
    save(C.RESULTS_DIR / f"eeg_cnn_lstm_{a.subject}_{a.mode}{a.tag}.json", S)
    if a.final_test:
        va = np.zeros(len(y), bool)
        for ss in np.unique(s):
            idx = np.flatnonzero(s == ss); idx = idx[np.argsort(o[idx])]; va[idx[-int(0.15 * len(idx)):]] = True
        norm = Normalizer().fit(X[~va])
        net = fit(norm.transform(X[~va]), y[~va], norm.transform(X[va]), y[va], len(classes), a.epochs, dev=dev)
        m = metrics(yte, predict(net, norm.transform(Xte), dev), labels=range(len(classes)))
        print(f"\nSEALED TEST: acc={m['acc']*100:.1f}% f1={m['f1']:.3f}"); print_cm(np.array(m["cm"]), labels)
        save(C.RESULTS_DIR / f"eeg_cnn_lstm_{a.subject}_TEST.json", m)
        torch.save(net.state_dict(), C.RESULTS_DIR / f"eeg_cnn_lstm_{a.subject}.pt")


if __name__ == "__main__":
    main()
