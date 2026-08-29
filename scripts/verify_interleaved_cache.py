"""Assert that cache/<subject>.npz really is a confound-free interleaved cache.

    python scripts/verify_interleaved_cache.py v_words

Every check is an assertion, not a printout to be eyeballed: the point of the
interleaved recording is that `session` and `y` are INDEPENDENT, and that is a
property worth failing on rather than reading off a table.

Counts sealed rows; never reads X[test].
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emg_pipeline import config as C
from emg_pipeline.dataset import load_subject


def verify(name):
    X, y, sess, order, split, meta = load_subject(name)
    words = C.WORD_CLASSES
    n_sess = len(np.unique(sess))
    ok = True

    print(f"\n== {name}: X={X.shape}  {n_sess} sessions  "
          f"{len(np.unique(y))} classes  chance={100/len(np.unique(y)):.1f}%")

    # --- 1. ten classes, ~100 trials each ---------------------------------
    print(f"\n{'word':6}{'train':>7}{'test':>6}{'total':>7}   per-session counts")
    for w in words:
        i = C.WORD_CLASS_IDX[w]; m = y == i
        per = [int(((sess == s) & m).sum()) for s in range(n_sess)]
        print(f"{w:6}{int((split[m]=='train').sum()):7d}"
              f"{int((split[m]=='test').sum()):6d}{int(m.sum()):7d}   {per}")
        assert m.sum() >= 90, f"{w}: only {m.sum()} trials"
    print(f"{'TOTAL':6}{int((split=='train').sum()):7d}"
          f"{int((split=='test').sum()):6d}{len(y):7d}"
          f"   ({100*(split=='test').sum()/len(y):.1f}% sealed)")

    # --- 2. session ids distinguish the ten recordings --------------------
    print(f"\n{'sess':>5}{'trials':>8}{'words':>7}{'train':>7}{'test':>6}  folder")
    for s in range(n_sess):
        m = sess == s
        md = meta[str(s)]
        print(f"{s:5d}{int(m.sum()):8d}{len(set(y[m].tolist())):7d}"
              f"{int((split[m]=='train').sum()):7d}{int((split[m]=='test').sum()):6d}"
              f"  {md['folder']}")
        assert len(set(y[m].tolist())) == len(words), \
            f"session {s} holds {len(set(y[m].tolist()))} words, not {len(words)}"
    assert len({meta[str(s)]['markers']['csv'] for s in range(n_sess)}) == n_sess, \
        "two session ids point at the same CSV"

    # --- 3. THE point of the redesign: session tells you nothing about word
    tab = np.zeros((n_sess, len(words)), int)
    for s, c in zip(sess, y):
        tab[s, c] += 1
    # chi-square of independence between session and word
    exp = tab.sum(1, keepdims=True) * tab.sum(0, keepdims=True) / tab.sum()
    chi2 = float(((tab - exp) ** 2 / exp).sum())
    dof = (n_sess - 1) * (len(words) - 1)
    # Cramer's V: 0 = session and word are independent, 1 = session IS the word.
    v = float(np.sqrt(chi2 / (tab.sum() * min(n_sess, len(words)) - 1)))
    print(f"\nsession x word independence: chi2={chi2:.1f} (dof {dof})  "
          f"Cramer's V={v:.3f}")
    print("  (the pilot's one-word-per-session design scores V = 1.000 here)")
    assert v < 0.15, f"session still predicts word (V={v:.3f})"

    # --- 4. the seal is the time-tail of each session ---------------------
    for s in range(n_sess):
        idx = np.flatnonzero(sess == s)
        assert (np.diff(order[idx]) > 0).all(), f"session {s} not in time order"
        te = np.flatnonzero(split[idx] == "test")
        assert te.size and te.min() == len(idx) - te.size, \
            f"session {s}: sealed rows are not the tail"
    print(f"\nseal: last {C.TEST_FRAC:.0%} of every session, in time, in all "
          f"{n_sess} sessions  OK")

    # --- 5. markers, jitter, drops ----------------------------------------
    print(f"\n{'sess':>5}{'cues':>6}{'trials':>7}  {'markers':10}{'period':>8}"
          f"{'jitter':>8}{'imi thr':>9}{'drops':>7}  reasons")
    ledger = Counter()
    for s in range(n_sess):
        md = meta[str(s)]; mi = md["markers"]
        ledger.update({k: v for k, v in md["drops"].items() if v})
        shown = ", ".join(f"{k} {v}" for k, v in md["drops"].items() if v) or "none"
        print(f"{s:5d}{md['n_cues']:6d}{md['n_trials']:7d}  {mi['source']:10}"
              f"{mi['cue_period_s']:8.3f}{mi['jitter_measured_s']:8.3f}"
              f"{mi['imi_threshold_s']:9.3f}"
              f"{sum(md['drops'].values()):7d}  {shown}")
        assert mi["source"] == "recorded", f"session {s} markers are {mi['source']}"
        assert mi["packet_drops"] == 0, f"session {s} has packet drops"
        assert md["n_trials"] + sum(md["drops"].values()) == md["n_cues"]
    print(f"\ndrop ledger over all sessions: {dict(ledger)}")
    print(f"max sidecar-vs-CSV cue skew: "
          f"{max(meta[str(s)]['markers']['max_skew_samples'] for s in range(n_sess))} "
          f"samples")
    return ok


if __name__ == "__main__":
    for n in (sys.argv[1:] or list(C.INTERLEAVED_SUBJECTS)):
        verify(n)
    print("\nall checks passed")
