"""Render results/WORDS_TRANSFER.md from results/WORDS_TRANSFER.json.

    python scripts/words_transfer_report.py

Read-only: it loads the finished run's JSON and formats it. No training, no
model construction, no cache access.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emg_pipeline import config as C

ARM_DESC = {
    "scratch":  ("random", "everything", "what `train_deep.py` does today"),
    "finetune": ("digit checkpoint", "everything", "pretrained, then adapted"),
    "frozen":   ("digit checkpoint", "head only", "digit features used as-is"),
}


def pct(x, d=1): return f"{100 * x:.{d}f}"


def bar(v, lo, hi, width=28):
    """A proportional bar for the fraction curve."""
    n = int(round(width * (v - lo) / (hi - lo))) if hi > lo else 0
    return "█" * max(n, 1)


def main():
    # The file is the product; the echo to stdout is a convenience. A console
    # that cannot encode a character (cp1252 on Windows, stdout piped) must not
    # turn a successful write into exit 1, so unencodable characters print as
    # '?' instead of raising after the .md is already on disk.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    jp = C.RESULTS_DIR / "WORDS_TRANSFER.json"
    R = json.loads(jp.read_text())
    cfg = R["config"]
    arms, fracs = cfg["arms"], cfg["fracs"]
    subs = [s for s in R if s != "config"]
    n_runs = sum(len(R[s]["runs"][a][str(f)]) for s in subs for a in arms for f in fracs)

    L = []
    A = L.append

    A("# Digit-pretrained vs from-scratch CNN-LSTM on the word data")
    A("")
    A("Rendered by `scripts/words_transfer_report.py` from `results/WORDS_TRANSFER.json`")
    A(f"({n_runs} training runs, already complete — nothing was retrained to produce this).")
    A("")

    # ------------------------------------------------------------------ setup
    A("## 1. What was compared")
    A("")
    A("Three arms of the same `cnn_lstm.CNNLSTM`, on identical folds, identical seeds and")
    A("identical augmentation, so every comparison is **paired**:")
    A("")
    A("| arm | `Branch` initialised from | trains | idea |")
    A("|---|---|---|---|")
    for a in arms:
        init, tr, idea = ARM_DESC[a]
        A(f"| `{a}` | {init} | {tr} | {idea} |")
    A("")
    A("The classification head is reinitialised in **every** arm — digit class identities")
    A("carry no meaning for words, so transferring `head.*` would transfer noise. In the")
    A("`frozen` arm the `Branch` is kept in `eval()` during training, so its BatchNorm running")
    A("statistics stay at their digit values and its dropout is off; it was verified")
    A("bit-identical after a real optimiser step. `frozen` trains 8 906 of the 100 266")
    A("parameters, so part of its deficit below is capacity, not transfer quality.")
    A("")
    A(f"**Protocol.** Blocked 5-fold CV on the TRAIN portion only, {cfg['seeds']} seeds per")
    A(f"fold, up to {cfg['epochs']} epochs with early stopping on validation macro-F1")
    A(f"(patience 20), AdamW + cosine + label smoothing, device `{cfg['device']}`. Validation")
    A("is the last 15 % in time of each session in the training fold. `Normalizer` is fit on")
    A("the training rows of each fold alone. Every arm went through")
    A("`dataset.folds(..., split=)`, so the sealed word split took no part; `--final-test` was")
    A("never invoked.")
    A("")
    A("**Pretraining source.** `results/cnn_lstm_harshith.pt`, trained on Harshith **digit**")
    A("trials only. No word trial contributed to it. For `harshith_words` this is transfer")
    A("across task; for `b_words` it is transfer across task **and** subject.")
    A("")

    # ------------------------------------------------------------ the warning
    A("## 2. Read this first — what these numbers are not")
    A("")
    A("Every word session in this dataset contains exactly one word, so \"which word\" and")
    A("\"which session\" are the same question. The confound control in `results/WORDS_PILOT.md`")
    A("measured the size of that: the raw electrode DC offset alone — a quantity containing no")
    A("muscle activity whatsoever — identifies the word **98.0 %** of the time for Harshith and")
    A("**98.3 %** for B.")
    A("")
    A("**All three arms sit on that same confound.** Every accuracy in this report is inflated")
    A("by session identity, and none of them may be quoted as word-decoding performance —")
    A("not the scratch baseline, not the pretrained one. What survives the confound is the")
    A("**difference between arms**: the three arms see exactly the same trials in exactly the")
    A("same folds, so the session fingerprint is equally available to all of them and cancels")
    A("in the comparison. Only the between-arm deltas below are interpretable, and even they")
    A("carry one caveat — a pretrained filter bank could in principle make it *easier* to lock")
    A("onto the session fingerprint rather than onto articulation, which this design cannot")
    A("separate. The test that settles it is interleaved recordings.")
    A("")

    # ------------------------------------------------------------ main tables
    A("## 3. Three-arm comparison")
    A("")
    A("Accuracy %, mean ± sd over seeds × folds. Chance is 10.0 % (10 words).")
    A("")
    for s in subs:
        S = R[s]["summary"]
        runs = R[s]["runs"]
        A(f"### {C.WORD_SUBJECT_TITLES[s]} — `{s}`")
        A("")
        A("| train data | trials/fold | " + " | ".join(f"`{a}`" for a in arms) + " |")
        A("|---|---|" + "---|" * len(arms))
        for f in fracs:
            nt = int(np.median([m["n_train"] for m in runs[arms[0]][str(f)]]))
            cells = " | ".join(
                f"{pct(S[a][str(f)]['acc'][0])} ± {pct(S[a][str(f)]['acc'][1])}" for a in arms)
            A(f"| {int(f*100)} % | {nt} | {cells} |")
        A("")
        A("Macro-F1 over the same runs:")
        A("")
        A("| train data | " + " | ".join(f"`{a}`" for a in arms) + " |")
        A("|---|" + "---|" * len(arms))
        for f in fracs:
            cells = " | ".join(f"{S[a][str(f)]['f1'][0]:.3f} ± {S[a][str(f)]['f1'][1]:.3f}"
                               for a in arms)
            A(f"| {int(f*100)} % | {cells} |")
        A("")

    # ------------------------------------------------------------ paired test
    A("## 4. Paired comparison against the scratch baseline")
    A("")
    A("Each pretrained run is matched to the scratch run on the **same fold and the same")
    A("seed**, and the difference is taken within that pair. `delta` is the mean paired")
    A("difference in accuracy points; `sd` is the spread of those per-pair differences — the")
    A("honest measure of how consistent the effect is. `wins` counts pairs where the arm beat")
    A("scratch. `p` is a two-sided paired t-test.")
    A("")
    for s in subs:
        P = R[s]["paired"]
        A(f"### {C.WORD_SUBJECT_TITLES[s]}")
        A("")
        A("| comparison | train data | delta (pts) | sd of pair deltas | wins | t | p |")
        A("|---|---|---|---|---|---|---|")
        for a in arms:
            if a == "scratch":
                continue
            for f in fracs:
                pv = P[f"{a}-vs-scratch@{f}"]
                sig = "**" if pv["p"] < 0.05 else ""
                A(f"| `{a}` vs `scratch` | {int(f*100)} % | {sig}{100*pv['mean_delta']:+.1f}{sig} | "
                  f"{100*pv['sd_delta']:.1f} | {pv['wins']}/{pv['n_pairs']} | {pv['t']:+.2f} | "
                  f"{sig}{pv['p']:.3g}{sig} |")
        A("")
    A("Bold marks p < 0.05. Note how large the pair-delta sd is relative to the mean: the")
    A("effect is a shift in a noisy distribution, not a clean separation, which is why the")
    A("`wins` column matters as much as the mean.")
    A("")

    # ------------------------------------------------------------ curve
    A("## 5. The data-fraction curve")
    A("")
    A("This is where the result lives. Accuracy against the amount of word training data:")
    A("")
    allv = [R[s]["summary"][a][str(f)]["acc"][0] for s in subs for a in arms for f in fracs]
    lo, hi = min(allv), max(allv)
    for s in subs:
        S = R[s]["summary"]
        A(f"**{C.WORD_SUBJECT_TITLES[s]}**")
        A("")
        A("```")
        A(f"{'data':>6}  {'arm':<9} {'acc':>6}")
        for f in fracs:
            for a in arms:
                v = S[a][str(f)]["acc"][0]
                A(f"{int(f*100):>5}%  {a:<9} {pct(v):>5}%  {bar(v, lo, hi)}")
            A("")
        A("```")
    A("")
    A("**Pretraining buys the most when word data is scarcest, and the advantage decays as")
    A("data accumulates.** The paired deltas trace it directly:")
    A("")
    A("| train data | " + " | ".join(C.WORD_SUBJECT_TITLES[s] for s in subs) + " |")
    A("|---|" + "---|" * len(subs))
    for f in fracs:
        cells = []
        for s in subs:
            pv = R[s]["paired"][f"finetune-vs-scratch@{f}"]
            star = "**" if pv["p"] < 0.05 else ""
            cells.append(f"{star}{100*pv['mean_delta']:+.1f} pts{star} (p={pv['p']:.2g})")
        A(f"| {int(f*100)} % | " + " | ".join(cells) + " |")
    A("")
    A("That is the classic transfer-learning shape: the pretrained filter bank is a head start")
    A("the model stops needing once it has enough of its own data. At full data the gain is")
    A("+3.3 pts (Harshith, p = 0.064) and +0.8 pts (B, p = 0.42) — neither significant.")
    A("")
    A("Two further readings:")
    A("")
    A("- **It transfers across subjects, not just across tasks.** B's arms were initialised")
    A("  from *Harshith's* digit checkpoint — different task and different person — and still")
    A("  gained +5.2 and +4.8 pts at the 25 % and 50 % points, both significant. Whatever the")
    A("  conv stack learned about facial EMG is not specific to one person's digits.")
    A("- **Frozen digit features are not enough.** `frozen` loses to `scratch` at every")
    A("  fraction for both subjects, by up to 33 points, and wins 0/25 pairs at full data. The")
    A("  backbone has to adapt; digit features alone do not encode words. Some of that gap is")
    A("  the 11× smaller trainable parameter count, so read it as \"insufficient\", not as a")
    A("  clean measure of feature quality.")
    A("")

    # ------------------------------------------------------------ conclusion
    A("## 6. Summary")
    A("")
    best = {}
    for s in subs:
        pv = R[s]["paired"]["finetune-vs-scratch@0.25"]
        best[s] = pv
    A("Initialising the CNN-LSTM from a digit-trained `Branch` gives a real but shrinking")
    A("advantage on the word task: about")
    A(f"{100*best[subs[0]]['mean_delta']:+.1f} points for {C.WORD_SUBJECT_TITLES[subs[0]]} and")
    A(f"{100*best[subs[1]]['mean_delta']:+.1f} points for {C.WORD_SUBJECT_TITLES[subs[1]]} at a quarter of the")
    A("training data, falling to nothing by the time the full set is available. Using the digit")
    A("features frozen is clearly worse than training from scratch. Because all three arms")
    A("share the one-word-per-session confound in equal measure, these between-arm differences")
    A("are the only quantities in this report that mean anything; the absolute accuracies are")
    A("not word-decoding performance and should not be quoted as such. The finding worth")
    A("carrying forward is the low-data gain, and it needs re-testing on interleaved")
    A("recordings before it can be trusted.")
    A("")
    A("---")
    A("")
    A("*Source run:* `python scripts/words_transfer.py --seeds 5 --fracs 0.25 0.5 1.0`  ")
    A("*This report:* `python scripts/words_transfer_report.py` (reads the JSON, retrains nothing)")

    md = "\n".join(L)
    out = C.RESULTS_DIR / "WORDS_TRANSFER.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print(md)
    print(f"\n[written to {out}]", file=sys.stderr)


if __name__ == "__main__":
    main()
