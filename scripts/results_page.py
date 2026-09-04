"""Render results/RESULTS.html, the ten-minute reviewer brief, from results/*.json.

    python scripts/results_page.py                      # writes results/RESULTS.html
    python scripts/results_page.py --fragment out.html  # also a head-less copy for hosting

Every number on the page is read from a results JSON (or from config.py for
acquisition constants); nothing is typed by hand. Reads only summaries and
counts; never opens a cache or an epoch. Rerun it after any results JSON
changes.
"""
import argparse
import json
import sys
from datetime import date
from html import escape
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emg_pipeline import config as C

WORDS = C.WORD_CLASSES
TITLE = "CIPHER Results Brief"


# ---------------------------------------------------------------- data ------

def load(name):
    p = C.RESULTS_DIR / name
    if not p.exists():
        sys.exit(f"missing {p}; every number on the page comes from results/*.json")
    return json.loads(p.read_text(encoding="utf-8"))


def cm_total(cm):
    return int(sum(sum(r) for r in cm))


def best_deterministic(sweep):
    """Best feature/model cell in a train_classical sweep, ensemble excluded
    (it soft-votes over a random forest and moves between runs)."""
    cells = {k: v for k, v in sweep.items()
             if k != "permutation_chance" and not k.endswith("/ensemble")}
    k = max(cells, key=lambda k: cells[k]["acc"][0])
    return k, cells[k]


def best_cross(d):
    cells = {k: v for k, v in d.items() if not k.startswith("_")}
    k = max(cells, key=lambda k: cells[k]["acc"])
    return k, cells[k]


# ------------------------------------------------------------- formatting ---

def pct(x, nd=1):
    return f"{100 * x:.{nd}f} %"


def pm(v):
    return f"{100 * v[0]:.1f} ± {100 * v[1]:.1f} %"


def pts(x):
    return f"{100 * x:+.1f} pts"


def pval(p):
    return "p < 0.001" if p < 1e-3 else f"p = {p:.2g}"


def td(x, cls=""):
    c = f' class="{cls}"' if cls else ""
    return f"<td{c}>{x}</td>"


def table(head, rows, cls="", caption=None):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "\n".join("<tr>" + "".join(cells) + "</tr>" for cells in rows)
    cap = f"<caption>{caption}</caption>" if caption else ""
    return (f'<div class="tablewrap"><table class="{cls}">{cap}'
            f"<thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>")


# ----------------------------------------------------------------- page -----

def build():
    W = load("WORDS_PILOT.json")
    V = load("V_INTERLEAVED.json")
    DC = load("V_DC_DECOMPOSITION.json")
    T = load("WORDS_TRANSFER.json")
    cls_v = {m: load(f"classical_v_words_{m}.json") for m in ("blocked", "session")}
    cnn_v = {m: load(f"cnn_lstm_v_words_{m}.json") for m in ("blocked", "session")}
    conf_digit = {s: load(f"confound_{s}.json") for s in ("harshith", "omar")}
    cls_d = {s: load(f"classical_{s}_blocked.json") for s in ("harshith", "omar")}
    cnn_d = {s: load(f"cnn_lstm_{s}_blocked.json") for s in ("harshith", "omar")}
    test = {(f, s): load(f"{f}_{s}_TEST.json")
            for f in ("classical", "cnn_lstm") for s in ("harshith", "omar")}
    sources = sorted(p.name for p in C.RESULTS_DIR.glob("*.json"))

    n_words = len(WORDS)
    n_ch = C.N_CH
    epoch_s = C.EPOCH[1] - C.EPOCH[0]
    titles = dict(C.WORD_SUBJECT_TITLES)

    # ---- dataset sizes, all derived from the JSONs ------------------------
    digit = {}
    for s in ("harshith", "omar"):
        n_train = cm_total(cls_d[s]["riemann/lda9+svm"]["cm"])
        n_test = cm_total(test[("classical", s)]["cm"])
        digit[s] = {"train": n_train, "test": n_test, "total": n_train + n_test,
                    "classes": len(test[("classical", s)]["cm"])}
    word = {s: {"train": W[s]["n_train"], "test": W[s]["n_test"],
                "total": W[s]["n_train"] + W[s]["n_test"],
                "sessions": sum(1 for r in W[s]["counts"] if r["total"]),
                "cues": sum(r["cues"] for r in W[s]["counts"])}
            for s in C.WORD_SUBJECTS}
    v_train = V["cross"]["v_words->harshith_words"]["_n_train"]
    v_total = V["cross"]["harshith_words->v_words"]["_n_test"]
    v_sessions = len(V["per_session"])
    v = {"train": v_train, "test": v_total - v_train, "total": v_total,
         "sessions": v_sessions}

    L = []
    A = L.append

    # ---- header -----------------------------------------------------------
    A(f'<header class="masthead">')
    A(f'<p class="eyebrow">ProjectCIPHER · reviewer brief · {date.today().isoformat()}</p>')
    A(f"<h1>Silent-speech decoding from facial EMG: what the numbers mean</h1>")
    A('<p class="lede">Ten minutes, seven sections, in the order a sceptic should read '
      'them. The confound comes before any accuracy, because it decides which '
      'accuracies may be quoted at all.</p>')
    A('<dl class="spec">'
      f"<div><dt>Amplifier</dt><dd>OpenBCI Cyton, BrainFlow CSV</dd></div>"
      f"<div><dt>Channels</dt><dd>{n_ch} bipolar facial sEMG</dd></div>"
      f"<div><dt>Sample rate</dt><dd>{C.SR} Hz</dd></div>"
      f"<div><dt>Passband</dt><dd>{C.BAND[0]:.0f}–{C.BAND[1]:.0f} Hz, notches at "
      f"{', '.join(f'{f:.0f}' for f in C.NOTCHES)} Hz</dd></div>"
      f"<div><dt>Trial</dt><dd>{C.EPOCH[0]:.1f}–{C.EPOCH[1]:.1f} s after the cue "
      f"({C.EPOCH_LEN} samples)</dd></div>"
      f"<div><dt>Sealed test</dt><dd>last {C.TEST_FRAC:.0%} of every session, in time</dd></div>"
      "</dl>")
    A("</header>")

    # ---- 1. problem + hardware ---------------------------------------------
    A('<section id="problem"><h2><span class="num">1</span>The problem and the hardware</h2>')
    A(f"<p>When a person mouths a word without voicing it, the muscles of the face and "
      f"jaw still contract in the pattern of that word. {n_ch} surface electrode pairs on "
      f"the face record those contractions as {n_ch} voltage traces at {C.SR} samples per "
      f"second. The task is to read back <em>which</em> digit (0–9) or which of "
      f"{n_words} words was articulated, from the {epoch_s:.1f} s of signal that follows "
      f"each on-screen cue.</p>")
    A("<p>The pipeline is deliberately plain: DC removal, mains notches and a "
      f"{C.BAND[0]:.0f}–{C.BAND[1]:.0f} Hz band-pass on the continuous recording; epoching "
      "at the cue markers; per-trial quality control; then either hand-crafted features "
      "(time-domain, autoregressive, band power, Riemannian covariance) into classical "
      "classifiers, or the raw epoch into a small CNN-LSTM. Every model is evaluated by "
      "cross-validation on the first "
      f"{1 - C.TEST_FRAC:.0%} of each session; the last {C.TEST_FRAC:.0%} is sealed at "
      "build time and a structural guard raises if a sealed trial ever reaches a fold.</p>")
    A("</section>")

    # ---- 2. datasets --------------------------------------------------------
    A('<section id="datasets"><h2><span class="num">2</span>Four datasets</h2>')
    rows = [
        [td("Harshith, digits"), td("Harshith"), td(f"{digit['harshith']['classes']} digits, "
            "<strong>one digit per session</strong>"),
         td(digit["harshith"]["classes"], "n"), td(f"{digit['harshith']['train']} + "
            f"{digit['harshith']['test']} = {digit['harshith']['total']}", "n"),
         td("folder name; four sessions had no markers and their cue grid was "
            "reconstructed from the EMG envelope")],
        [td("Omar, digits"), td("Omar"), td(f"{digit['omar']['classes']} usable digits, one per "
            "session"), td(digit["omar"]["classes"], "n"),
         td(f"{digit['omar']['train']} + {digit['omar']['test']} = {digit['omar']['total']}", "n"),
         td("folder name")],
    ]
    for s in C.WORD_SUBJECTS:
        w = word[s]
        rows.append([td(f"{titles[s]}, words"), td(titles[s]),
                     td(f"{n_words} words, <strong>one word per session</strong>, "
                        f"{w['cues']} cues over {w['sessions']} sessions"),
                     td(w["sessions"], "n"), td(f"{w['train']} + {w['test']} = {w['total']}", "n"),
                     td("sidecar <code>.cues.json</code> per session; folder names never read")])
    rows.append([td("V, interleaved words"), td("V"),
                 td(f"{n_words} words <strong>shuffled inside every session</strong>, "
                    "jittered cue interval"),
                 td(v["sessions"], "n"), td(f"{v['train']} + {v['test']} = {v['total']}", "n"),
                 td("sidecar label per cue, cross-checked against the marker code the "
                    "hardware wrote")])
    A(table(["dataset", "subject", "protocol", "sessions", "trials (train + sealed)",
             "labels from"], rows))
    A("<p class=\"note\">Trial counts are what survived quality control. Every dataset "
      "shares one cache format and one sealing rule, so the same training commands run "
      "on all of them.</p>")
    A("</section>")

    # ---- 3. THE CONFOUND ----------------------------------------------------
    A('<section id="confound" class="warn"><h2><span class="num">3</span>Read this first: '
      "the session confound</h2>")
    A("<p>In the digit recordings and in the first word recordings, <strong>every class was "
      "its own recording session</strong>. Electrodes were re-seated between sessions, so "
      "each session carries its own DC offset and gain on every channel. A classifier that "
      "learns to recognise the <em>session</em> therefore scores perfectly on the "
      "<em>class</em> without decoding a single articulation.</p>")
    A("<p>The control that measures this runs the same classifier (Hudgins features, LDA, "
      "the same blocked folds) on three inputs: the <strong>burst</strong> window the real "
      f"model uses ({C.BURST[0]:.1f}–{C.BURST[1]:.1f} s after the cue); a <strong>rest</strong> "
      f"window {C.REST[0]:.1f}–{C.REST[1]:.1f} s after the cue, where nothing is being said "
      "and the honest answer is chance; and <strong>DC-only</strong>, the per-channel mean "
      "and standard deviation of the raw, unfiltered signal, which contains no muscle "
      "waveform at all.</p>")
    rows = []
    for s, label, design in (("harshith", "Harshith", "digits, one per session"),
                             ("omar", "Omar", "digits, one per session")):
        c = conf_digit[s]
        rows.append([td(label), td(design), td(pct(c["chance"]), "n"),
                     td(pct(c["burst"]["acc"]), "n"), td(pct(c["rest"]["acc"]), "n"),
                     td(f"<strong>{pct(c['dc']['acc'])}</strong>", "n bad"),
                     td(pts(c["burst_minus_rest"]), "n")])
    for s in C.WORD_SUBJECTS:
        c = W["confound"][s]
        rows.append([td(titles[s]), td("words, one per session"), td(pct(c["chance"]), "n"),
                     td(pct(c["burst"]), "n"), td(pct(c["rest"]), "n"),
                     td(f"<strong>{pct(c['dc'])}</strong>", "n bad"),
                     td(pts(c["burst_minus_rest"]), "n")])
    A(table(["subject", "design", "chance", "burst window", "rest window (no speech)",
             "DC-only (no waveform)", "burst − rest"], rows,
            caption="Confound control, Hudgins + LDA, blocked 5-fold CV on the train portion"))
    hw, bw = W["confound"]["harshith_words"], W["confound"]["b_words"]
    hd, od = conf_digit["harshith"], conf_digit["omar"]
    A('<div class="callout">')
    A(f"<p><strong>Per-channel DC offset alone identifies the digit {pct(hd['dc']['acc'])} "
      f"and {pct(od['dc']['acc'])} of the time, and the word {pct(hw['dc'])} and "
      f"{pct(bw['dc'])} of the time.</strong> A rest window a full second after the "
      f"articulation has finished still scores {pct(hd['rest']['acc'])}–{pct(bw['rest'])} "
      f"against a {pct(hw['chance'], 0)}–{pct(hd['chance'], 0)} chance rate.</p>")
    A("<p>Consequently <strong>no within-subject accuracy from these four datasets can be "
      "quoted as silent-speech decoding performance</strong>. That includes the sealed "
      "digit test below, which was run once and honestly: the sealed block is the tail of "
      "the <em>same</em> sessions, so it inherits the same electrode offsets as the "
      "training block. A held-out split controls for over-fitting; it cannot control for a "
      "confound present in both halves.</p>")
    A("</div>")
    rows = []
    for s, label in (("harshith", "Harshith"), ("omar", "Omar")):
        rows.append([td(label), td("Riemannian tangent space + LDA(9) → SVM"),
                     td(pm(cls_d[s]["riemann/lda9+svm"]["acc"]), "n"),
                     td(pct(test[("classical", s)]["acc"]), "n"),
                     td(pct(1 / digit[s]["classes"]), "n")])
        rows.append([td(""), td("CNN-LSTM"), td(pm(cnn_d[s]["acc"]), "n"),
                     td(pct(test[("cnn_lstm", s)]["acc"]), "n"),
                     td(pct(1 / digit[s]["classes"]), "n")])
    A(table(["subject", "model", "CV, train portion", "sealed test, once", "chance"], rows,
            cls="muted", caption="Digit results, recorded for completeness and NOT "
            "quotable as decoding accuracy"))
    hs, bs = W["sweep"]["harshith_words@10"], W["sweep"]["b_words@10"]
    A(f"<p>The word pilot's within-subject sweep tells the same story: best cells of "
      f"{pm(hs['cells'][hs['best']]['acc'])} (Harshith) and "
      f"{pm(bs['cells'][bs['best']]['acc'])} (B), both upper bounds inflated by session "
      f"identity. The fix is a recording design, not a model: interleave every class inside "
      f"every session. That is dataset V.</p>")
    A("</section>")

    # ---- 4. V interleaved ---------------------------------------------------
    cv = V["confound"]
    A('<section id="interleaved"><h2><span class="num">4</span>Subject V: all ten words '
      "interleaved in every session</h2>")
    A(f"<p>{v['sessions']} sessions, each holding all {n_words} words in shuffled order with "
      "a jittered cue interval. Session identity now says nothing about the word, and a "
      "verifier asserts that independence at build time. Two cross-validation protocols are "
      "reported: <strong>blocked</strong> (temporal folds inside each session, the digit "
      "protocol) and <strong>session</strong> (hold out a whole recording the model has "
      "never seen, the honest one).</p>")
    rows = []
    for key, label, what in (("burst", "burst window", "the signal the real model sees"),
                             ("rest", "rest window", "no speech in it; should be chance"),
                             ("dc", "DC-only", "mean + sd per channel, no waveform")):
        good = key != "burst"
        rows.append([td(f"<strong>{label}</strong>"), td(what),
                     td(pct(cv[key]["blocked"]["acc"]), "n good" if good else "n"),
                     td(pct(cv[key]["session"]["acc"]), "n good" if good else "n"),
                     td(pct(W["confound"]["harshith_words"][key]), "n bad" if good else "n"),
                     td(pct(W["confound"]["b_words"][key]), "n bad" if good else "n")])
    rows.append([td("<strong>burst − rest</strong>"), td("the margin speech has to explain"),
                 td(pts(cv["burst_minus_rest"]["blocked"]), "n"),
                 td(pts(cv["burst_minus_rest"]["session"]), "n"),
                 td(pts(W["confound"]["harshith_words"]["burst_minus_rest"]), "n"),
                 td(pts(W["confound"]["b_words"]["burst_minus_rest"]), "n")])
    rows.append([td("chance"), td(""), td(pct(cv["chance"]), "n"), td(pct(cv["chance"]), "n"),
                 td(pct(W["confound"]["harshith_words"]["chance"]), "n"),
                 td(pct(W["confound"]["b_words"]["chance"]), "n")])
    A(table(["probe", "what it sees", "V · blocked", "V · session",
             "pilot Harshith", "pilot B"], rows,
            caption=f"The same three probes on V (n = {cv['burst']['n']} epochs for burst and "
                    f"DC, {cv['rest']['n']} for rest) beside the one-word-per-session pilot"))
    A(f"<p>DC-only collapses from {pct(W['confound']['harshith_words']['dc'])} / "
      f"{pct(W['confound']['b_words']['dc'])} to {pct(cv['dc']['blocked']['acc'])} / "
      f"{pct(cv['dc']['session']['acc'])}, and the rest window falls to "
      f"{pct(cv['rest']['blocked']['acc'])} / {pct(cv['rest']['session']['acc'])}, i.e. "
      f"chance. What remains in the DC probe is loudness, not offset:</p>")
    mean_only, sd_only = ("mean only (pure electrode offset)", "sd only (raw burst amplitude)")
    pil = DC["_pilot_harshith"]
    rows = []
    for k, label in (("mean+sd (as reported)", "mean + sd, as reported"),
                     (mean_only, "mean only: pure electrode offset"),
                     (sd_only, "sd only: raw burst amplitude")):
        rows.append([td(label), td(pct(DC[k]["blocked"]), "n"), td(pct(DC[k]["session"]), "n"),
                     td(pct(pil[k]), "n")])
    A(table(["DC feature", "V · blocked", "V · session", "pilot Harshith"], rows))
    A(f"<p>Mean-only, the electrode baseline, scores {pct(pil[mean_only])} in the pilot and "
      f"{pct(DC[mean_only]['blocked'])} / {pct(DC[mean_only]['session'])} here, which is "
      "chance. The sd-only remainder is how loud the burst was: a crude but genuine "
      "property of the utterance.</p>")

    A("<h3>Accuracy under the honest protocol</h3>")
    kb, cb = best_deterministic(cls_v["blocked"])
    ks, cs = best_deterministic(cls_v["session"])
    rows = [[td(f"best classical, blocked pick (<code>{kb}</code>)"),
             td(pm(cb["acc"]), "n"),
             td(pm(cls_v["session"][kb]["acc"]), "n"),
             td(pts(cls_v["session"][kb]["acc"][0] - cb["acc"][0]), "n")]]
    if ks != kb:
        rows.append([td(f"best classical, session pick (<code>{ks}</code>)"),
                     td(pm(cls_v["blocked"][ks]["acc"]), "n"), td(pm(cs["acc"]), "n"),
                     td(pts(cs["acc"][0] - cls_v["blocked"][ks]["acc"][0]), "n")])
    rows.append([td(f"<strong>CNN-LSTM</strong> ({cnn_v['session']['config']['seeds']} seeds × folds)"),
                 td(f"<strong>{pm(cnn_v['blocked']['acc'])}</strong>", "n"),
                 td(f"<strong>{pm(cnn_v['session']['acc'])}</strong>", "n"),
                 td(pts(cnn_v["session"]["acc"][0] - cnn_v["blocked"]["acc"][0]), "n")])
    pc = cls_v["session"]["permutation_chance"]
    rows.append([td("permutation chance (labels shuffled, Hudgins + LDA)"),
                 td(pct(cls_v["blocked"]["permutation_chance"]["p95"]) + " at p95", "n"),
                 td(pct(pc["p95"]) + " at p95", "n"), td("")])
    A(table(["model", "blocked", "session (unseen recording held out)", "session − blocked"],
            rows, caption=f"{n_words} words, chance {pct(cv['chance'])}, train portion only; "
            "ensemble excluded from best-cell picks because it is not reproducible run to run"))
    delta = cnn_v["session"]["acc"][0] - cnn_v["blocked"]["acc"][0]
    A(f"<p><strong>Holding out an entire unseen session costs the CNN-LSTM "
      f"{abs(100 * delta):.1f} points</strong> ({pm(cnn_v['blocked']['acc'])} → "
      f"{pm(cnn_v['session']['acc'])}), inside the seed spread either way. A model that had "
      "been riding session identity would collapse when the session became the held-out "
      "unit. This one does not.</p>")
    ps = sorted(V["per_session"], key=lambda r: r["held_out"])
    accs = [r["acc"] for r in ps]
    lo, hi = min(accs), max(accs)
    A('<div class="sessions"><p class="label">Leave-one-session-out, best classical model, '
      "one bar per held-out recording</p><ol class=\"bars\">")
    for r in ps:
        A(f'<li><span class="k">session {r["held_out"][0]}</span>'
          f'<span class="bar" style="--w:{100 * r["acc"]:.1f}%"></span>'
          f'<span class="v">{pct(r["acc"])}</span></li>')
    mean = sum(accs) / len(accs)
    A(f"</ol><p class=\"note\">Spread {pct(lo)}–{pct(hi)}, mean {pct(mean)} over "
      f"{len(ps)} recordings. No single session carries the result.</p></div>")
    A("</section>")

    # ---- 5. cross-subject ---------------------------------------------------
    A('<section id="cross"><h2><span class="num">5</span>Cross-subject transfer</h2>')
    A("<p>Train on one subject's train portion, evaluate on every trial of another. Session "
      "identity cannot help here, so this is the one comparison the pilot's design did not "
      "invalidate. <em>Recentred</em> standardises each subject's features on its own mean "
      "and sd, label-free, before the model. <em>p</em> is a one-sided binomial test against "
      "chance.</p>")
    rows = []
    def name(k):
        s = k.replace("+rc", "")
        src, dst = s.split("->")
        t = {**titles, "v_words": "V"}
        return f"{t[src]} → {t[dst]}"
    pilot_pairs = [("b_words->harshith_words@10", "b_words->harshith_words@10+rc"),
                   ("harshith_words->b_words@10", "harshith_words->b_words@10+rc")]
    for raw_k, rc_k in pilot_pairs:
        raw, rc = W["cross"][raw_k], W["cross"][rc_k]
        kr, br = best_cross(raw); kc, bc = best_cross(rc)
        rows.append([td(name(raw_k.replace("@10", ""))), td(f"{raw['_n_train']} → {raw['_n_test']}", "n"),
                     td(f"{pct(br['acc'])} <span class='m'>{kr}</span>", "n"), td(pval(br["p_binom"]), "n"),
                     td(f"{pct(bc['acc'])} <span class='m'>{kc}</span>", "n"), td(pval(bc["p_binom"]), "n")])
    seen = []
    for k in V["cross"]:
        base = k.replace("+rc", "")
        if base not in seen:
            seen.append(base)
    for base in seen:
        raw, rc = V["cross"][base], V["cross"][base + "+rc"]
        kr, br = best_cross(raw); kc, bc = best_cross(rc)
        rows.append([td(name(base)), td(f"{raw['_n_train']} → {raw['_n_test']}", "n"),
                     td(f"{pct(br['acc'])} <span class='m'>{kr}</span>", "n"), td(pval(br["p_binom"]), "n"),
                     td(f"{pct(bc['acc'])} <span class='m'>{kc}</span>", "n"), td(pval(bc["p_binom"]), "n")])
    A(table(["direction", "n train → n test", "raw features, best cell", "p",
             "recentred, best cell", "p"], rows,
            caption=f"{n_words} words, chance {pct(1 / n_words)}; best of five feature/model "
                    "pairs per direction"))
    allbest = [best_cross(d)[1]["acc"] for d in list(W["cross"].values()) + list(V["cross"].values())
               if "_chance" in d]
    A(f"<p>Every direction lands between {pct(min(allbest))} and {pct(max(allbest))} on "
      f"ten words: above chance, far below within-subject, and only reliably so once features "
      "are recentred. Ten words of silent speech do not survive a change of face. The decoder "
      "is subject-specific, and nothing on this page claims otherwise.</p>")
    A("</section>")

    # ---- 6. confusion matrix ------------------------------------------------
    cm = cnn_v["session"]["cm"]
    cfg = cnn_v["session"]["config"]
    A('<section id="cm"><h2><span class="num">6</span>Where V\'s decoder is wrong</h2>')
    A(f"<p>Confusion matrix of the CNN-LSTM in session mode, summed over "
      f"{cfg['seeds']} seeds × {v['sessions']} held-out sessions "
      f"({cm_total(cm)} predictions). Rows are the true word; shading is the share of that "
      "row.</p>")
    A('<div class="tablewrap"><table class="cm"><thead><tr><th>true \\ predicted</th>'
      + "".join(f"<th>{w}</th>" for w in WORDS) + "<th>recall</th></tr></thead><tbody>")
    for i, row in enumerate(cm):
        tot = sum(row) or 1
        cells = []
        for j, val in enumerate(row):
            f = val / tot
            cells.append(f'<td class="c{" diag" if i == j else ""}" '
                         f'style="--f:{f:.3f}" title="{WORDS[i]} → {WORDS[j]}: {val} ({100*f:.0f}%)">'
                         f'{val if val else "·"}</td>')
        A(f"<tr><th>{WORDS[i]}</th>" + "".join(cells) + f'<td class="n">{pct(row[i] / tot, 0)}</td></tr>')
    A("</tbody></table></div>")
    worst = min(range(n_words), key=lambda i: cm[i][i] / max(sum(cm[i]), 1))
    off = [(cm[i][j], i, j) for i in range(n_words) for j in range(n_words) if i != j]
    big = max(off)
    A(f"<p>The weakest word is <strong>{WORDS[worst]}</strong> "
      f"({pct(cm[worst][worst] / sum(cm[worst]), 0)} recall); the single largest confusion is "
      f"{WORDS[big[1]]} predicted as {WORDS[big[2]]} ({big[0]} of {sum(cm[big[1]])} trials). "
      "These are articulatory neighbours, which is the kind of error a decoder of speech "
      "should make and a decoder of sessions would not.</p>")
    A("</section>")

    # ---- 7. limitations + next steps ---------------------------------------
    ft = {s: T[s]["paired"] for s in C.WORD_SUBJECTS}
    f_lo = f"finetune-vs-scratch@{T['config']['fracs'][0]}"
    f_hi = f"finetune-vs-scratch@{T['config']['fracs'][-1]}"
    A('<section id="limits"><h2><span class="num">7</span>Limitations and next steps</h2>')
    A("<ul class=\"limits\">")
    A(f"<li><strong>One interleaved subject.</strong> The confound-free result rests on V "
      f"alone: {v['sessions']} sessions, {v['total']} trials. It needs to be repeated on at "
      "least two more people before it is a finding rather than a demonstration.</li>")
    A(f"<li><strong>Subject-specific.</strong> Cross-subject transfer tops out at "
      f"{pct(max(allbest))} on ten words. A usable device will need per-user calibration "
      "or far more subjects.</li>")
    A(f"<li><strong>Digit and pilot numbers are confounded</strong> and stay that way; no "
      "re-analysis rescues them. Re-record the digits interleaved before quoting anything "
      "about digits.</li>")
    A(f"<li><strong>No rest class.</strong> Every trial is a cued articulation. A deployable "
      "decoder must also recognise silence, and nothing here measures that.</li>")
    A(f"<li><strong>Sealed word tests are unspent.</strong> No <code>--final-test</code> has "
      "been run on any word subject; it stays that way until the model choice is frozen.</li>")
    A(f"<li><strong>Transfer learning is promising but measured on confounded data.</strong> "
      f"Initialising the CNN-LSTM from the digit checkpoint gained "
      f"{pts(ft['harshith_words'][f_lo]['mean_delta'])} (Harshith, {pval(ft['harshith_words'][f_lo]['p'])}) "
      f"and {pts(ft['b_words'][f_lo]['mean_delta'])} (B, {pval(ft['b_words'][f_lo]['p'])}) at "
      f"{T['config']['fracs'][0]:.0%} of the word data, shrinking to "
      f"{pts(ft['harshith_words'][f_hi]['mean_delta'])} and {pts(ft['b_words'][f_hi]['mean_delta'])} "
      "at full data. Re-test on interleaved recordings.</li>")
    A("</ul>")
    A("<p><strong>Next.</strong> Record two more interleaved-word subjects and one "
      "interleaved-digit session per digit subject with the cued recorder that now writes "
      "labels per cue; add a rest class; then freeze the model on session-mode CV and spend "
      "the sealed word tests exactly once. EEG fusion waits until the EMG arm stands on more "
      "than one person.</p>")
    A("</section>")

    A('<footer><p>Rendered by <code>scripts/results_page.py</code>; every figure above is '
      f"read from these files in <code>results/</code>: {', '.join(f'<code>{s}</code>' for s in sources)}. "
      "Acquisition constants come from <code>emg_pipeline/config.py</code>. Full reports: "
      "<code>results/V_INTERLEAVED.md</code>, <code>results/WORDS_PILOT.md</code>, "
      "<code>results/WORDS_TRANSFER.md</code>, <code>results/FINAL.md</code>.</p></footer>")
    return "\n".join(L)


CSS = r"""
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@112,500;112,700&family=Source+Sans+3:ital,wght@0,400;0,600;1,400&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
:root{
  --paper:#F3F5F7; --surface:#FFFFFF; --ink:#18222D; --ink-2:#4B5966; --rule:#CBD3DB;
  --accent:#245B8C; --accent-ink:#1C4A73; --bad:#9C3A2C; --bad-bg:#F6E7E3; --good:#2E6B4E; --good-bg:#E4F0E9;
  --warn-bg:#FBF3EC; --code-bg:#E8EDF1; --shade:#245B8C;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){
    --paper:#10161C; --surface:#161E26; --ink:#E6ECF1; --ink-2:#A3B0BC; --rule:#2F3B47;
    --accent:#7FB2E0; --accent-ink:#9CC5EA; --bad:#E08B7B; --bad-bg:#3A2420; --good:#8CCBA8; --good-bg:#1E332A;
    --warn-bg:#241C16; --code-bg:#1F2934; --shade:#7FB2E0;
  }
}
:root[data-theme="dark"]{
  --paper:#10161C; --surface:#161E26; --ink:#E6ECF1; --ink-2:#A3B0BC; --rule:#2F3B47;
  --accent:#7FB2E0; --accent-ink:#9CC5EA; --bad:#E08B7B; --bad-bg:#3A2420; --good:#8CCBA8; --good-bg:#1E332A;
  --warn-bg:#241C16; --code-bg:#1F2934; --shade:#7FB2E0;
}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);color:var(--ink);font-family:"Source Sans 3","Segoe UI",system-ui,sans-serif;font-size:17px;line-height:1.55}
.page{max-width:980px;margin:0 auto;padding:40px 24px 64px;display:flex;flex-direction:column;gap:44px}
p,li{max-width:70ch}
h1,h2,h3{font-family:Archivo,"Segoe UI",system-ui,sans-serif;font-stretch:112%;letter-spacing:-.01em;text-wrap:balance;margin:0}
h1{font-size:clamp(28px,4vw,40px);font-weight:700;line-height:1.12;max-width:22ch}
h2{font-size:24px;font-weight:700;line-height:1.2;display:flex;align-items:baseline;gap:14px;margin-bottom:10px}
h3{font-size:19px;font-weight:600;margin-top:22px;margin-bottom:6px}
.num{font-family:"IBM Plex Mono",ui-monospace,monospace;font-size:14px;font-weight:500;color:var(--accent);letter-spacing:.08em}
.eyebrow,.label{font-family:"IBM Plex Mono",ui-monospace,monospace;font-size:12px;letter-spacing:.1em;text-transform:uppercase;color:var(--ink-2);margin:0 0 12px}
.masthead{display:flex;flex-direction:column;gap:18px;padding-bottom:28px;border-bottom:2px solid var(--ink)}
.lede{font-size:19px;color:var(--ink-2);margin:0}
.spec{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px 22px;margin:8px 0 0;padding:16px 0 0;border-top:1px solid var(--rule)}
.spec div{display:flex;flex-direction:column;gap:2px}
.spec dt{font-family:"IBM Plex Mono",ui-monospace,monospace;font-size:11px;letter-spacing:.1em;text-transform:uppercase;color:var(--ink-2)}
.spec dd{margin:0;font-size:15px;font-variant-numeric:tabular-nums}
section{display:flex;flex-direction:column;gap:12px}
section.warn{background:var(--warn-bg);border-left:4px solid var(--bad);padding:22px 26px;margin:0 -8px;border-radius:2px}
section.warn h2 .num{color:var(--bad)}
.callout{background:var(--surface);border:1px solid var(--rule);padding:16px 20px;display:flex;flex-direction:column;gap:10px;margin:4px 0}
.callout p{margin:0}
p{margin:0}
.note{font-size:15px;color:var(--ink-2)}
code{font-family:"IBM Plex Mono",ui-monospace,monospace;font-size:.86em;background:var(--code-bg);padding:1px 5px;border-radius:3px}
.tablewrap{overflow-x:auto;margin:6px 0}
table{border-collapse:collapse;width:100%;font-size:15px;background:var(--surface)}
caption{caption-side:top;text-align:left;font-size:13px;color:var(--ink-2);padding:0 0 8px;font-family:"IBM Plex Mono",ui-monospace,monospace;letter-spacing:.02em}
th,td{padding:8px 12px;border-bottom:1px solid var(--rule);text-align:left;vertical-align:top}
thead th{font-family:"IBM Plex Mono",ui-monospace,monospace;font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--ink-2);font-weight:500;border-bottom:2px solid var(--ink)}
td.n{font-family:"IBM Plex Mono",ui-monospace,monospace;font-variant-numeric:tabular-nums;font-size:14px;white-space:nowrap}
td.bad{color:var(--bad);background:var(--bad-bg)}
td.good{color:var(--good);background:var(--good-bg)}
table.muted td{color:var(--ink-2)}
.m{display:block;font-size:11px;color:var(--ink-2)}
.sessions{margin-top:10px}
.bars{list-style:none;margin:0;padding:0;display:grid;gap:5px;max-width:560px}
.bars li{display:grid;grid-template-columns:96px 1fr 62px;align-items:center;gap:10px;font-family:"IBM Plex Mono",ui-monospace,monospace;font-size:13px}
.bars .bar{display:block;height:12px;background:var(--rule);position:relative}
.bars .bar::after{content:"";position:absolute;inset:0;width:var(--w);background:var(--accent)}
.bars .v{text-align:right;font-variant-numeric:tabular-nums}
table.cm{width:auto;font-family:"IBM Plex Mono",ui-monospace,monospace;font-size:13px}
table.cm th{font-family:"IBM Plex Mono",ui-monospace,monospace;font-size:12px}
table.cm tbody th{text-align:left;font-weight:500;border-right:2px solid var(--ink)}
table.cm td.c{text-align:right;width:56px;font-variant-numeric:tabular-nums;color:var(--ink);
  background:color-mix(in srgb,var(--shade) calc(var(--f) * 80%),var(--surface))}
table.cm td.c.diag{font-weight:600}
table.cm td.n{border-left:2px solid var(--ink)}
@supports not (background:color-mix(in srgb,red,blue)){table.cm td.c{background:var(--surface)}}
.limits{margin:0;padding-left:20px;display:flex;flex-direction:column;gap:8px}
footer{border-top:1px solid var(--rule);padding-top:18px;font-size:13px;color:var(--ink-2);line-height:1.6}
footer p{max-width:none}
strong{font-weight:600}
@media (prefers-reduced-motion: no-preference){.bars .bar::after{transition:width .4s ease}}
</style>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fragment", default=None,
                    help="also write a head-less copy (title + style + body) for hosting")
    a = ap.parse_args()
    body = build()
    inner = f"<title>{TITLE}</title>\n{CSS}\n<main class=\"page\">\n{body}\n</main>\n"
    full = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f"<title>{TITLE}</title>\n{CSS}</head>\n<body>\n<main class=\"page\">\n{body}\n"
            "</main>\n</body>\n</html>\n")
    out = C.RESULTS_DIR / "RESULTS.html"
    out.write_text(full, encoding="utf-8")
    print(f"wrote {out}  ({len(full):,} bytes)")
    if a.fragment:
        Path(a.fragment).write_text(inner, encoding="utf-8")
        print(f"wrote {a.fragment}")


if __name__ == "__main__":
    main()
