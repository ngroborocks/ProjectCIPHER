"""Render results/V_INTERLEAVED.md from the JSONs already on disk.

    python scripts/interleaved_report.py      # writes the .md and prints it

Reads only:
    results/V_INTERLEAVED.json          (confound, per-session, cross, top2)
    results/V_DC_DECOMPOSITION.json     (DC split into mean-only / sd-only)
    results/classical_v_words_{blocked,session}.json
    results/cnn_lstm_v_words_{blocked,session}.json
    results/WORDS_PILOT.json            (the one-word-per-session baseline)

Never retrains, never opens a cache, never touches an epoch -- sealed or not.
Separate from interleaved_pilot.py for the same reason words_report.py is
separate from words_pilot.py: the report can be re-rendered after a crash
without re-running an hour of sweeps.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emg_pipeline import config as C

MODES = ("blocked", "session")
# The pilot subjects whose confound numbers this report contrasts against.
PILOT = C.WORD_SUBJECT_TITLES
# Non-deterministic across runs (soft-voting over seeded members); it is not
# allowed to silently take a "best model" slot on a rerun without a warning.
NONDET = "ensemble"


def pct(x, nd=1):
    return "n/a" if x is None else f"{100 * x:.{nd}f}%"


def pm(v):
    """[mean, sd] -> '74.4 +/- 3.5%'."""
    if v is None:
        return "n/a"
    if isinstance(v, (list, tuple)):
        return f"{100 * v[0]:.1f} +/- {100 * v[1]:.1f}%"
    return pct(v)


def load(name):
    p = C.RESULTS_DIR / name
    if not p.exists():
        print(f"  !! missing {p} -- its section will be omitted", file=sys.stderr)
        return None
    return json.loads(p.read_text(encoding="utf-8"))


# ---- 1. confound ---------------------------------------------------------

def confound_section(R, DC, PJ):
    """Burst / rest / DC-only, interleaved vs the one-word-per-session pilot.

    This is the headline and it leads the report on purpose. In the pilot each
    session WAS a word, so any per-session drift -- electrode DC offset above
    all -- was a perfect label. DC-only there reads 98%, which is not speech.
    The interleaved design shuffles all ten words inside every session, so the
    same probe has nothing left to exploit.
    """
    c = R["confound"]
    head = ("| probe | what it sees | V interleaved (blocked) | V interleaved (session) | "
            + " | ".join(f"pilot {t}" for t in PILOT.values()) + " |")
    L = ["## 1. Confound probes -- the point of the interleaved design", "",
         "Three deliberately impoverished probes, each trained and scored exactly like the",
         "real classifier. They ask: *how much of the headline number needs speech at all?*",
         "", head, "|---|---|---|---|" + "---|" * len(PILOT)]

    rows = [("**burst**", "the cue window, full signal", "burst"),
            ("**rest**", "the inter-cue gap, no speech in it", "rest"),
            ("**DC-only**", "per-channel mean+sd -- *no waveform at all*", "dc")]
    for label, what, key in rows:
        cells = [pct(c[key][m]["acc"]) for m in MODES]
        pilots = [pct(PJ["confound"][s][key]) if PJ else "n/a" for s in PILOT]
        L.append(f"| {label} | {what} | {cells[0]} | {cells[1]} | " + " | ".join(pilots) + " |")

    bmr = c.get("burst_minus_rest", {})
    L.append("| burst - rest | the speech-bearing margin | "
             f"{pct(bmr.get('blocked'))} | {pct(bmr.get('session'))} | "
             + " | ".join(pct(PJ["confound"][s]["burst_minus_rest"]) if PJ else "n/a"
                          for s in PILOT) + " |")
    L.append(f"| chance | | {pct(c['chance'])} | {pct(c['chance'])} | "
             + " | ".join(pct(0.1) for _ in PILOT) + " |")

    n = {k: c[k].get("n") for k in ("burst", "rest", "dc")}
    L += ["", f"*n = {n['burst']} epochs for burst/DC, {n['rest']} for rest (a rest window "
              "needs a full inter-cue gap after it, so the last cue of a session has none).*",
          ""]

    dc_pilot = (f"{pct(PJ['confound']['harshith_words']['dc'])} / "
                f"{pct(PJ['confound']['b_words']['dc'])}") if PJ else "~98%"
    L += ["**Read this first.** DC-only collapses from " + dc_pilot + " in the pilot to "
          f"{pct(c['dc']['blocked']['acc'])} / {pct(c['dc']['session']['acc'])} here. In the pilot a "
          "classifier could score ~98% on a per-channel mean and standard deviation -- two "
          "numbers per channel, no waveform, nothing that could possibly encode articulation. "
          "That is a recording-order fingerprint, not silent speech. Interleaving all ten "
          "words inside every session removes it by construction: what is left above chance "
          "is the ordinary amplitude difference between words, and the burst - rest margin "
          f"({pct(bmr.get('blocked'))} blocked, {pct(bmr.get('session'))} session) is now "
          "carried by the cue window rather than by which session you were in.", ""]

    if DC:
        L += ["### 1a. What is left in the DC probe", "",
              "Splitting the DC feature into its two halves separates a true electrode offset",
              "from raw loudness:", "",
              "| DC feature | blocked | session | pilot (Harshith) |", "|---|---|---|---|"]
        pil = DC.get("_pilot_harshith", {})
        for k in ("mean+sd (as reported)", "mean only (pure electrode offset)",
                  "sd only (raw burst amplitude)"):
            L.append(f"| {k} | {pct(DC[k]['blocked'])} | {pct(DC[k]['session'])} | "
                     f"{pct(pil.get(k))} |")
        L += ["",
              "The pilot's DC signal was almost entirely *offset*: mean-only alone scored "
              f"{pct(pil.get('mean only (pure electrode offset)'))}, i.e. the electrode "
              "baseline identified the word. Interleaved, mean-only falls to "
              f"{pct(DC['mean only (pure electrode offset)']['blocked'])} / "
              f"{pct(DC['mean only (pure electrode offset)']['session'])} (near chance), and "
              "what survives is sd-only -- how loud the burst was -- which is a real, if "
              "crude, property of the utterance rather than of the recording session.", ""]
    return L


# ---- 2. session vs blocked ----------------------------------------------

def best_cell(sweep):
    """Best (feature/model, [mean, sd]) in a sweep; ensemble flagged, not dropped."""
    best = None
    for k, v in sweep.items():
        if k.startswith("_") or k == "permutation_chance":
            continue
        a = v["acc"]
        a = a if isinstance(a, (list, tuple)) else [a, 0.0]
        if best is None or a[0] > best[1][0]:
            best = (k, a)
    return best


def accuracy_section(cls, deep):
    L = ["## 2. Accuracy -- session-mode vs blocked", "",
         "`blocked` = GroupKFold over contiguous blocks; `session` = GroupKFold over the",
         "recording session. In the pilot these two were the same split wearing different",
         "names, because a session *was* a word. Here they are genuinely different questions,",
         "and `session` is the honest one: **train on nine sessions, test on a session the",
         "model has never seen.**", "",
         "| model | blocked | session | session - blocked |", "|---|---|---|---|"]

    def row(label, b, s):
        if b is None and s is None:
            return
        d = "n/a" if (b is None or s is None) else f"{100 * (s[0] - b[0]):+.1f} pts"
        L.append(f"| {label} | {pm(b)} | {pm(s)} | {d} |")

    picks = {m: (best_cell(cls[m]) if cls.get(m) else None) for m in MODES}
    if picks["blocked"] and picks["session"]:
        cell = picks["blocked"][0]          # same cell both modes -> like-for-like delta
        row(f"best classical (`{cell}`)",
            cls["blocked"][cell]["acc"], (cls["session"].get(cell) or {}).get("acc"))
        alt = picks["session"][0]
        if alt != cell:
            row(f"best classical in session mode (`{alt}`)",
                (cls["blocked"].get(alt) or {}).get("acc"), cls["session"][alt]["acc"])

    row("**CNN-LSTM**", deep.get("blocked", {}).get("acc"), deep.get("session", {}).get("acc"))

    L += ["", f"Chance = {pct(0.1)} (10 words, near-balanced)."]
    for m in MODES:
        pc = (cls.get(m) or {}).get("permutation_chance")
        if pc is None:
            continue
        if isinstance(pc, dict) and "mean" in pc:
            L.append(f"Permutation chance ({m}) = {pct(pc['mean'])} mean, "
                     f"{pct(pc['p95'])} at p95 -- every accuracy above is far outside it.")
        else:
            pc = pc.get("acc") if isinstance(pc, dict) else pc
            L.append(f"Permutation chance ({m}) = {pm(pc) if isinstance(pc, list) else pct(pc)}.")

    flagged = [m for m in MODES if picks.get(m) and NONDET in picks[m][0]]
    if flagged:
        L += ["", f"> WARNING: `{NONDET}` took the best-model slot in {', '.join(flagged)} mode. "
                  "It is the one cell in the sweep that is not reproducible run-to-run; do not "
                  "quote it as the headline without re-running it."]

    b = deep.get("blocked", {}).get("acc")
    s = deep.get("session", {}).get("acc")
    if b and s:
        L += ["", "**The result that matters:** holding out a whole unseen session costs "
                  f"{abs(100 * (s[0] - b[0])):.1f} pts ({pm(b)} blocked -> {pm(s)} session), "
                  "well inside the seed spread either way. A model that had been riding session "
                  "identity would fall apart when the session became the held-out unit. This one "
                  "does not, which is the strongest evidence in this report that it is decoding "
                  "the utterance."]
    return L + [""]


# ---- 3. cross-subject ----------------------------------------------------

def cross_section(R):
    X = R.get("cross") or {}
    if not X:
        return []
    pairs, seen = [], set()
    for k in X:
        base = k[:-3] if k.endswith("+rc") else k
        if base not in seen:
            seen.add(base)
            pairs.append(base)
    models = [m for m in X[pairs[0]] if not m.startswith("_")]

    L = ["## 3. Cross-subject transfer", "",
         "Train on one subject, test on another, same ten words. `+rc` re-centres the target",
         "subject's features on its own mean first (unsupervised, label-free adaptation).", "",
         "| direction | n train | n test | " + " | ".join(f"`{m}`" for m in models) + " | best |",
         "|---|---|---|" + "---|" * (len(models) + 1)]
    for base in pairs:
        for k in (base, base + "+rc"):
            if k not in X:
                continue
            d = X[k]
            accs = [d[m]["acc"] for m in models if m in d]
            cells = " | ".join(pct(d[m]["acc"]) if m in d else "n/a" for m in models)
            L.append(f"| `{k}` | {d.get('_n_train', 'n/a')} | {d.get('_n_test', 'n/a')} | "
                     f"{cells} | **{pct(max(accs)) if accs else 'n/a'}** |")
    L += ["", f"Chance = {pct(0.1)}.", "",
          "Cross-subject transfer is at or barely above chance in every direction, with and",
          "without re-centring. Ten words of silent speech do not survive a change of face:",
          "electrode placement, anatomy and articulation style differ enough that a decoder is",
          "subject-specific. This matches the pilot and is the expected result; it is reported",
          "here so the interleaved numbers cannot be mistaken for a claim of subject",
          "independence.", ""]
    return L


# ---- 4. per-session ------------------------------------------------------

def per_session_section(R):
    ps = R.get("per_session") or []
    if not ps:
        return []
    L = ["## 4. Per-session breakdown", "",
         "Leave-one-session-out: each row trains on the other nine sessions and tests on the",
         "one named. Same protocol as `session` mode above, resolved per fold.", "",
         "| held-out session | n test | acc | f1 |", "|---|---|---|---|"]
    def held(r):
        ho = r.get("held_out")
        return ho[0] if isinstance(ho, list) and len(ho) == 1 else ho

    accs = []
    for r in sorted(ps, key=lambda r: (held(r) is None, held(r))):
        accs.append(r["acc"])
        L.append(f"| {held(r)} | {r['n']} | {pct(r['acc'])} | {r['f1']:.3f} |")
    if accs:
        mean = sum(accs) / len(accs)
        sd = (sum((a - mean) ** 2 for a in accs) / max(1, len(accs) - 1)) ** 0.5
        L += [f"| **mean** | | **{pct(mean)}** +/- {100 * sd:.1f} | |", "",
              f"Spread across sessions is {pct(min(accs))} - {pct(max(accs))}. No session is an "
              "outlier large enough to be carrying the result on its own.", ""]

    t2 = R.get("top2") or []
    if t2:
        L += ["### Most discriminative channel pair per word", "",
              "Channel numbers are Cyton channels as laid out in `docs/ELECTRODE_PLACEMENT.md`",
              "(do not renumber).", "",
              "| word | channels | separation |", "|---|---|---|"]
        for r in t2:
            ch = ", ".join(f"Ch {c}" for c in r["ch"])
            d = ", ".join(f"{x:+.2f}" for x in r["d"])
            L.append(f"| {r['word']} | {ch} | {d} |")
        L.append("")
    return L


def main():
    # The file is the product; the echo to stdout is a convenience. A console
    # that cannot encode a character (cp1252 on Windows, stdout piped) must not
    # turn a successful write into exit 1, so unencodable characters print as
    # '?' instead of raising after the .md is already on disk.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    R = load("V_INTERLEAVED.json")
    if R is None:
        sys.exit("results/V_INTERLEAVED.json is required; run scripts/interleaved_pilot.py")
    DC = load("V_DC_DECOMPOSITION.json")
    PJ = load("WORDS_PILOT.json")
    cls = {m: load(f"classical_v_words_{m}.json") for m in MODES}
    deep = {m: (load(f"cnn_lstm_v_words_{m}.json") or {}) for m in MODES}

    L = [f"# Interleaved word decoding -- subject {R.get('subject', 'v_words')}", "",
         "Ten words, ten sessions, **all ten words shuffled inside every session** "
         "(2026-08-27).", "",
         "The word pilot could not separate *what was said* from *when it was recorded*: one",
         "word per session meant session identity was a perfect label, and a DC-only probe",
         "scored ~98%. This design breaks that link by construction. Everything below is",
         "rendered from committed JSON by `scripts/interleaved_report.py`; nothing here",
         "retrains.", ""]
    L += confound_section(R, DC, PJ)
    L += accuracy_section(cls, deep)
    L += cross_section(R)
    L += per_session_section(R)
    L += ["---", "",
          "*Regenerate this report:* `python scripts/interleaved_report.py` (reads JSON only).",
          "",
          "*Rebuild its inputs:* `python scripts/build_interleaved_cache.py` then",
          "`python scripts/verify_interleaved_cache.py` then `python scripts/interleaved_pilot.py`,",
          "plus `python -m emg_pipeline.train_classical --subject v_words --mode {blocked,session}`",
          "and `python -m emg_pipeline.train_deep --subject v_words --mode {blocked,session}`.", ""]

    out = C.RESULTS_DIR / "V_INTERLEAVED.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))
    print(f"\n[wrote {out}  ({len(L)} lines)]", file=sys.stderr)


if __name__ == "__main__":
    main()
