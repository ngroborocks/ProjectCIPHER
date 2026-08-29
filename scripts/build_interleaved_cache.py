"""Build cache/<subject>.npz for INTERLEAVED word recordings (all ten words
inside every session).

    python scripts/build_interleaved_cache.py v_words

Why this exists instead of build_words_cache.py
-----------------------------------------------
build_words_cache.py keys its session table by word: it requires exactly one
class in each sidecar, and it uses the word as the session id. That is the whole
point of the one-word-per-session pilot -- and it is exactly the confound the
interleaved recordings exist to remove. Here a session holds all ten words
shuffled, so:

    session id  = the recording      (0..9, chronological)
    label       = per CUE, from that cue's own sidecar entry

which is what makes `--mode session` (GroupKFold on the recording) a meaningful
protocol rather than a relabelling of `--mode blocked`.

Everything downstream is shared. The .npz schema, key for key, is the one
dataset.build_subject() writes, so load_subject / train_test / folds / the split
guard read this cache exactly like a digit cache.

Labels
------
From each cue's `label` field in the sidecar .cues.json, matched case-folded
against config.WORD_CLASSES. Folder names are never read -- they carry only a
session number.

The sidecar is not taken on trust. scripts/recorder.py also writes the class
index into the BrainFlow marker column as CUE_BASE + k, k indexing the session's
own `classes` list, so every cue is labelled twice by two independent paths. The
builder asserts the two agree on every trial it keeps.

Cue times
---------
From marker_repair.repair(), like every other subject. The sidecar supplies the
LABEL and the operator's ignore flags, never timing. Cue and marker are matched
by sample proximity (MAX_CUE_SKEW), which is what carries the label from one to
the other; a marker with no cue within that distance cannot be labelled and is
dropped as `orphan_marker` rather than guessed at.

Drop ledger
-----------
Every sidecar cue ends in exactly one bucket, assigned in DROP_ORDER, and the
buckets plus the surviving trials sum to the sidecar cue count:

    no_csv_marker  the program logged the cue but the marker row never reached
                   the CSV (V sessions 02 and 05, one cue each)
    orphan_marker  a CSV marker with no sidecar cue near it -- unlabellable
    pause_edge     last cue before a PAUSE / first after a RESUME
    ignored        the operator's +/-2 flag in the sidecar ("ignored": true)
    off_end        the epoch would run past the end of the recording
    amplitude/flat/imi/packet   qc.trial_mask
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emg_pipeline import config as C
from emg_pipeline.io_brainflow import read_brainflow_csv
from emg_pipeline.filters import emg_filter
from emg_pipeline.epoching import cut
from emg_pipeline.marker_repair import (
    cue_segments, drop_pause_edges, repair, segment_of,
)
from emg_pipeline.qc import RULE_ORDER, measure_jitter_s, trial_mask

# A sidecar cue and its CSV marker row are the same event logged twice; they
# may differ by the one sample it takes to write the row.
MAX_CUE_SKEW = 2          # samples (8 ms)
DROP_ORDER = ("no_csv_marker", "orphan_marker", "pause_edge", "ignored",
              "off_end", *RULE_ORDER)


def sessions(root):
    """Yield (sidecar path, sidecar dict, cues) per session, chronologically.

    A session qualifies when it carries at least C.WORD_MIN_CUES cues and its
    sidecar declares MORE THAN ONE class -- a one-word session in an interleaved
    tree is a recorder mistake, not something to fold in silently.
    """
    out = []
    for p in sorted(Path(root).rglob("*.cues.json")):
        side = json.loads(p.read_text())
        cues = side.get("cues", [])
        classes = side.get("classes", [])
        if len(cues) < C.WORD_MIN_CUES:
            print(f"  {p.parent.parent.parent.name}: fragment, {len(cues)} cues "
                  f"< {C.WORD_MIN_CUES}, skipping")
            continue
        if len(classes) < 2:
            print(f"  {p.parent.parent.parent.name}: {len(classes)} class(es) in "
                  f"sidecar, not an interleaved session, skipping")
            continue
        out.append((side.get("started_unix", 0.0), p, side, cues))
    out.sort(key=lambda r: r[0])
    return [(p, side, cues) for _, p, side, cues in out]


def _leading_trim(rec):
    """How many rows read_brainflow_csv trimmed off the front of this file.

    Sidecar cue samples index the UNTRIMMED file; rec.markers index the trimmed
    signal. Recovered from the note the reader leaves.
    """
    for s in rec.notes:
        if "leading all-zero" in s:
            return int(s.split()[1])
    return 0


def build_session(sidecar_path, side):
    """Epoch one interleaved session and account for every sidecar cue.

    Returns the surviving epochs AND their labels, plus a drop ledger whose
    buckets plus n_trials equal n_cues.
    """
    csv_path = sidecar_path.with_name(side["csv"])
    rec = read_brainflow_csv(csv_path)
    cues = side.get("cues", [])
    n_lead = _leading_trim(rec)
    fold = {c.casefold(): c for c in C.WORD_CLASSES}
    session_classes = [str(c) for c in side.get("classes", [])]

    # --- cue times from repair(), never from the sidecar ------------------
    markers, minfo = repair(rec)
    code_of = dict(zip(markers.tolist(), np.asarray(rec.cue_code).tolist()))
    drops = Counter()
    reason_of = {}                       # marker sample -> drop reason
    label_of = {}                        # marker sample -> canonical word

    # --- match sidecar cues to CSV markers; the match is what carries the label
    want = np.array([int(c["sample"]) - n_lead for c in cues], int)
    ignored_flag = np.array([bool(c.get("ignored")) for c in cues])
    skew, matched = [], np.zeros(len(want), bool)
    claimed = set()
    for i, s in enumerate(want):
        if not markers.size:
            continue
        j = int(np.argmin(np.abs(markers - s)))
        m = int(markers[j])
        if abs(m - s) > MAX_CUE_SKEW or m in claimed:
            continue
        word = fold.get(str(cues[i].get("label", "")).casefold())
        if word is None:
            raise SystemExit(f"{csv_path.name}: cue {i} label "
                             f"{cues[i].get('label')!r} is not a word class")
        matched[i] = True
        claimed.add(m)
        skew.append(abs(m - s))
        label_of[m] = word
        # Independent check: the marker code the hardware recorded is
        # CUE_BASE + (index of the word in this session's own class list).
        k = int(round(code_of.get(m, float("nan")) - C.MARKER_CODES["CUE_BASE"]))
        if 0 <= k < len(session_classes):
            from_code = fold.get(session_classes[k].casefold())
            if from_code != word:
                raise SystemExit(
                    f"{csv_path.name}: cue at sample {m} is {word!r} in the "
                    f"sidecar but {from_code!r} by marker code {code_of[m]}")
    drops["no_csv_marker"] = int((~matched).sum())

    # --- markers no sidecar cue claimed: unlabellable, so never a trial ----
    for m in markers.tolist():
        if int(m) not in label_of:
            reason_of[int(m)] = "orphan_marker"

    # --- pause edges ------------------------------------------------------
    _, edge = drop_pause_edges(markers, rec)
    for m in edge.tolist():
        reason_of[int(m)] = "pause_edge"

    # --- operator ignore flags (sidecar +/-2 rule) ------------------------
    for i, s in enumerate(want):
        if not (ignored_flag[i] and matched[i]):
            continue
        m = int(markers[int(np.argmin(np.abs(markers - s)))])
        if m not in reason_of:           # a pause edge is already accounted for
            reason_of[m] = "ignored"
    kept = np.array([m for m in markers.tolist() if int(m) not in reason_of], int)
    for bucket in ("orphan_marker", "pause_edge", "ignored"):
        drops[bucket] = sum(1 for v in reason_of.values() if v == bucket)

    # --- epoching: windows that run off the end ---------------------------
    xf = emg_filter(rec.signals)
    ep, used = cut(xf, kept)
    drops["off_end"] = int(len(kept) - len(used))

    # --- QC, segment-aware and relative to this session's own cue period --
    segs = cue_segments(rec)
    seg_id = segment_of(used, segs)
    period_s = float(np.median(np.diff(used))) / C.SR if len(used) > 1 else float("nan")
    # This grid is jittered by design, so the double-press threshold is taken
    # below period - jitter, both measured from this session's own markers.
    jitter_s = measure_jitter_s(used)
    keep, qc_counts, qc_reason = trial_mask(
        ep, used, xf, rec.packet_drop_idx, segment=seg_id,
        cue_period_s=period_s, cue_jitter_s=jitter_s)
    for k, v in qc_counts.items():
        drops[k] = int(v)

    labels = np.array([label_of[int(m)] for m in used.tolist()])
    imi = np.diff(used) / C.SR if len(used) > 1 else np.array([np.nan])
    minfo = {"source": minfo["source"], "n_cues": len(cues),
             "n_csv_cue_markers": int(len(markers)),
             "n_control_markers": int(len(rec.control_idx)),
             "n_segments": len(segs),
             "max_skew_samples": int(max(skew)) if skew else -1,
             "cue_period_s": period_s,
             "imi_min_s": float(np.nanmin(imi)), "imi_max_s": float(np.nanmax(imi)),
             "imi_sd_s": float(np.nanstd(imi)),
             "jitter_measured_s": jitter_s,
             "jitter_sidecar_s": side.get("jitter_s"),
             "packet_drops": int(rec.packet_drops),
             "imi_threshold_s": C.QC_IMI_PERIOD_FRAC * (period_s - jitter_s),
             "n_lead_trimmed": n_lead, "csv": csv_path.name,
             "started_unix": side.get("started_unix"),
             "duration_s": rec.n / C.SR}
    return {"rec": rec, "epochs": ep[keep], "labels": labels[keep],
            "label_of": label_of,
            "pre_epoch_markers": kept, "qc_keep": keep, "qc_reason": qc_reason,
            "markers": used[keep], "n_cues": len(cues), "n_trials": int(keep.sum()),
            "drops": {k: int(drops.get(k, 0)) for k in DROP_ORDER},
            "markers_info": minfo, "csv": csv_path}


def session_markers(sidecar_path, side):
    """(kept cue samples, {sample: word}, Recording, info) before epoching.

    The same cue set build_session() epochs -- repair() plus the orphan,
    pause-edge and operator-ignore drops -- handed back without a window
    applied, so a caller that needs a different window (the REST control, say)
    cuts the identical trials at a different offset and runs its own QC. The
    label map covers every one of those markers.
    """
    r = build_session(sidecar_path, side)
    return r["pre_epoch_markers"], r["label_of"], r["rec"], r["markers_info"]


def build(name, out_dir=C.CACHE_DIR, min_trials=50):
    if name not in C.INTERLEAVED_SUBJECTS:
        raise SystemExit(f"{name} is not an interleaved subject "
                         f"(config.INTERLEAVED_SUBJECTS = {C.INTERLEAVED_SUBJECTS})")
    root = C.DATA_ROOT / C.SUBJECTS[name]
    print(f"\n== {name}  ({root})")
    X, y, sess, order, meta = [], [], [], [], {}
    qc_keep, qc_reason, qc_sess, qc_order = [], [], [], []
    for sid, (p, side, cues) in enumerate(sessions(root)):
        r = build_session(p, side)
        folder = p.parent.parent.parent.name
        if r["n_trials"] < min_trials:
            print(f"  {folder}: only {r['n_trials']} trials after QC, skipping")
            continue
        assert r["n_trials"] + sum(r["drops"].values()) == r["n_cues"], \
            f"{folder}: drop ledger does not balance"
        qc_keep.append(r["qc_keep"]); qc_reason.append(r["qc_reason"])
        qc_sess.append(np.full(len(r["qc_keep"]), sid))
        qc_order.append(np.arange(len(r["qc_keep"])))
        X.append(r["epochs"])
        y += [C.WORD_CLASS_IDX[w] for w in r["labels"]]
        sess += [sid] * r["n_trials"]; order += list(range(r["n_trials"]))
        mi = r["markers_info"]
        per_word = {w: int((r["labels"] == w).sum()) for w in C.WORD_CLASSES}
        meta[str(sid)] = {"folder": folder, "file": str(r["csv"].relative_to(root)),
                          "markers": mi, "per_word": per_word,
                          "qc_dropped": {k: v for k, v in r["drops"].items()
                                         if k in RULE_ORDER},
                          "drops": r["drops"], "n_cues": r["n_cues"],
                          "n_trials": r["n_trials"], "notes": r["rec"].notes}
        shown = ", ".join(f"{k} {v}" for k, v in r["drops"].items() if v) or "none"
        print(f"  s{sid} {folder[:26]:26} {r['n_trials']:3d}/{r['n_cues']:3d} trials  "
              f"markers={mi['source']:9} words={len(set(r['labels']))} "
              f"imi={mi['imi_min_s']:.2f}-{mi['imi_max_s']:.2f}s  drops: {shown}")

    X = np.concatenate(X); y = np.array(y); sess = np.array(sess); order = np.array(order)
    qc_keep = np.concatenate(qc_keep); qc_reason = np.concatenate(qc_reason)
    qc_sess = np.concatenate(qc_sess); qc_order = np.concatenate(qc_order)
    assert int(qc_keep.sum()) == len(y), "qc_keep disagrees with the trials in X"

    # --- sealing: transcribed from dataset.build_subject(), unchanged --------
    split = np.full(len(y), "train", dtype=object)
    for s in np.unique(sess):
        idx = np.flatnonzero(sess == s)
        n_test = int(round(C.TEST_FRAC * len(idx)))
        split[idx[-n_test:]] = "test"           # LAST block in time is sealed
    # ------------------------------------------------------------------------
    for s in np.unique(sess):
        idx = np.flatnonzero(sess == s)
        assert (np.diff(order[idx]) > 0).all(), f"session {s} rows are not in time order"
        te = np.flatnonzero(split[idx] == "test")
        assert te.size and te.min() == len(idx) - te.size, \
            f"session {s} test block is not the tail"

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{name}.npz", X=X, y=y, session=sess,
                        order=order, split=split.astype(str), meta=json.dumps(meta),
                        qc_keep=qc_keep, qc_reason=qc_reason.astype(str),
                        qc_session=qc_sess, qc_order=qc_order)
    print(f"  saved {out_dir / (name + '.npz')}  X={X.shape}  "
          f"sessions={len(np.unique(sess))}  "
          f"train={int((split=='train').sum())}  test={int((split=='test').sum())}")
    return X, y, sess, order, split, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("subjects", nargs="*", default=list(C.INTERLEAVED_SUBJECTS))
    a = ap.parse_args()
    for n in (a.subjects or list(C.INTERLEAVED_SUBJECTS)):
        build(n)
