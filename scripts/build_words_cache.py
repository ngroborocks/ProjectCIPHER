"""Build cache/<subject>.npz for the ONE-WORD-PER-SESSION word recordings.

    python scripts/build_words_cache.py harshith_words b_words

Why this exists instead of dataset.build_subject()
--------------------------------------------------
build_subject() enumerates C.CLASSES (the ten digits) and asks
io_brainflow.label_from_path() which class each CSV holds -- i.e. it reads the
label off the folder name. The word sessions are labelled by their sidecar
.cues.json "classes" field, and folder names must NOT be trusted. There is no
argument to build_subject() that changes either behaviour, so the word trees
get their own builder.

Everything downstream is shared: the .npz schema, key for key, is the one
build_subject() writes, so dataset.load_subject / train_test / folds / stats
read a word cache exactly like a digit cache, split guard included. The sealing
rule below is build_subject()'s, transcribed unchanged:

    n_test = int(round(C.TEST_FRAC * len(idx)));  split[idx[-n_test:]] = "test"

Cue times
---------
Cue times come from marker_repair.repair(), like every other subject. The
sidecar is used for LABELS and for the operator's ignore flags -- never for
timing. (An earlier revision took timing from the sidecar because repair()
rejected any session containing an operator pause and replaced its real markers
with a grid reconstructed straight through the pause. repair() is now
segment-aware, so that workaround is gone.)

Drop ledger
-----------
Every sidecar cue ends in exactly one bucket, assigned in DROP_ORDER, and the
buckets plus the surviving trials sum to the sidecar cue count:

    no_csv_marker  the stimulus program logged the cue but the marker row never
                   reached the CSV (one cue, in Harshith - Pain)
    pause_edge     last cue before a PAUSE / first after a RESUME, and anything
                   stranded inside a pause gap
    ignored        the operator's +/-2 flag in the sidecar ("ignored": true)
    off_end        the [0, 1.5] s epoch would run past the end of the recording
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
from emg_pipeline.qc import RULE_ORDER, trial_mask

# A sidecar cue and its CSV marker row are the same event logged twice; they
# may differ by the one sample it takes to write the row.
MAX_CUE_SKEW = 2          # samples (8 ms)
DROP_ORDER = ("no_csv_marker", "pause_edge", "ignored", "off_end", *RULE_ORDER)


def sessions(root):
    """Yield (sidecar path, word, sidecar dict, cues) for every non-fragment session."""
    fold = {c.casefold(): c for c in C.WORD_CLASSES}
    for p in sorted(Path(root).rglob("*.cues.json")):
        side = json.loads(p.read_text())
        cues = side.get("cues", [])
        classes = side.get("classes", [])
        if len(cues) < C.WORD_MIN_CUES:
            print(f"  {p.parent.name:14} fragment: {len(cues)} cues < "
                  f"{C.WORD_MIN_CUES}, skipping")
            continue
        if len(classes) != 1:
            print(f"  {p.parent.name:14} {len(classes)} classes in sidecar, expected "
                  f"one word per session, skipping")
            continue
        word = fold.get(str(classes[0]).casefold())
        if word is None:
            print(f"  {p.parent.name:14} sidecar class {classes[0]!r} is not a pilot "
                  f"word, skipping")
            continue
        yield p, word, side, cues


def _leading_trim(rec, csv_path):
    """How many rows read_brainflow_csv trimmed off the front of this file.

    Sidecar cue samples index the UNTRIMMED file; rec.markers index the trimmed
    signal. Recovered from the note the reader leaves rather than re-reading the
    CSV.
    """
    for s in rec.notes:
        if "leading all-zero" in s:
            return int(s.split()[1])
    return 0


def session_markers(sidecar_path, side):
    """(kept cue samples, Recording, info) for one session, before epoching.

    The same cue times build_session() epochs -- repair() plus the pause-edge
    and operator-ignore drops -- handed back without a window applied, so a
    caller that needs a different window (confound.py's REST, say) cuts the
    identical trial set at a different offset.
    """
    r = build_session(sidecar_path, side)
    return r["pre_epoch_markers"], r["rec"], r["markers_info"]


def build_session(sidecar_path, side):
    """Epoch one session and account for every sidecar cue.

    Returns a dict with the surviving epochs, the marker provenance, and a drop
    ledger whose buckets plus n_trials equal n_cues.
    """
    csv_path = sidecar_path.with_name(side["csv"])
    rec = read_brainflow_csv(csv_path)
    cues = side.get("cues", [])
    n_lead = _leading_trim(rec, csv_path)

    # --- cue times from repair(), never from the sidecar ------------------
    markers, minfo = repair(rec)
    drops = Counter()
    reason_of = {}                       # marker sample -> drop reason

    # --- sidecar cues with no CSV marker row ------------------------------
    want = np.array([int(c["sample"]) - n_lead for c in cues], int)
    ignored_flag = np.array([bool(c.get("ignored")) for c in cues])
    skew, matched = [], np.zeros(len(want), bool)
    for i, s in enumerate(want):
        if markers.size:
            d = int(np.min(np.abs(markers - s)))
            if d <= MAX_CUE_SKEW:
                matched[i] = True
                skew.append(d)
    drops["no_csv_marker"] = int((~matched).sum())

    # --- pause edges ------------------------------------------------------
    kept, edge = drop_pause_edges(markers, rec)
    for m in edge.tolist():
        reason_of[m] = "pause_edge"

    # --- operator ignore flags (sidecar +/-2 rule) ------------------------
    for i, s in enumerate(want):
        if not (ignored_flag[i] and matched[i]):
            continue
        j = int(np.argmin(np.abs(markers - s)))
        m = int(markers[j])
        if m not in reason_of:           # a pause edge is already accounted for
            reason_of[m] = "ignored"
    kept = np.array([m for m in markers.tolist() if m not in reason_of], int)
    drops["pause_edge"] = sum(1 for v in reason_of.values() if v == "pause_edge")
    drops["ignored"] = sum(1 for v in reason_of.values() if v == "ignored")

    # --- epoching: windows that run off the end ---------------------------
    xf = emg_filter(rec.signals)
    ep, used = cut(xf, kept)
    drops["off_end"] = int(len(kept) - len(used))

    # --- QC, segment-aware and relative to this session's own cue period --
    segs = cue_segments(rec)
    seg_id = segment_of(used, segs)
    period_s = float(np.median(np.diff(used))) / C.SR if len(used) > 1 else float("nan")
    keep, qc_counts, qc_reason = trial_mask(
        ep, used, xf, rec.packet_drop_idx, segment=seg_id, cue_period_s=period_s)
    for k, v in qc_counts.items():
        drops[k] = int(v)

    minfo = {"source": minfo["source"], "n_cues": len(cues),
             "n_csv_cue_markers": int(len(markers)),
             "n_control_markers": int(len(rec.control_idx)),
             "n_segments": len(segs),
             "max_skew_samples": int(max(skew)) if skew else -1,
             "cue_period_s": period_s,
             "imi_threshold_s": C.QC_IMI_PERIOD_FRAC * period_s,
             "n_lead_trimmed": n_lead, "csv": csv_path.name,
             "validated": {k: minfo.get(k) for k in ("n", "n_segments", "irregular",
                                                     "orphan_cues", "period_s")}}
    return {"rec": rec, "epochs": ep[keep], "pre_epoch_markers": kept, "qc_keep": keep, "qc_reason": qc_reason,
            "markers": used[keep], "n_cues": len(cues), "n_trials": int(keep.sum()),
            "drops": {k: int(drops.get(k, 0)) for k in DROP_ORDER}, "markers_info": minfo,
            "csv": csv_path}


def build(name, out_dir=C.CACHE_DIR, min_trials=50):
    if name in C.INTERLEAVED_SUBJECTS:
        raise SystemExit(f"{name} has all ten words inside every session; this "
                         f"builder keys sessions by word. Use "
                         f"scripts/build_interleaved_cache.py {name}")
    root = C.DATA_ROOT / C.SUBJECTS[name]
    print(f"\n== {name}  ({root})")
    found = {}
    for p, word, side, cues in sessions(root):
        if word in found:
            print(f"  {word:6}: second session {p.parent.name}, keeping the longer")
            if len(cues) <= len(found[word][2]):
                continue
        found[word] = (p, side, cues)

    X, y, sess, order, meta = [], [], [], [], {}
    qc_keep, qc_reason, qc_sess, qc_order = [], [], [], []
    for sid, word in enumerate(C.WORD_CLASSES):
        if word not in found:
            print(f"  {word:6}: no usable session"); continue
        p, side, _ = found[word]
        r = build_session(p, side)
        if r["n_trials"] < min_trials:
            print(f"  {word:6}: only {r['n_trials']} trials after QC, skipping"); continue
        assert r["n_trials"] + sum(r["drops"].values()) == r["n_cues"], \
            f"{word}: drop ledger does not balance"
        qc_keep.append(r["qc_keep"]); qc_reason.append(r["qc_reason"])
        qc_sess.append(np.full(len(r["qc_keep"]), sid))
        qc_order.append(np.arange(len(r["qc_keep"])))
        X.append(r["epochs"]); y += [C.WORD_CLASS_IDX[word]] * r["n_trials"]
        sess += [sid] * r["n_trials"]; order += list(range(r["n_trials"]))
        mi = r["markers_info"]
        meta[word] = {"file": str(r["csv"].relative_to(root)), "markers": mi,
                      "qc_dropped": {k: v for k, v in r["drops"].items() if k in RULE_ORDER},
                      "drops": r["drops"], "n_cues": r["n_cues"],
                      "n_trials": r["n_trials"], "notes": r["rec"].notes}
        shown = ", ".join(f"{k} {v}" for k, v in r["drops"].items() if v) or "none"
        print(f"  {word:6}: {r['n_trials']:3d}/{r['n_cues']:3d} trials  "
              f"markers={mi['source']:10} seg={mi['n_segments']} "
              f"period={mi['cue_period_s']:.3f}s  drops: {shown}")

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
        assert te.size and te.min() == len(idx) - te.size, f"session {s} test block is not the tail"

    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{name}.npz", X=X, y=y, session=sess,
                        order=order, split=split.astype(str), meta=json.dumps(meta),
                        qc_keep=qc_keep, qc_reason=qc_reason.astype(str),
                        qc_session=qc_sess, qc_order=qc_order)
    print(f"  saved {out_dir / (name + '.npz')}  X={X.shape}  "
          f"train={int((split=='train').sum())}  test={int((split=='test').sum())}")
    return X, y, sess, order, split, meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("subjects", nargs="*", default=list(C.WORD_SUBJECTS))
    a = ap.parse_args()
    for n in (a.subjects or list(C.WORD_SUBJECTS)):
        build(n)
