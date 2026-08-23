"""Walk DATA_ROOT and report every CSV: usability, markers, noise, burst.

  python scripts/audit_data.py                    # the usability table
  python scripts/audit_data.py --force            # marker-reconstruction accuracy
  python scripts/audit_data.py --force --subject omar
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from emg_pipeline import config as C
from emg_pipeline.io_brainflow import read_brainflow_csv, label_from_path
from emg_pipeline.filters import emg_filter, envelope, mains_ratio
from emg_pipeline.marker_repair import repair, validate_markers, estimate_period


def csv_paths(subject=None):
    root = Path(C.DATA_ROOT) / C.SUBJECTS[subject] if subject else Path(C.DATA_ROOT)
    return sorted(root.rglob("*.csv"))


def audit(subject=None):
    print(f"{'file':62} {'label':6} {'dur':>5} {'mk':>3} {'src':13} {'IMI':>9} {'DC(mV)':>12} {'60Hz':>5} {'burst':>5} {'drops':>5} verdict")
    for p in csv_paths(subject):
        rel = str(p.relative_to(C.DATA_ROOT))[-62:]
        lab = label_from_path(p) or "?"
        try:
            rec = read_brainflow_csv(p)
        except ValueError as e:
            print(f"{rel:62} {lab:6}  UNUSABLE: {str(e).split(':',1)[1].strip()}"); continue
        v = validate_markers(rec); mk, info = repair(rec)
        if len(mk) < 3:
            print(f"{rel:62} {lab:6} {rec.duration_s:5.0f} {len(rec.markers):3d} {info['source']:13}  UNUSABLE: {info.get('reason','too few markers')}"); continue
        xf = emg_filter(rec.signals); env = envelope(xf).mean(0)
        base = np.mean([env[m-125:m-25].mean() for m in mk[1:-1] if m > 125]); burst = np.mean([env[m+50:m+300].mean() for m in mk[1:-1]])
        dc = rec.signals.mean(1) / 1000
        m60 = mains_ratio(rec.signals).mean()
        verdict = "OK"
        if info["source"] == "reconstructed": verdict = f"RECONSTRUCTED markers (conf {info['confidence']:.1f})"
        if info["source"] == "low_confidence": verdict = f"LOW-CONFIDENCE markers (conf {info['confidence']:.1f})"
        if np.abs(dc).max() > 50: verdict += " | DC near rail"
        if m60 > 10: verdict += " | heavy 60Hz"
        if burst / base < 1.3: verdict += " | weak burst"
        imi = f"{v.get('imi_min',0):.2f}-{v.get('imi_max',0):.2f}" if v.get("n") else "-"
        print(f"{rel:62} {lab:6} {rec.duration_s:5.0f} {len(rec.markers):3d} {info['source']:13} {imi:>9} {dc.min():5.1f}..{dc.max():5.1f} {m60:5.1f} {burst/base:5.2f} {rec.packet_drops:5d} {verdict}")


def force_table(subject=None):
    """Reconstruct every session's grid from the envelope alone and, where the
    session recorded real markers, score the reconstruction against them.

    The period is taken from the C.CUE_PERIOD_S prior, NOT fitted to the
    session's own markers — otherwise a session with markers would be graded on
    an estimate that had already seen the answer. This is the path a
    marker-less session actually takes.

    err is reconstructed-minus-real at the nearest grid point, so it catches
    drift across the record, not just the offset of the first cue.
    """
    print(f"{'file':50} {'label':6} {'mk':>4} {'period':>9} {'phase':>6} {'conf':>5} "
          f"{'first':>8} {'last':>8} {'mean|e|':>8} {'max|e|':>7}  source")
    scored = []
    for p in csv_paths(subject):
        rel = str(p.relative_to(C.DATA_ROOT))[-50:]
        lab = label_from_path(p) or "?"
        try:
            rec = read_brainflow_csv(p)
        except ValueError as e:
            print(f"{rel:50} {lab:6}  UNUSABLE: {str(e).split(':',1)[1].strip()}"); continue
        period = estimate_period(rec, use_markers=False)
        mk, info = repair(rec, force=True, period=period)
        if len(mk) < 3:
            print(f"{rel:50} {lab:6} {len(rec.markers):4d} {'-':>9} {'-':>6} {'-':>5} "
                  f"{'-':>8} {'-':>8} {'-':>8} {'-':>7}  {info['source']}"); continue
        cells = [f"{period:9.3f}", f"{info['phase']:6d}", f"{info['confidence']:5.2f}"]
        if len(rec.markers) >= 2:
            e = np.array([(mk[np.argmin(np.abs(mk - m))] - m) / C.SR * 1000 for m in rec.markers])
            scored.append((lab, e))
            cells += [f"{e[0]:+8.1f}", f"{e[-1]:+8.1f}", f"{np.abs(e).mean():8.1f}", f"{np.abs(e).max():7.1f}"]
        else:
            cells += [f"{'-':>8}", f"{'-':>8}", f"{'-':>8}", f"{'-':>7}"]
        print(f"{rel:50} {lab:6} {len(rec.markers):4d} " + " ".join(cells) + f"  {info['source']}")
    if scored:
        a = np.concatenate([e for _, e in scored])
        print(f"\n{len(scored)} scored session(s): mean |error| {np.abs(a).mean():.1f} ms, "
              f"signed mean {a.mean():+.1f} ms, worst {np.abs(a).max():.1f} ms "
              f"({max(np.abs(e).max() for _, e in scored):.0f} ms worst-session)")
    else:
        print("\nno session in this selection recorded real markers to score against")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true",
                    help="reconstruct markers even where they were recorded, and "
                         "score the reconstruction against the real ones")
    ap.add_argument("--subject", choices=sorted(C.SUBJECTS), default=None,
                    help="restrict to one subject tree (default: all of CIPHER_DATA)")
    a = ap.parse_args()
    (force_table if a.force else audit)(a.subject)
