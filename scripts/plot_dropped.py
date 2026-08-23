"""Plot every trial QC threw away, so rejections can be checked by eye.

  python scripts/plot_dropped.py                     # both subjects
  python scripts/plot_dropped.py harshith
  python scripts/plot_dropped.py --outdir results/qc

Writes results/qc/<subject>_<class>_<trial>.png -- 8 channels stacked, the
epoch window [0, 1.5 s] after the cue -- and prints one summary line per
dropped trial (reason, worst channel, peak vs the session's median peak).

The epochs are re-cut from the CSVs exactly as dataset.build_subject cuts
them (same discover / repair / emg_filter / cut / trial_mask chain), because
the cache keeps only the survivors in X. The reasons are then checked against
`qc_reason` in cache/<subject>.npz when that file exists, so a drift between
what was cached and what this script draws is reported instead of hidden.
"""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from emg_pipeline import config as C
from emg_pipeline.dataset import discover
from emg_pipeline.filters import emg_filter
from emg_pipeline.marker_repair import repair
from emg_pipeline.epoching import cut
from emg_pipeline.qc import trial_mask


def dropped_trials(subject, min_trials=50):
    """Re-run the cache-build chain; yield one dict per rejected trial."""
    root = Path(C.DATA_ROOT) / C.SUBJECTS[subject]
    recs = discover(root)
    for sid, lab in enumerate(C.CLASSES):
        if lab not in recs:
            continue
        rec = recs[lab]
        markers, minfo = repair(rec)
        if len(markers) < min_trials:
            continue
        xf = emg_filter(rec.signals)
        ep, kept = cut(xf, markers)
        keep, counts, reason = trial_mask(ep, kept, xf, rec.packet_drop_idx)
        if int(keep.sum()) < min_trials:
            continue                       # session is skipped by build_subject too
        peak = np.abs(ep).max(axis=2)                       # (n, ch)
        med = np.median(peak, axis=0)                       # per-channel session median
        for i in np.flatnonzero(~keep):
            ch = int(np.argmax(peak[i] / med))              # channel that stands out most
            yield {"subject": subject, "session": sid, "label": lab, "trial": int(i),
                   "reason": str(reason[i]), "x": ep[i], "channel": ch,
                   "peak_uv": float(peak[i, ch]), "ratio": float(peak[i, ch] / med[ch]),
                   "median_uv": float(med[ch]), "t_s": float(kept[i]) / C.SR,
                   "flat_ch": np.flatnonzero(ep[i].std(axis=1) < C.QC_FLAT_UV).tolist(),
                   "n_dropped": int((~keep).sum()), "n_kept": int(keep.sum())}


def plot_trial(d, outdir):
    """8 channels stacked, one PNG. Red = the channel that tripped the rule."""
    x = d["x"]
    t = C.EPOCH[0] + np.arange(x.shape[1]) / C.SR
    fig, axes = plt.subplots(C.N_CH, 1, figsize=(9, 11), sharex=True)
    for ch, ax in enumerate(axes):
        hot = ch == d["channel"] and d["reason"] == "amplitude"
        ax.plot(t, x[ch], lw=0.7, color="tab:red" if hot else "tab:blue")
        ax.set_ylabel(f"ch{ch}", rotation=0, ha="right", va="center", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.axhline(0, color="0.8", lw=0.5)
        pk = np.abs(x[ch]).max()
        ax.text(0.995, 0.92, f"peak {pk:6.0f} uV   sd {x[ch].std():5.1f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7, color="0.35")
    axes[-1].set_xlabel("s after cue")
    fig.suptitle(
        f"{d['subject']} / {d['label']} / trial {d['trial']}  —  DROPPED: {d['reason']}\n"
        f"cue at t={d['t_s']:.1f}s;  worst ch{d['channel']} peak {d['peak_uv']:.0f} uV "
        f"= {d['ratio']:.1f}x session median ({d['median_uv']:.0f} uV), "
        f"threshold {C.QC_PEAK_MULT:.0f}x",
        fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{d['subject']}_{d['label']}_{d['trial']}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def check_cache(subject, found):
    """Compare against qc_reason in the cache, if the cache has been built."""
    npz = Path(C.CACHE_DIR) / f"{subject}.npz"
    if not npz.exists():
        print(f"  (no {npz}; skipping cache cross-check)"); return
    z = np.load(npz, allow_pickle=True)
    if "qc_reason" not in z.files:
        print(f"  (cache predates qc_reason; rebuild with scripts/build_cache.py)"); return
    cached = {(int(s), int(o)): str(r)
              for s, o, r in zip(z["qc_session"], z["qc_order"], z["qc_reason"]) if str(r) != "ok"}
    mine = {(d["session"], d["trial"]): d["reason"] for d in found}
    if cached == mine:
        print(f"  cache cross-check: OK, {len(mine)} dropped trials match qc_reason")
    else:
        print(f"  cache cross-check: MISMATCH  cache={sorted(cached.items())}\n"
              f"                              plotted={sorted(mine.items())}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("subjects", nargs="*", default=None)
    ap.add_argument("--outdir", default=Path(C.RESULTS_DIR) / "qc", type=Path)
    a = ap.parse_args()
    for subject in (a.subjects or list(C.SUBJECTS)):
        print(f"\n== {subject}")
        found = list(dropped_trials(subject))
        for d in found:
            path = plot_trial(d, a.outdir)
            extra = f"  flat ch {d['flat_ch']}" if d["reason"] == "flat" else ""
            print(f"  {d['label']:6} trial {d['trial']:3d}  {d['reason']:9} "
                  f"t={d['t_s']:6.1f}s  ch{d['channel']} {d['peak_uv']:7.0f} uV "
                  f"({d['ratio']:5.1f}x median){extra}  -> {path.name}")
        print(f"  {len(found)} dropped trial(s) plotted into {a.outdir}")
        check_cache(subject, found)


if __name__ == "__main__":
    main()
