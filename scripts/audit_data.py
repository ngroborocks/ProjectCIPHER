"""Walk DATA_ROOT and report every CSV: usability, markers, noise, burst."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from emg_pipeline import config as C
from emg_pipeline.io_brainflow import read_brainflow_csv, label_from_path
from emg_pipeline.filters import emg_filter, envelope, mains_ratio
from emg_pipeline.marker_repair import repair, validate_markers

print(f"{'file':62} {'label':6} {'dur':>5} {'mk':>3} {'src':13} {'IMI':>9} {'DC(mV)':>12} {'60Hz':>5} {'burst':>5} {'drops':>5} verdict")
for p in sorted(Path(C.DATA_ROOT).rglob("*.csv")):
    rel = str(p.relative_to(C.DATA_ROOT))[-62:]
    lab = label_from_path(p) or "?"
    try:
        rec = read_brainflow_csv(p)
    except ValueError as e:
        print(f"{rel:62} {lab:6}  UNUSABLE: {str(e).split(":",1)[1].strip()}"); continue
    v = validate_markers(rec); mk, info = repair(rec)
    if len(mk) < 3:
        print(f"{rel:62} {lab:6} {rec.duration_s:5.0f} {len(rec.markers):3d} {info['source']:13}  UNUSABLE: {info.get('reason','too few markers')}"); continue
    xf = emg_filter(rec.signals); env = envelope(xf).mean(0)
    base = np.mean([env[m-125:m-25].mean() for m in mk[1:-1] if m > 125]); burst = np.mean([env[m+50:m+300].mean() for m in mk[1:-1]])
    dc = rec.signals.mean(1) / 1000
    m60 = mains_ratio(rec.signals).mean()
    verdict = "OK"
    if info["source"] == "reconstructed": verdict = f"RECONSTRUCTED markers (conf {info['confidence']:.1f})"
    if np.abs(dc).max() > 50: verdict += " | DC near rail"
    if m60 > 10: verdict += " | heavy 60Hz"
    if burst / base < 1.3: verdict += " | weak burst"
    imi = f"{v.get('imi_min',0):.2f}-{v.get('imi_max',0):.2f}" if v.get("n") else "-"
    print(f"{rel:62} {lab:6} {rec.duration_s:5.0f} {len(rec.markers):3d} {info['source']:13} {imi:>9} {dc.min():5.1f}..{dc.max():5.1f} {m60:5.1f} {burst/base:5.2f} {rec.packet_drops:5d} {verdict}")
