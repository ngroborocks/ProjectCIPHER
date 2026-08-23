import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emg_pipeline import config as C
from emg_pipeline.dataset import build_subject
for name in (sys.argv[1:] or C.SUBJECTS):
    print(f"\n== {name}"); build_subject(name)
