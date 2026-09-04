"""Build cache/<subject>.npz for the DIGIT subjects (harshith, omar).

    python scripts/build_cache.py              # every digit subject
    python scripts/build_cache.py harshith     # one of them

Thin wrapper over dataset.build_subject(). The word trees have their own
builders and are refused here by name (see the note below).
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from emg_pipeline import config as C
from emg_pipeline.dataset import build_subject
# Word subjects are one-word-per-session with sidecar labels; build_subject()
# enumerates C.CLASSES and labels files by folder name, so it cannot read them.
# scripts/build_words_cache.py owns those. Named explicitly on the command line
# they still raise here rather than silently producing an empty cache.
names = sys.argv[1:] or [n for n in C.SUBJECTS if n not in C.WORD_LABEL_SUBJECTS]
for name in names:
    if name in C.WORD_SUBJECTS:
        raise SystemExit(f"{name} is a word subject: use scripts/build_words_cache.py {name}")
    if name in C.INTERLEAVED_SUBJECTS:
        raise SystemExit(f"{name} is an interleaved word subject: use "
                         f"scripts/build_interleaved_cache.py {name}")
    print(f"\n== {name}"); build_subject(name)
