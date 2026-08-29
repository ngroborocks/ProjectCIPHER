"""
SHA256 manifest for the raw recordings -> manifest.csv (repo root)

    python scripts/hash_manifest.py            # regenerate the manifest
    python scripts/hash_manifest.py --verify   # check the tree against it

Raw recordings are the only irreplaceable artefact in this project; caches,
results and reports are all regenerable.  This script is the integrity net.

Every path is stored relative to `C.DATA_ROOT`, so all five subjects in
`C.SUBJECTS` sit under one root and one manifest.  (The 27 Aug 2026 manifest
was stitched together from per-tree scans with each path relative to its own
tree, which left the V tree uncovered entirely and made the file impossible to
re-derive; a hand regeneration on 29 Aug then silently dropped a row.  Hence a
script rather than a shell one-liner.)

The manifest lives at the REPO ROOT, not under `data/`, because `data/` is
gitignored -- an integrity manifest that cannot be committed protects nothing.
`data/manifest.csv` was an untracked second copy and is the one that drifted.

Format is unchanged from that manifest -- a two-column CSV, `"f","Hash"`,
backslash-separated leading-backslash paths, uppercase hex -- so anything that
read the old file still reads this one.
"""
import argparse
import csv
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import emg_pipeline.config as C

def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest().upper()


def walk():
    """Every file under every subject tree, as (relpath, abspath), sorted.

    Sorted so the manifest is byte-stable across runs and machines: a diff
    between two regenerations then means the DATA changed, not the walk order.
    """
    out = []
    for folder in dict.fromkeys(C.SUBJECTS.values()):     # dedupe, keep order
        root = os.path.join(str(C.DATA_ROOT), folder)
        if not os.path.isdir(root):
            print(f"  !! subject tree missing: {root}")
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for fn in sorted(filenames):
                ap = os.path.join(dirpath, fn)
                rel = "\\" + os.path.relpath(ap, str(C.DATA_ROOT)).replace("/", "\\")
                out.append((rel, ap))
    return out


def generate(path):
    rows = walk()
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\r\n")
        w.writerow(["f", "Hash"])
        for i, (rel, ap) in enumerate(rows, 1):
            w.writerow([rel, _sha256(ap)])
            print(f"  [{i:3d}/{len(rows)}] {rel}")
    print(f"\nwrote {path}  ({len(rows)} files)")
    return len(rows)


def verify(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    ok = missing = bad = 0
    on_disk = {rel for rel, _ in walk()}
    for r in rows:
        rel = r["f"]
        ap = os.path.join(str(C.DATA_ROOT), rel.lstrip("\\"))
        if not os.path.isfile(ap):
            missing += 1
            print(f"  MISSING   {rel}")
        elif _sha256(ap) == r["Hash"].upper():
            ok += 1
        else:
            bad += 1
            print(f"  MISMATCH  {rel}")
    untracked = sorted(on_disk - {r["f"] for r in rows})
    for rel in untracked:
        print(f"  UNTRACKED {rel}")
    print(f"\n{len(rows)} in manifest: {ok} match, {missing} missing, {bad} mismatched, "
          f"{len(untracked)} on disk but untracked")
    return 0 if (missing == bad == len(untracked) == 0) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "manifest.csv")
    print(f"data root: {C.DATA_ROOT}")
    print(f"subjects : {', '.join(C.SUBJECTS)}\n")
    sys.exit(verify(out) if a.verify else (generate(out) and 0))
