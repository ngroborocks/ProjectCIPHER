# Setup notes — Windows + RTX 5090

Verified 23 Aug 2026 on Windows 11, RTX 5090 (sm_120), driver 591.86 / CUDA 13.1.
Two steps in the README's quick-start silently do the wrong thing on this platform.
Both produce a setup that *looks* installed and then fails the acceptance checks.

## 1. `pip install torch --index-url .../cu128` can silently no-op

The README's two-step install:

```bash
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Step 1 resolves `torch>=2.7` from PyPI to **2.13.0**, and the Windows PyPI wheel is
**CPU-only** — `torch.version.cuda is None`, `get_arch_list() == []`.

Step 2 then prints `Requirement already satisfied` and installs nothing, because the
cu128 index tops out at **2.11.0+cu128** and pip sees 2.13.0 > 2.11.0 as satisfying
`torch`. You are left with a CPU build.

Pin the version explicitly instead (still satisfies `requirements.txt`'s `torch>=2.7`):

```bash
py -3.12 -m venv .venv                 # NOT 3.14 — no cu128 wheels for it
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128
```

Always verify, never trust pip's "already satisfied" here:

```bash
python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_arch_list())"
# True ['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']
```

`sm_120` is the RTX 5090 (compute capability 12.0). If the list is empty you have the
CPU wheel; if it lacks `sm_120` the GPU will fall back or error in `train_deep`.

## 2. `CIPHER_DATA` must contain ONLY the two trees the pipeline uses

The `Recordingsall` archive extracts to **five** subfolders (50 CSVs total):

```
Recordingsall/
  Harshith_Recording/          <- used  (10 CSVs)
  Harshith_Recording_edited/   <- decoy, hand-placed grids; Four is +0.5 s off
  Omar_recoding/               <- decoy
  Omar_recoding_edited/        <- used  (15 CSVs)
  digit_eeg_model/             <- no CSVs
```

`config.SUBJECTS` names only `Harshith_Recording` and `Omar_recoding_edited`, but
`scripts/audit_data.py` walks `Path(DATA_ROOT).rglob("*.csv")`. Pointing `CIPHER_DATA`
at `Recordingsall/` therefore audits all 50 files and prints **50 rows instead of 25**,
including the hand-edited grids that `docs/DATA_AUDIT.md` says not to trust.

Give `CIPHER_DATA` a root holding only the two real trees. On Windows, NTFS directory
junctions avoid copying 1.1 GB and leave the archive intact — `rglob` follows them:

```bat
mkdir %USERPROFILE%\Desktop\CipherData
mklink /J %USERPROFILE%\Desktop\CipherData\Harshith_Recording   %USERPROFILE%\Desktop\Recordingsall\Harshith_Recording
mklink /J %USERPROFILE%\Desktop\CipherData\Omar_recoding_edited %USERPROFILE%\Desktop\Recordingsall\Omar_recoding_edited
setx CIPHER_DATA %USERPROFILE%\Desktop\CipherData
```

Do **not** fix this by editing `config.py` — per `CLAUDE.md`, `config.py` is the only
place numbers live, and the data root is meant to be supplied by the environment.

## Expected output after a correct setup

```
python scripts/audit_data.py     -> 25 rows; Harshith Two/Three/Four/Five = reconstructed
python scripts/build_cache.py    -> cache/harshith.npz  X=(994, 8, 375)  test=200
                                    cache/omar.npz      X=(690, 8, 375)  test=140  (7 classes)
```

Harshith per-digit trials: Zero 98, One 99, Two 99, Three 100, Four 101, Five 100,
Six 100, Seven 99, Eight 98, Nine 100 (QC dropped 9, all amplitude).

Omar per-digit trials: One 99, Two 99, Three 98, Five 98, Six 99, Seven 99, Nine 98
(QC dropped 9, all amplitude). Zero and Four are skipped as unreliable-marker sessions
and Eight has no usable file, which is why Omar is 7 classes — see `docs/DATA_AUDIT.md`.
