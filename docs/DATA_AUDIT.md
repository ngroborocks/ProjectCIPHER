# Data audit — 22 Aug 2026

Pipeline reads **original** Harshith files (`Harshith_Recording/`) and the
`Omar_recoding_edited/` tree. Marker repair is done by the pipeline, not by hand.

## Harshith — 10 digits, all usable, 994 trials after QC (200 sealed test)
| digit | markers in original | what the pipeline did | notes |
|---|---|---|---|
| Zero, One, Six, Seven, Eight, Nine | 99–100 recorded | used as-is | Eight IMI 4.92–5.00 (one early press) |
| **Two, Three, Four, Five** | **0** | grid reconstructed from EMG envelope | the hand-edited grid (start=150) was wrong by +0.51 s for Four and +0.24 s for Five; Two/Three were within 50 ms |
QC dropped 9 trials total (amplitude). No packet drops. DC offsets −45…+15 mV (fine). 60 Hz is 7–20× the EMG band on the raw signal — a recording-environment problem; notches handle it for now.

Marker reconstruction accuracy, validated on the six sessions with real markers: error +20 to +120 ms (mean +40 ms, now subtracted). Labels for 2/3/4/5 are therefore correct to ~0.1 s; fine for a 1.5 s epoch, but report it.

## Omar — 7 digits usable, 690 trials after QC (140 sealed test)
| digit | status |
|---|---|
| One, Two, Three, Five, Six, Seven, Nine | 98–99 trials, recorded markers, OK |
| Zero | 78 s of data, 2 markers, 1550 s timestamp gap → **unusable**, must re-record |
| Four | 72 s, 719 packet drops, 17 irregular markers, DC 76 mV → **unusable**, re-record |
| Eight | 10.6 s fragment → **unusable**, re-record |
| "Four/Five" folder | 263 s / 50 markers, DC 74 mV; labelled Five by folder; shorter than the real Five file so not used. Ambiguous — do not use. |
Omar Three has DC up to 57 mV (electrode near rail) but signal is clean after filtering.

## Held-out test policy
`dataset.py` seals the **last 20 % in time of every session** (`split == "test"`).
Nothing — CV, hyper-parameter search, model selection, feature choice — touches it.
It is evaluated once, with `--final-test`, after all decisions are frozen. Because the
test block is temporally after the training blocks it also measures within-session drift.

## Confound control (Harshith, hudgins + LDA, blocked CV)
| window | accuracy |
|---|---|
| burst [0.2, 1.2 s] | 59.6 % |
| rest [3.0, 4.0 s] (no cue) | 37.2 % |
| DC mean/std only | **100 %** |
Session identity is fully recoverable from electrode offsets. Until digits are interleaved in one session, only the burst–rest difference (~22 pts) is evidence of decoding.

## What is still missing from the dataset
1. Interleaved-digit sessions (the only fix for the confound).
2. Omar Zero / Four / Eight.
3. A hardware or stimulus-program marker source (current markers are keypresses with ~10 ms jitter; four sessions had none at all).
4. Per-session impedance log and a sidecar JSON with the cue sequence (so labels never depend on folder names).
5. Any EEG data — none in the upload.
6. Rest/no-speech class (needed for a usable device: it must know when nothing was said).
