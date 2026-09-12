# eeg_pipeline — EEG CNN-LSTM (sibling of `emg_pipeline`)

A self-contained EEG copy of the EMG deep-learning path: continuous filtering →
fixed 1.5 s epochs around each cue → per-channel z-score with **train-fold**
statistics → the same CNN-LSTM the EMG branch uses, sized for a 14-channel
montage. It mirrors `emg_pipeline` module-for-module so the two can later be
folded into one EMG+EEG fusion model (see
`docs/EMG_EEG_review_and_CNN_LSTM_spec.md` §5).

```
eeg_pipeline/
  config.py      single source of truth for EEG numbers (SR, band, montage, window, classes)
  filters.py     DC → 60 Hz notch → 1-40 Hz band-pass → common-average reference
  epoching.py    marker → (14, 192) windows, with optional pre-cue baseline correction
  dataset.py     OPEN THE EPOCHS: load/build cache/eeg_<subject>.npz, Normalizer, CV folds
  cnn_lstm.py    Conv filter-bank → BiLSTM → linear head  (14-ch, 192-sample input)
  train_deep.py  AdamW + cosine + augment + early stopping, GroupKFold CV
  evaluate.py    accuracy / precision / recall / macro-F1 / confusion matrix
```

## Run it today (no EEG hardware needed)

There is **no EEG capture code yet** — the project has never recorded EEG
(`docs/EMG_EEG_review_and_CNN_LSTM_spec.md` §3.2 item 8). So the pipeline runs
on a synthetic placeholder cache to prove it trains end to end:

```bash
python -m eeg_pipeline.cnn_lstm                         # model shape/param smoke test
python -m eeg_pipeline.dataset --synthetic synthetic    # write cache/eeg_synthetic.npz
python -m eeg_pipeline.train_deep --subject synthetic --seeds 1 --epochs 20
```

The synthetic cache is faint class-correlated templates in 1/f-ish noise, marked
`"synthetic": true` in its meta; `train_deep` prints a banner so its numbers are
never mistaken for real EEG results.

## What I assumed (from the spec — confirm these)

| Constant | Value | Source |
|---|---|---|
| Device / sample rate | Emotiv EPOC, **128 Hz** | spec §3.2 item 8 (EPOC X = 256 Hz) |
| Channels | **14** (AF3 F7 F3 FC5 T7 P7 O1 O2 P8 T8 FC6 F4 F8 AF4) | Emotiv 10-20 montage |
| Band / notch / ref | **1–40 Hz**, **60 Hz** notch, **CAR** | spec §4 "EEG branch" |
| Epoch window | **[0, 1.5 s] = 192 samples** | spec §5.2 inputs table |
| Baseline | pre-cue **[-0.2, 0] s** | spec §4 "baseline-correct with the pre-cue 200 ms" |
| Classes | same 10 digits, same marker codes as EMG | spec §5.2 "both marked by the same stimulus program" |
| CV | GroupKFold by session, last 20 % sealed as test | spec §4/§5.6 |

All of these live only in `config.py`. If the device is an EPOC X, changing
`SR = 256` is the single edit needed (and re-add `120.0` to `NOTCHES`).

## Wiring real EEG in (what I still need from you)

1. **Device + sample rate** — Emotiv EPOC (128 Hz) or EPOC X (256 Hz), or
   something else? Sets `config.SR`.
2. **File format of a recording** — BrainFlow CSV like the EMG side, Emotiv
   EDF/CSV, or `.npz` of epochs? There is no EEG reader yet; once I know the
   format I add `io_*.py` + the column map, then:
   - filter the continuous array and cut epochs with
     `dataset.epoch_recording(signals, markers)`, and
   - write the cache with `dataset.build_from_epochs(name, X, y, session, ...)`.
3. **Markers** — are EEG cues marked by the same `scripts/recorder.py` program
   (so `config.MARKER_CODES` matches), or a separate Emotiv marker stream?
4. **Classes** — digits (current default) or the word vocabulary?

The loader contract (what `build_from_epochs` writes and `train_deep` reads) is
fixed and matches spec §5.8: `X (N,14,192) float32`, `y (N,)`, `session (N,)`,
`order (N,)`, `split (N,)`. Point it at real epochs and nothing downstream
changes.
