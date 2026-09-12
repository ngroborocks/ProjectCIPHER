"""eeg_pipeline — EEG silent-speech decoding (CNN-LSTM), sibling of emg_pipeline.

A self-contained EEG copy of the EMG deep-learning path: continuous filtering
(1-40 Hz + 60 Hz notch + common-average reference) -> fixed 1.5 s epochs around
each cue marker -> per-channel z-score with train-fold statistics -> the same
CNN-LSTM the EMG branch uses, sized for a 14-channel montage.

The EEG *capture* format is not wired up yet (no EEG hardware I/O exists — see
docs/EMG_EEG_review_and_CNN_LSTM_spec.md §3.2 item 8). So `dataset` loads epochs
from the `.npz` contract defined in the spec (§5.8) and ships a synthetic
generator so the whole chain — model, training loop, CV — runs end to end today.
Point it at real epochs as soon as they exist. See README.md.
"""
