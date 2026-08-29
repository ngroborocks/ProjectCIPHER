# Interleaved word decoding -- subject v_words

Ten words, ten sessions, **all ten words shuffled inside every session** (2026-08-27).

The word pilot could not separate *what was said* from *when it was recorded*: one
word per session meant session identity was a perfect label, and a DC-only probe
scored ~98%. This design breaks that link by construction. Everything below is
rendered from committed JSON by `scripts/interleaved_report.py`; nothing here
retrains.

## 1. Confound probes -- the point of the interleaved design

Three deliberately impoverished probes, each trained and scored exactly like the
real classifier. They ask: *how much of the headline number needs speech at all?*

| probe | what it sees | V interleaved (blocked) | V interleaved (session) | pilot Harshith | pilot B |
|---|---|---|---|---|---|
| **burst** | the cue window, full signal | 55.6% | 57.0% | 58.4% | 67.4% |
| **rest** | the inter-cue gap, no speech in it | 10.6% | 11.4% | 21.6% | 31.0% |
| **DC-only** | per-channel mean+sd -- *no waveform at all* | 30.2% | 27.0% | 98.0% | 98.3% |
| burst - rest | the speech-bearing margin | 45.0% | 45.6% | 36.8% | 36.5% |
| chance | | 10.0% | 10.0% | 10.0% | 10.0% |

*n = 782 epochs for burst/DC, 685 for rest (a rest window needs a full inter-cue gap after it, so the last cue of a session has none).*

**Read this first.** DC-only collapses from 98.0% / 98.3% in the pilot to 30.2% / 27.0% here. In the pilot a classifier could score ~98% on a per-channel mean and standard deviation -- two numbers per channel, no waveform, nothing that could possibly encode articulation. That is a recording-order fingerprint, not silent speech. Interleaving all ten words inside every session removes it by construction: what is left above chance is the ordinary amplitude difference between words, and the burst - rest margin (45.0% blocked, 45.6% session) is now carried by the cue window rather than by which session you were in.

### 1a. What is left in the DC probe

Splitting the DC feature into its two halves separates a true electrode offset
from raw loudness:

| DC feature | blocked | session | pilot (Harshith) |
|---|---|---|---|
| mean+sd (as reported) | 30.2% | 27.0% | 98.0% |
| mean only (pure electrode offset) | 7.6% | 10.6% | 98.5% |
| sd only (raw burst amplitude) | 32.9% | 29.3% | 67.2% |

The pilot's DC signal was almost entirely *offset*: mean-only alone scored 98.5%, i.e. the electrode baseline identified the word. Interleaved, mean-only falls to 7.6% / 10.6% (near chance), and what survives is sd-only -- how loud the burst was -- which is a real, if crude, property of the utterance rather than of the recording session.

## 2. Accuracy -- session-mode vs blocked

`blocked` = GroupKFold over contiguous blocks; `session` = GroupKFold over the
recording session. In the pilot these two were the same split wearing different
names, because a session *was* a word. Here they are genuinely different questions,
and `session` is the honest one: **train on nine sessions, test on a session the
model has never seen.**

| model | blocked | session | session - blocked |
|---|---|---|---|
| best classical (`riemann/lda`) | 70.5 +/- 2.8% | 68.2 +/- 3.5% | -2.2 pts |
| best classical in session mode (`riemann/ensemble`) | 69.9 +/- 3.2% | 69.1 +/- 2.8% | -0.8 pts |
| **CNN-LSTM** | 88.2 +/- 2.9% | 87.6 +/- 3.3% | -0.6 pts |

Chance = 10.0% (10 words, near-balanced).
Permutation chance (blocked) = 9.8% mean, 11.8% at p95 -- every accuracy above is far outside it.
Permutation chance (session) = 9.8% mean, 11.9% at p95 -- every accuracy above is far outside it.

> WARNING: `ensemble` took the best-model slot in session mode. It is the one cell in the sweep that is not reproducible run-to-run; do not quote it as the headline without re-running it.

**The result that matters:** holding out a whole unseen session costs 0.6 pts (88.2 +/- 2.9% blocked -> 87.6 +/- 3.3% session), well inside the seed spread either way. A model that had been riding session identity would fall apart when the session became the held-out unit. This one does not, which is the strongest evidence in this report that it is decoding the utterance.

## 3. Cross-subject transfer

Train on one subject, test on another, same ten words. `+rc` re-centres the target
subject's features on its own mean first (unsupervised, label-free adaptation).

| direction | n train | n test | `hudgins/lda` | `hudgins/svm_rbf` | `hudgins+ar/lda` | `riemann/lda` | `riemann/lda9+svm` | best |
|---|---|---|---|---|---|---|---|---|
| `v_words->harshith_words` | 781 | 723 | 12.9% | 12.4% | 13.8% | 20.2% | 17.6% | **20.2%** |
| `v_words->harshith_words+rc` | 781 | 723 | 14.8% | 14.9% | 15.8% | 23.0% | 17.8% | **23.0%** |
| `harshith_words->v_words` | 577 | 976 | 18.6% | 16.8% | 18.9% | 25.1% | 12.7% | **25.1%** |
| `harshith_words->v_words+rc` | 577 | 976 | 17.6% | 15.8% | 17.6% | 21.2% | 18.1% | **21.2%** |
| `v_words->b_words` | 781 | 937 | 11.2% | 11.6% | 13.2% | 17.8% | 9.9% | **17.8%** |
| `v_words->b_words+rc` | 781 | 937 | 20.5% | 18.0% | 20.9% | 15.2% | 13.1% | **20.9%** |
| `b_words->v_words` | 750 | 976 | 14.3% | 10.8% | 13.2% | 12.0% | 10.1% | **14.3%** |
| `b_words->v_words+rc` | 750 | 976 | 22.7% | 21.4% | 24.7% | 23.0% | 15.8% | **24.7%** |

Chance = 10.0%.

Cross-subject transfer is at or barely above chance in every direction, with and
without re-centring. Ten words of silent speech do not survive a change of face:
electrode placement, anatomy and articulation style differ enough that a decoder is
subject-specific. This matches the pilot and is the expected result; it is reported
here so the interleaved numbers cannot be mistaken for a claim of subject
independence.

## 4. Per-session breakdown

Leave-one-session-out: each row trains on the other nine sessions and tests on the
one named. Same protocol as `session` mode above, resolved per fold.

| held-out session | n test | acc | f1 |
|---|---|---|---|
| 0 | 78 | 78.2% | 0.778 |
| 1 | 78 | 69.2% | 0.669 |
| 2 | 78 | 73.1% | 0.722 |
| 3 | 78 | 79.5% | 0.798 |
| 4 | 78 | 75.6% | 0.738 |
| 5 | 78 | 67.9% | 0.699 |
| 6 | 78 | 62.8% | 0.609 |
| 7 | 79 | 73.4% | 0.731 |
| 8 | 78 | 52.6% | 0.523 |
| 9 | 78 | 60.3% | 0.607 |
| **mean** | | **69.3%** +/- 8.6 | |

Spread across sessions is 52.6% - 79.5%. No session is an outlier large enough to be carrying the result on its own.

### Most discriminative channel pair per word

Channel numbers are Cyton channels as laid out in `docs/ELECTRODE_PLACEMENT.md`
(do not renumber).

| word | channels | separation |
|---|---|---|
| Eat | Ch 1, Ch 2 | -0.98, -0.85 |
| Food | Ch 1, Ch 5 | +1.22, -0.85 |
| Help | Ch 2, Ch 3 | +1.07, +0.80 |
| Left | Ch 5, Ch 7 | +1.25, +1.05 |
| No | Ch 8, Ch 7 | -1.45, -1.34 |
| Pain | Ch 8, Ch 6 | +1.49, +1.07 |
| Stop | Ch 5, Ch 3 | +0.41, +0.26 |
| Time | Ch 6, Ch 4 | -0.44, +0.36 |
| Wash | Ch 8, Ch 7 | -0.52, -0.39 |
| Yes | Ch 1, Ch 2 | -1.19, -1.02 |

---

*Regenerate this report:* `python scripts/interleaved_report.py` (reads JSON only).

*Rebuild its inputs:* `python scripts/build_interleaved_cache.py` then
`python scripts/verify_interleaved_cache.py` then `python scripts/interleaved_pilot.py`,
plus `python -m emg_pipeline.train_classical --subject v_words --mode {blocked,session}`
and `python -m emg_pipeline.train_deep --subject v_words --mode {blocked,session}`.
