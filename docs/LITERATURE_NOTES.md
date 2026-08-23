# Literature notes — what the 14 cited studies say that the draft / design has not yet used

Sources: the bibliography export (14 entries) and the 13 PDFs uploaded.

## Methods details you should match or explicitly justify deviating from
| Study | What they did | Gap in CIPHER |
|---|---|---|
| Meltzner et al. 2017 (laryngectomy SSR) | 8 sEMG sensors: 4 face + 4 neck; 20–450 Hz bandpass; **2000 Hz** sampling; phoneme-level HMM on 2 500-word vocabulary; WER 10.3 % | CIPHER samples at 250 Hz → usable band ends at 110 Hz. Most EMG power above that is lost. Either move to 500 Hz / a dedicated EMG amp, or state the limitation. |
| Vojtech et al. 2021 (JSLHR) | Same 8-site layout: 2 submental (digastric/mylohyoid/geniohyoid; platysma/mylohyoid/stylohyoid), 2 ventromedial neck (thyrohyoid/omohyoid/sternohyoid), 2 supralabial (zygomaticus/levator), 2 infralabial; **2222 Hz, 20–450 Hz** | Their neck sites capture tongue/hyoid movement; CIPHER has one submental site and no ventromedial neck site. "Stylohyoid" is listed as a *composite* site, not a single muscle — fix the draft's muscle list accordingly. |
| Inoue et al. 2025 (Interspeech, EEG+EMG fusion) | EMG at cheek, upper mouth, lower mouth, chin, throat; 64-word vocab; **20 sessions per participant, words randomised within session**; per-modality encoders + tokenizers; 95 % multi-subject vs 70 % single-subject | Confirms the interleaved-session protocol is standard. Their result that pooled multi-subject training beats single-subject is the strongest argument for recruiting more than 2 subjects before any deep model. |
| Ju et al. 2025 (IEEE TNSRE, EEG+EMG tones) | 12 subjects; characters **randomised**, 1.5 s on screen then rest; EMG over buccinator, mentalis and others; EMG alone gives highest accuracy, fusion helps marginally | Direct precedent for your ablation design (EMG-only vs EEG-only vs fusion). Note their cue length = your epoch length. Add a rest period *with jitter* (not fixed 5 s) so anticipation can't be learned. |
| Alonso-Vázquez et al. 2025 (Frontiers, EEG imagined speech) | 24 subjects, 5 words, EEGNet; pooling overt + imagined data gives +3–5 % on some pairs; multi-class ~chance-plus | Sets realistic expectations for the EEG branch: 10-class EEG alone will be near chance. Plan the paper around EMG ≫ EEG, fusion ≥ EMG. |
| Willett et al. 2023 (Nature) | Intracortical; 62 wpm, 9.1 % WER @50 words | Background only; cite correctly (the draft mixes [Willett] and [1]). |
| He et al. 2025 (VocalMind sEEG dataset) | Vocalized / mimed / imagined conditions in tonal language | Precedent for recording **vocalized + silent** matched conditions — the draft promises this but no vocalized data exists. |

## Physiology papers (these change how you describe subvocal EMG)
| Study | Finding | Implication |
|---|---|---|
| Garrity 1977 (Memory & Cognition review) | Subvocal EMG is low-amplitude; measured at chin, lip, tongue, larynx; subjects can suppress it; laryngeal activity correlates with reading difficulty | Your "silent articulation" is probably closer to *mouthed* speech (bursts 1.5–2.4× baseline) than true covert subvocalization. Define the condition precisely in Methods — mouthed vs. subvocal vs. imagined — and instruct participants consistently. |
| Helou et al. 2023 (J. Voice) | Intrinsic laryngeal muscles respond inconsistently during subvocalization; some increase, some decrease; only right cricothyroid significant | Do not claim laryngeal involvement; surface sites cannot reach ILMs anyway. |
| Bruder & Wöllner 2021 | Surface EMG over laryngeal region shows effects when imagining song/text | Supports adding a laryngeal/ventromedial neck surface site. |
| Parnin 2011 | Subvocal EMG detectable with a single throat electrode in developers | Low-cost precedent; cite for feasibility, not performance. |
| Martin & Acosta-Sojo 2021 (sEMG perspective) | sEMG is highly sensitive to placement, skin prep, crosstalk, inter-electrode distance | Log electrode positions photographically, standardise inter-electrode distance (20 mm), report impedance. Crosstalk between your 8 closely-spaced facial sites is real; mention it. |

## Reporting-standard papers (you cited them; follow them)
- **Keil et al. 2014** (Psychophysiology guidelines): report sampling rate, reference, filter type/order/cutoffs and whether zero-phase, artifact rejection criteria and *numbers rejected*, epoch definitions, number of trials per condition after rejection, and statistics with effect sizes. The current draft reports almost none of these; `docs/DATA_AUDIT.md` now has every number you need.
- **Boudewyn et al. 2023** (Managing EEG studies): impedance checks, pilot before the real cohort, pre-registered exclusion criteria, data-quality monitoring during collection. Their "check data quality the same day" rule would have caught the four marker-less Harshith sessions and the three broken Omar sessions.

## Things none of your citations cover but reviewers will expect
1. **Gaddy & Klein 2020/2021** (open-vocabulary silent speech from 8-ch facial EMG, sequence-to-sequence, audio alignment) — the draft mentions them without a reference entry.
2. **Kapur et al. 2018 (AlterEgo)** — mentioned in the draft, not in the bibliography.
3. **Lawhern et al. 2018 (EEGNet)** — you use it; cite it.
4. **Hudgins et al. 1993** — the time-domain feature set your best classical model uses.
5. **Barachant et al. 2012** — Riemannian tangent-space classification (your best feature set).
6. **Lopez-Larraz / Schultz 2017 ("Biosignal-based spoken communication: a survey")** — standard EMG-SSI survey.
7. A **no-speech / rest class** and **session-confound** discussion — no cited paper addresses it because none of them used one-class-per-session designs.
