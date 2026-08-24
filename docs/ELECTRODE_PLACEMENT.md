# Electrode placement guide — ProjectCIPHER 8-channel facial sEMG

Print this and keep it at the recording station. This mapping is the
PROJECT STANDARD (matches the layout used for the Harshith/Omar dataset).
Do not renumber channels — models are trained on this exact channel order.
Photograph the face after placement and match the photo every session.

## Key / conventions

- **Ch N** = Cyton input pin N. Bipolar: each channel is a PAIR of snap
  electrodes; the channel records the voltage DIFFERENCE between them.
- **Pair spacing** ~20 mm center-to-center, both electrodes on the muscle
  belly, aligned along the fiber direction stated below.
- **Sides are mixed by design** (right cheek/jaw/neck, left lip ring) and
  must stay that way — swapping a site to the other face side changes the
  signal and breaks cross-session model transfer.
- **BIAS/GND:** one electrode on the mastoid bone behind the ear (or
  collarbone). Bony, muscle-free. A bad BIAS = 60 Hz on every channel.
- **SRB:** unused in bipolar mode.
- **Skin prep, every site, every session:** alcohol wipe → dry → light
  NuPrep/abrasive scrub → wipe. This is what prevents the DC-rail and
  60 Hz problems in the old data.
- **Contact check:** recorder.py shows live per-channel std before cueing.
  Flat = no contact; huge/railed = bad contact or gel bridge. Fix first.

## Channel map (PROJECT STANDARD)

| Ch | Muscle | Side | Placement | How to find it (ask the subject to…) | Role in speech |
|----|--------|------|-----------|--------------------------------------|----------------|
| 1 | Zygomaticus major | Right | 2 electrodes along the diagonal from cheekbone toward mouth corner | grin widely — the diagonal ridge across the cheek | pulls mouth corner up/back; spread vowels /i/ /e/ |
| 2 | Risorius | Right | 2 electrodes horizontally along the cheek beside the mouth corner | tight closed-lip sideways "fake smile" | pulls mouth corner straight sideways |
| 3 | Masseter | Right | 2 electrodes vertically on the jaw/cheek bulge | clench the teeth — it bulges | closes the jaw; every syllable's jaw-close |
| 4 | Anterior belly of digastric | Right of midline, under chin | 2 electrodes along the muscle under the chin, ~1–2 cm behind chin point | open the jaw against a fist under the chin | opens the jaw, lifts hyoid |
| 5 | Submental/suprahyoid complex (recorded as "Stylohyoid") | Right | 2 electrodes along the neck, posterior to the Ch 4 site, toward the throat notch | press tongue hard to the roof of the mouth | tongue-floor / hyoid — closest surface proxy for tongue |
| 6 | Levator labii superioris | **Left** | 2 electrodes vertically just lateral to the nose, above the lip | sneer / flare the upper lip | raises upper lip; labiodental /f/ /v/ |
| 7 | Depressor anguli oris | **Left** | 2 electrodes along the line pulling down from the mouth corner | exaggerated frown | pulls mouth corner down |
| 8 | Depressor labii inferioris | **Left** | 2 electrodes vertically just below mouth center-left | pull lower lip straight down, show bottom teeth | lowers bottom lip; /f/ /v/, open vowels |
| — | BIAS (ground) | either | mastoid bone behind the ear | the hard bone behind the earlobe | reference only, never on muscle |

**Paper note:** the true stylohyoid is deep and posterior — a surface pair at
the Ch 5 location records the submental/suprahyoid group generally. Describe
it that way in Methods; keep "Stylohyoid" only as the legacy channel name.

## Placement order that works in practice

1. BIAS on the mastoid first (everything is noise until it's on).
2. Under-chin/neck pair Ch 4, then Ch 5 (hardest to reach once cables hang).
3. Right side: masseter Ch 3, zygomaticus Ch 1, risorius Ch 2.
4. Left lip ring: Ch 6, Ch 7, Ch 8.
5. Tape cable slack to jaw/neck (cable tugs = the single-channel pops QC
   rejects).
6. Run recorder.py contact check; re-prep any flagged site.

## Quick troubleshooting

| Live-display symptom | Likely cause | Fix |
|---|---|---|
| One channel flat (~0 std) | snap not clicked / lead unplugged | re-seat snap, wiggle-test lead |
| One channel huge & constant | half-floating electrode, dried gel | re-prep skin, fresh electrode |
| ALL channels 60 Hz noisy | bad BIAS, or charger/mains nearby | re-prep BIAS; laptop on battery; move power bricks |
| Spikes when head moves | cable strain | tape a strain-relief loop |
| Two channels identical | gel bridge between a pair | wipe between electrodes, respace |

## Command-word set and why these words

Articulatory contrast is what the electrodes can see: jaw excursion
(Ch 3/4), lip spread vs round (Ch 1/2 vs 6/7/8), lip closure (bilabials),
labiodental contact (Ch 6/8), tongue-tip action (Ch 5, partially). The set
below was chosen so every word has a distinct jaw+lip signature:

| Word | Jaw | Lips | Distinguishing signature |
|---|---|---|---|
| eat | close | max spread | corner of the space; high zygo/risorius + high masseter |
| yes | mid | spread | spread with no lip closure; alveolar offset |
| no | mid→close | round offset | rounding without labial contact |
| stop | max open | bilabial offset | largest jaw excursion in the set |
| help | mid | bilabial offset | tongue-tip lateral, digastric-visible |
| food | close | labiodental onset, round | only labiodental onset; LLS (Ch 6) signature |
| pain | open→close | spread diphthong | bilabial onset into wide spread glide |
| left | mid | spread, labiodental offset | tongue-tip onset + LLS offset |
| time | open→close | neutral→bilabial | alveolar onset, wide excursion, bilabial closure |
| wash | max open | round onset | rounded onset into maximal aperture |

Feed to recorder.py as: eat,yes,no,stop,help,food,pain,left,time,wash
Keep the word list identical across all subjects and sessions.
