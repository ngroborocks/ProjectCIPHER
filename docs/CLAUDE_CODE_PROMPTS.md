# Claude Code prompts — one module per task

Paste **one** block at a time into Claude Code from the repo root. Each block
tells it what exists, what to do, what not to touch, and a checklist it must
re-verify before it says "done". Do the modules in this order; each one is a
precondition for the next.

Global preamble (paste at the start of every session):
```
Read CLAUDE.md, README.md, and docs/DATA_AUDIT.md. Set CIPHER_DATA to the
folder containing Harshith_Recording/ and Omar_recoding_edited/. Work only on
the module named below. Before reporting done, re-run the acceptance checklist
line by line and paste the actual command output for each line.
```

---

## Task 1 — Environment + smoke test (no code changes)
```
Create a venv, install requirements.txt, then install torch with
`pip install torch --index-url https://download.pytorch.org/whl/cu128`.
Verify `python -c "import torch;print(torch.cuda.is_available(), torch.cuda.get_arch_list())"`
prints True and includes sm_120 (RTX 5090). Then run
`python scripts/audit_data.py` and `python scripts/build_cache.py`.
Do not modify any source file. Report the audit table and the trial counts.

Acceptance:
[ ] torch.cuda.is_available() == True and 'sm_120' in arch list
[ ] audit prints 25 rows; Harshith Two/Three/Four/Five show source=reconstructed
[ ] cache/harshith.npz has X=(994, 8, 375), test=200
[ ] cache/omar.npz has X=(690, 8, 375), 7 classes, test=140
```

## Task 2 — `emg_pipeline/io_brainflow.py`: robustness
```
Add unit tests in tests/test_io.py using a synthetic 24-column tab-separated
file written to tmp_path: (a) correct shape parses; (b) 23-column file raises
ValueError; (c) 30-second file raises ValueError('fragment'); (d) packet
counter wrap 255->0 is NOT counted as a drop; (e) a skipped packet IS.
Also make read_brainflow_csv tolerate a trailing empty line and a header row
starting with '%' (OpenBCI GUI export format) by skipping comment lines.
Do not change the Recording dataclass fields.

Acceptance:
[ ] pytest tests/test_io.py passes (5 tests)
[ ] build_cache still gives 994 / 690 trials
[ ] label_from_path('.../Four/Five/Recordings/x.csv') == 'Five' (deepest wins)
```

## Task 3 — `emg_pipeline/filters.py`: verify the chain numerically
```
Write tests/test_filters.py: generate 60 s of white noise plus 60 Hz and
120 Hz sinusoids at 1000 uV amplitude and a 40 Hz sinusoid at 10 uV. After
emg_filter(): (a) 60 Hz and 120 Hz attenuated by > 40 dB (Welch PSD);
(b) 40 Hz attenuated by < 1 dB; (c) 5 Hz attenuated by > 30 dB; (d) output
mean is ~0; (e) a unit impulse at sample 5000 produces a symmetric response
(zero-phase: energy before and after the impulse within 5 %). Add a
`plot_chain(rec)` helper (matplotlib, saved to results/filter_check.png) that
shows raw vs filtered PSD for one real file. Do not change cutoffs or order.

Acceptance:
[ ] pytest tests/test_filters.py passes (5 tests)
[ ] results/filter_check.png shows the 60 and 120 Hz peaks removed
[ ] mains_ratio() on a filtered signal is < 0.2 for every Harshith file
```

## Task 4 — `emg_pipeline/marker_repair.py`: validate and harden
```
Write tests/test_marker_repair.py. Using the six Harshith sessions that have
real markers (Zero, One, Six, Seven, Eight, Nine): call repair(rec, force=True)
and assert the reconstructed phase is within 150 ms of the first real marker
(modulo the period) for every session. Print the per-session error. Then add
a `--force` flag to scripts/audit_data.py that prints this table for any
subject. Add to repair(): if confidence < 1.2, mark source='low_confidence'
and return the markers anyway (dataset.py must then print a warning). Do not
change TEMPLATE_ON/OFF or BIAS_SAMPLES unless the test shows a consistent
bias > 50 ms, in which case update BIAS_SAMPLES and report the new value.

Acceptance:
[ ] all six sessions within 150 ms; mean |error| reported
[ ] Harshith Two/Three/Four/Five still reconstruct with confidence >= 1.4
[ ] Omar Zero and Four still return source='unreliable'
[ ] build_cache trial counts unchanged (or report exactly what changed and why)
```

## Task 5 — `emg_pipeline/qc.py` + `epoching.py`: report, don't just drop
```
Make trial_mask also return the per-trial reason array (n,) of strings
('ok', 'amplitude', 'flat', 'imi', 'packet'). Store it in the .npz as
`qc_reason` for ALL trials (including dropped) alongside `qc_keep`, so we can
audit what was removed. Add scripts/plot_dropped.py that plots every dropped
trial (8 channels stacked) into results/qc/<subject>_<class>_<trial>.png.
Visually confirm the dropped Harshith trials are real artifacts and describe
each in one line. Do not change QC thresholds in config.py; if a threshold
looks wrong, say so with evidence and stop.

Acceptance:
[ ] .npz contains qc_keep and qc_reason; kept count still 994 / 690
[ ] results/qc/ contains one PNG per dropped trial (9 for Harshith)
[ ] one-line description of each dropped trial in the report
```

## Task 6 — `emg_pipeline/dataset.py`: split integrity
```
Write tests/test_dataset.py: (a) every session has exactly round(0.2*n) test
trials and they are the LAST ones by `order`; (b) folds(mode='blocked') never
puts a test-split trial in any fold; (c) folds(mode='session') yields 5 folds
whose test groups are disjoint session ids; (d) Normalizer fit on X[:10]
leaves X[:10] with per-channel mean ~0 / std ~1 and does NOT change when
applied to other data. Add `stats(name)` that prints trials per class per
split. Do not change TEST_FRAC.

Acceptance:
[ ] pytest tests/test_dataset.py passes (4 tests)
[ ] stats('harshith') shows 10 classes, ~80/20 per class
```

## Task 7 — `emg_pipeline/features.py`: feature sanity + speed
```
Vectorise hudgins() (no Python loop over trials) and make ar_coeffs() use
scipy.signal or numpy batched Levinson so 1000 trials take < 2 s. Add
tests/test_features.py asserting the vectorised outputs equal the current
loop version to 1e-6 on 50 random trials. Add a 'envelope' feature set: the
10 Hz envelope downsampled to 25 points per channel (200 dims). Register it
in FEATURE_SETS. Do not change burst_window().

Acceptance:
[ ] tests pass; hudgins on 994 trials < 0.5 s; ar < 2 s
[ ] train_classical --features envelope runs and reports a number
[ ] riemann/lda9+svm on harshith still 74.2 ± 3 %
```

## Task 8 — `emg_pipeline/classical.py` + `train_classical.py`: full sweep
```
Run the complete sweep on both subjects:
  python -m emg_pipeline.train_classical --subject harshith --mode blocked --perm 200
  python -m emg_pipeline.train_classical --subject omar --mode blocked --perm 200
Save results/classical_<subject>_blocked.json (already done by the script) and
write results/classical_summary.md: one table per subject, rows = feature x
model, columns = acc, f1, precision, recall, seconds. Bold the best. State the
permutation 95th percentile. Then run `python -m emg_pipeline.confound` for
both subjects and add the three-window table. Do NOT use --final-test. Do not
tune anything.

Acceptance:
[ ] results/classical_summary.md exists with both tables and confound rows
[ ] permutation 95th percentile reported for each subject
[ ] no --final-test was run (check results/ has no *_TEST.json)
```

## Task 9 — `emg_pipeline/cnn_lstm.py`: shape tests + fusion readiness
```
Write tests/test_cnn_lstm.py: (a) CNNLSTM()(torch.randn(4,8,375)).shape ==
(4,10); (b) parameter count between 80k and 120k; (c) Branch(n_ch=14) works
on (4,14,192) (future EEG input) and out_dim == 128; (d) forward pass with
batch size 1 in eval mode works (BatchNorm). Add a `pool` argument to Branch
with values 'mean' | 'last' | 'attn' (attn = single learned softmax attention
over time). Default stays 'mean'. Do not change conv kernel sizes or hidden
size.

Acceptance:
[ ] 4 tests pass on GPU
[ ] python -m emg_pipeline.cnn_lstm prints params in [80k,120k]
```

## Task 10 — `emg_pipeline/train_deep.py`: run and report
```
Run on the 5090:
  python -m emg_pipeline.train_deep --subject harshith --mode blocked --seeds 5
  python -m emg_pipeline.train_deep --subject omar --mode blocked --seeds 5
Log wall-clock per fold. Then a small ablation, 3 seeds each, harshith only:
(1) no augmentation, (2) pool='last', (3) pool='attn', (4) epoch window
[0.2,1.2] (change EPOCH in config temporarily, rebuild cache into
cache_burst/, restore). Write results/deep_summary.md comparing CNN-LSTM to
the best classical model from Task 8, with mean ± sd and seconds. Do NOT
run --final-test.

Acceptance:
[ ] results/cnn_lstm_<subject>_blocked.json for both subjects
[ ] results/deep_summary.md with the 4-row ablation table
[ ] total GPU time reported; config.py EPOCH restored to (0.0, 1.5)
```

## Task 11 — Final sealed test (run ONCE, last)
```
Freeze: the single best feature/model from Task 8 and the CNN-LSTM config
from Task 10. Run, exactly once each:
  python -m emg_pipeline.train_classical --subject harshith --final-test --feature <best> --model <best>
  python -m emg_pipeline.train_deep --subject harshith --final-test
and the same for omar. Write results/FINAL.md with CV number vs sealed-test
number side by side and the confusion matrices. If the test number is > 10
points below CV, say so plainly and do not re-run with different settings.

Acceptance:
[ ] exactly one *_TEST.json per subject per model family
[ ] results/FINAL.md written; no further edits to any module after this
```

## Task 12 (after new interleaved recordings exist) — honest protocol
```
Add the new subject dirs to config.SUBJECTS. Confirm that in the new files
several classes share one session id (dataset.py assigns session per FILE;
extend it to read a sidecar JSON of per-trial labels if one exists — spec:
{"cues": [{"sample": int, "label": str}, ...]} next to the CSV). Re-run Tasks
8 and 10 with --mode session. Re-run confound.py: REST and DC-only must now
be near chance. Report the before/after table.

Acceptance:
[ ] folds(mode='session') has multiple classes per session
[ ] confound REST window within 5 pts of chance
```
