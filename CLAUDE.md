# ProjectCIPHER — context for Claude Code

EMG silent-speech decoding. Package: `emg_pipeline/`. Read `README.md` and
`docs/DATA_AUDIT.md` before touching anything.

Hard rules
- `emg_pipeline/config.py` is the only place numbers live. Never hard-code a
  sample rate, band edge, window, or class name anywhere else.
- Never read `split == "test"` rows except in the `--final-test` path.
- Never normalise with statistics that include test/validation trials.
- Filters run on the continuous recording, never on epochs.
- Markers come from `marker_repair.repair()`, never from the raw marker column
  directly, and never from a hand-typed grid.
- Every change must keep `python scripts/build_cache.py harshith` producing
  994 trials and `python -m emg_pipeline.train_classical --subject harshith
  --features riemann --models lda9+svm` within ±3 pts of 74.2 %.
- Work on ONE module per task. Do not refactor neighbouring modules.
- After finishing a module, re-read the module's acceptance checklist in
  `docs/CLAUDE_CODE_PROMPTS.md` and verify every line before reporting done.
- Data lives at `$CIPHER_DATA` (BrainFlow CSVs). Never commit data or `cache/`.
