# Package Status

Generated 2026-08-17, at the end of the packaging pass that turned the working research
project into this public-facing repository.

## Files Created

Root: `README.md`, `PROJECT_SUMMARY.md`, `PI_GUIDE.md`, `REPRODUCIBILITY.md`, `LICENSE`,
`requirements.txt`, `.gitignore`, `AUDIT.md` (project root, one level up), `PACKAGE_STATUS.md`
(this file).

`results/`: `FIGURE_GUIDE.md`, 4 figures under `results/figures/`, 7 curated summary tables
under `results/tables/`.

`report/`: `REPORT.md` (markdown version with full academic structure — Abstract, Related
Work, References, etc.), `Pythia_Memorization_Report.docx` (the pre-existing polished
report, copied in unchanged).

`docs/`: `PHASE1_FINDINGS.md` through `PHASE4_FINDINGS.md`, copied unchanged from the
original project.

`src/`: 18 pipeline `.py` files, copied unchanged from the original project except for no
code/logic edits — only `tests/*.py` had their `sys.path` insertion lines mechanically
adjusted (one line each) to reference `../src` instead of the old flat layout, since `tests/`
moved to be a sibling of `src/` rather than nested with it. Two additional path constants
(in `test_scoring_batching_network.py` and `test_scoring_network.py`) got the same
mechanical fix for the same reason.

`tests/`: 11 test files, copied from the original project with the path fixes above.

## Files Modified (in the original project, not this repo)

None. The original working pipeline at `~/Desktop/Pythia_Memorization_Project/memorization/`
was left untouched except for one corrective action: `outputs/phase1_results_combined.csv`
was accidentally overwritten by a smoke test run during Step 1 of this packaging pass (see
`AUDIT.md` for the full incident) and was restored by rerunning `run_phase1_sweep.py` in
full. The restored file was verified to reproduce the exact original numbers (memorization
rates matched to the 4th decimal place across all 5 models, confirming the deterministic
scoring reproduced identically) before being trusted.

## Tests Passed

98/98 offline tests passing in this repository's `tests/` directory, verified after copying
into the new structure (confirms the path-reference fixes didn't break anything) and again
after the Phase 1 data restore completed:

```
98 passed, 6 deselected in ~100-110s
```

6 additional tests are marked `network` (hit live Hugging Face data/models) and were
verified passing during original development; not re-run during this packaging pass since
they require downloading a model and are not part of routine validation.

## Smoke-Test Result

`run_phase1_sweep.py --limit 5 --models EleutherAI/pythia-70m` completed successfully and
confirmed the pipeline runs end-to-end. It also surfaced a real incident (documented in
`AUDIT.md` and above) — the orchestrator has no separate output path for limited runs, so
it overwrote the real results file. This is now flagged explicitly in
`REPRODUCIBILITY.md`'s smoke-test instructions so it doesn't surprise anyone else. The
incident is fully resolved: the real 10,000-row file was regenerated and verified to
exactly reproduce the original numbers.

## Figures Selected

4, one per phase (see `results/FIGURE_GUIDE.md` for the full rationale for each):
`phase1_memorization_vs_duplication.png`, `phase2_memorization_vs_checkpoint.png`,
`phase3_marginal_effects_plot.png`, `phase4_roc_curve.png`. All copied unchanged from
existing output — none were regenerated for this packaging pass.

## Documentation Completed

README, PROJECT_SUMMARY, PI_GUIDE, REPRODUCIBILITY, FIGURE_GUIDE, REPORT.md, LICENSE — all
written this pass. AUDIT.md written at the start of this pass (before any restructuring).
Every number appearing in any of these documents was cross-checked against the actual saved
CSV outputs (see verification pass described in this session) — none were hand-typed
without a source.

**One real correction made during REPRODUCIBILITY.md's own verification:** the initial
draft's setup instructions (`python3 -m venv .venv`) were tested against a genuinely fresh
virtual environment and found to fail — the system default `python3` on macOS is often an
old version (3.9 was what this test environment had) that can't satisfy
`requirements.txt` (`numpy==2.5.2` requires Python ≥3.12). The instructions were corrected
to explicitly check and require a modern Python version, and re-verified successfully
against Python 3.14.6 before being finalized.

## Anything Still Missing

Nothing required. Two items were explicitly identified as optional next steps and are
documented as such in `PROJECT_SUMMARY.md`'s "Next Research Question" and in
`report/REPORT.md`'s "Future Work": a stronger predictability baseline (perplexity under a
model not trained on The Pile, replacing the current zlib-compression proxy), and a
secondary analysis layer that was reserved in the original project design but never had a
concrete question attached to it.

## Anything Intentionally Excluded from GitHub

- `.venv/` (1.3GB) — standard practice, rebuildable from `requirements.txt`.
- `src/data_cache/*.parquet` (986MB) — third-party downloaded reference data, not original
  to this project; download command provided in `REPRODUCIBILITY.md`.
- `src/outputs/phase1_sequences_cache.parquet` (300KB) — contains raw training-sequence
  token IDs, decodable back to Pile training-text excerpts; deliberately not redistributed
  (see `AUDIT.md` for the reasoning).
- Raw run logs (`*_run_log.txt`, `*_stdout.log`) — operational records of local runs, not
  scientific content; also contained local absolute file paths that would be stale/confusing
  post-restructuring.
- `.DS_Store`, `__pycache__/`, `.pytest_cache/`, Word's transient `~$*.docx` lock files.
- Hugging Face model cache (63GB) — lives at `~/.cache/huggingface`, outside this project
  directory entirely; was never a risk of being included.
- No credentials, API keys, tokens, or personal information of any kind were found anywhere
  in the repository (verified via explicit grep sweep, documented in `AUDIT.md`).
