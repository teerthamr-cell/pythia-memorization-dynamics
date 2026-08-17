# Reproducibility

## Environment

- **Python: 3.12 or newer is required** (developed and verified against 3.14.6).
  `numpy==2.5.2` in `requirements.txt` genuinely requires Python ≥3.12 (confirmed by
  testing installation against Python 3.9 — it fails outright, not just a stale-pip issue).
  Check your default interpreter before creating the venv:

  ```bash
  python3 --version
  ```

  On macOS in particular, the system default `python3` (`/usr/bin/python3`) is often an old
  version (3.9 on many machines) that is **not** what this project needs, even if a newer
  Python is also installed. If `python3 --version` shows below 3.12, use an explicit modern
  interpreter instead, e.g. `python3.12 -m venv .venv` or the path to your Anaconda/pyenv
  Python.
- **Hardware this ran on:** a single Apple Silicon Mac, 8GB unified memory. This is why
  Pythia 6.9B/12B were excluded from every phase — they don't comfortably fit. Anything up
  to 1.4B ran fine; a machine with more memory could extend this to the larger sizes without
  code changes (just add them to `MODEL_SUITE` in the relevant `run_phase*_sweep.py`).
- **GPU:** used Apple's MPS backend automatically when available (`torch.backends.mps`),
  falls back to CPU otherwise. No CUDA-specific code.

## Setup

```bash
python3 --version              # confirm >= 3.12 first (see note above)
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

This was tested end-to-end in a genuinely fresh virtual environment as part of preparing
this repository, which is how the Python-version requirement above was caught.

## Running the Tests

```bash
cd tests
python -m pytest .
```

This runs 98 tests offline in about 2 minutes (verified: `98 passed, 6 deselected in ~100s`
on the reference machine). No network access or model downloads required — these are unit
tests plus a handful of tests using small synthetic fixtures.

6 additional tests are marked `network` and are excluded by default (see `pytest.ini`).
They hit real Hugging Face-hosted data and download the smallest Pythia model (~150MB) to
verify the pipeline reproduces EleutherAI's own published memorization labels. Run them
explicitly with:

```bash
python -m pytest . -m network
```

## Running a Smoke Test

```bash
cd src
python run_phase1_sweep.py --limit 5 --models EleutherAI/pythia-70m
```

Scores 5 sequences against the smallest model only — takes under a minute once the model is
cached, and verifies data-structure checks, sampling, and scoring all work end-to-end.

**Important:** this writes to `src/outputs/phase1_results_combined.csv`, the same file the
full Phase 1 run produces — running the smoke test will overwrite that file with just the 5
smoke-test rows. If you're using git, this is easily recoverable
(`git checkout -- src/outputs/phase1_results_combined.csv`); if not, back the file up first.
This is a known rough edge in the original orchestrator script, not a bug introduced by this
packaging pass — flagged here rather than silently worked around.

## Running Individual Phases

Each phase's orchestrator can be run standalone from `src/`. All of these are genuinely
expensive (real model downloads and inference) — approximate runtimes below are from actual
logged runs on the reference machine, not estimates.

```bash
cd src

# Phase 1 (~1h50m observed: 5 models x 2,000 sequences at final checkpoint)
python run_phase1_sweep.py
python descriptive_analysis.py
python write_findings_summary.py

# Phase 2 (~4h15m observed: 5 models x 6 checkpoints x 1,100 sequences; includes
# resume logic, so a rerun after an interruption picks up where it left off)
python run_phase2_sweep.py
python phase2_analysis.py
python write_phase2_findings.py

# Phase 3 (fast: reuses Phase 2's saved results, no new model inference)
python predictability_baseline.py
python phase3_regression.py
python write_phase3_findings.py

# Phase 4 (fast: reuses Phase 1's saved results, no new model inference)
python phase4_prediction.py
python write_phase4_findings.py
```

## Running the Complete Pipeline

There is no single "run everything" script — Phases 1 and 2 are the expensive, hours-long
steps, and Phases 3/4 depend on their saved output rather than re-running inference. Run
Phase 1, then Phase 2, then Phases 3 and 4 in either order, as shown above.

## External Data/Models Required

Nothing needs to be downloaded manually to run the tests or the smoke test. Running the full
phases will automatically fetch, via `src/pile_access.py`'s targeted HTTP range requests,
the specific Pythia training-data rows needed — never the full ~600GB training corpus — plus
the Pythia model checkpoints themselves (each checkpoint is a separate download; running all
6 tested checkpoints across all 5 model sizes downloads on the order of tens of GB).

One dataset is used by the sampling step and is not auto-downloaded by any script in this
repository (a deliberate choice — see `AUDIT.md`): EleutherAI's per-sequence duplication-
count table. To reproduce sampling from scratch:

```bash
curl -L -o src/data_cache/duped_num_duplicates.parquet \
  "https://huggingface.co/datasets/usvsnsp/duped-num-duplicates/resolve/main/data/train-00000-of-00001-0af281fb929b7d87.parquet"
```

This file is ~937MB and is excluded from the repository via `.gitignore` for that reason.
