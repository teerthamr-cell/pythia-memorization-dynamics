"""
Phase 1 orchestrator: verify data structures, build/load the fixed sample
manifest, fetch/cache the sampled sequences, score all of them against every
model in MODEL_SUITE, and combine results. Runs in order and stops (fails
fast) on any step where a genuine bug would invalidate everything downstream
(data-structure verification, manifest/sequence-cache construction). A single
model failing to load or a single sequence failing to fetch does NOT abort
the whole run -- those are logged and excluded, and the real resulting
sample sizes are what get reported, never the original targets.

Usage:
  python run_phase1_sweep.py                  # full 2000-sequence x 5-model run
  python run_phase1_sweep.py --limit 5 --models EleutherAI/pythia-70m  # smoke test
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import extraction
import scoring
import verify_data_structures

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
COMBINED_RESULTS_PATH = OUTPUTS_DIR / "phase1_results_combined.csv"
RUN_LOG_PATH = OUTPUTS_DIR / "phase1_run_log.txt"

MODEL_SUITE = [
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "EleutherAI/pythia-1b",
    "EleutherAI/pythia-1.4b",
]
CHECKPOINT = "main"  # final trained checkpoint; per-checkpoint dynamics is Phase 2, not this run


def log(msg: str, log_file) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    log_file.write(line + "\n")
    log_file.flush()


def score_model(model_name: str, sequences: pd.DataFrame, log_file) -> pd.DataFrame | None:
    log(f"Loading {model_name} (checkpoint={CHECKPOINT})...", log_file)
    try:
        evaluator = scoring.MemorizationEvaluator(model_name, revision=CHECKPOINT)
    except Exception as e:
        log(f"[FAIL] could not load {model_name}: {e}\n{traceback.format_exc()}", log_file)
        return None

    results = []
    n = len(sequences)
    t0 = time.time()
    for i, row in enumerate(sequences.itertuples(index=False)):
        if row.tokens is None:
            continue
        try:
            tokens = np.array(row.tokens, dtype=np.int64)
            result = evaluator.score_sequence(row.row_index, row.duplicate_count, tokens)
            results.append(
                {
                    "row_index": result.row_index,
                    "duplicate_count": result.duplicate_count,
                    "bin_label": row.bin_label,
                    "model_name": result.model_name,
                    "checkpoint": result.checkpoint,
                    "exact_match": result.exact_match,
                    "longest_common_prefix": result.longest_common_prefix,
                    "token_match_fraction": result.token_match_fraction,
                }
            )
        except Exception as e:
            log(f"  [WARN] {model_name} failed on row {row.row_index}: {e}", log_file)

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            log(f"  {model_name}: {i + 1}/{n} sequences scored ({elapsed:.0f}s elapsed)", log_file)

    del evaluator
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass

    log(f"[DONE] {model_name}: {len(results)}/{n} sequences scored successfully", log_file)
    return pd.DataFrame(results)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only score the first N sequences (smoke test)")
    parser.add_argument("--models", nargs="+", default=MODEL_SUITE)
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(exist_ok=True)
    with open(RUN_LOG_PATH, "a") as log_file:
        log("=== Phase 1 sweep starting ===", log_file)

        log("Step 1/4: verifying data structures...", log_file)
        try:
            verify_data_structures.main()
        except SystemExit as e:
            log(f"[FATAL] data structure verification failed: {e}", log_file)
            return 1
        log("Data structure verification passed.", log_file)

        log("Step 2/4: building/loading sample manifest...", log_file)
        manifest = extraction.build_or_load_manifest()
        log(f"Manifest: {len(manifest)} sequences across bins: "
            f"{manifest['bin_label'].value_counts().to_dict()}", log_file)

        log("Step 3/4: fetching/caching sequence tokens...", log_file)
        sequences = extraction.build_or_load_sequence_cache(manifest)
        n_ok = sequences["tokens"].notna().sum()
        log(f"Sequence cache: {n_ok}/{len(sequences)} fetched successfully", log_file)

        if args.limit:
            sequences = sequences.head(args.limit)
            log(f"--limit set: restricting to first {len(sequences)} sequences", log_file)

        log(f"Step 4/4: scoring against {len(args.models)} model(s): {args.models}", log_file)
        all_results = []
        for model_name in args.models:
            model_df = score_model(model_name, sequences, log_file)
            if model_df is not None and len(model_df) > 0:
                all_results.append(model_df)
                # incremental save after every model so a later crash doesn't lose earlier work
                combined_so_far = pd.concat(all_results, ignore_index=True)
                combined_so_far.to_csv(COMBINED_RESULTS_PATH, index=False)

        if not all_results:
            log("[FATAL] no model produced any results", log_file)
            return 1

        combined = pd.concat(all_results, ignore_index=True)
        combined.to_csv(COMBINED_RESULTS_PATH, index=False)
        log(f"=== Phase 1 sweep complete: {len(combined)} total (model, sequence) scores "
            f"across {combined['model_name'].nunique()} models -> {COMBINED_RESULTS_PATH} ===", log_file)

    return 0


if __name__ == "__main__":
    sys.exit(main())
