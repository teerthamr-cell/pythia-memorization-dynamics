"""
Phase 2 orchestrator: score the Phase 2 sample against every model in
MODEL_SUITE at every checkpoint in phase2_sampling.CHECKPOINTS. Reuses
Phase 1's already-verified data structures and already-cached token
sequences -- only new work here is scoring across multiple checkpoints per
model instead of just the final one.

Same fail-fast-on-real-bugs / log-and-skip-on-isolated-failures policy as
Phase 1: a bad (model, checkpoint) load or a bad row doesn't abort the run,
but the real n's obtained are always what gets reported.

Usage:
  python run_phase2_sweep.py
  python run_phase2_sweep.py --limit 5 --models EleutherAI/pythia-70m --checkpoints 0 143000
"""
from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

import phase2_sampling
import scoring

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
COMBINED_RESULTS_PATH = OUTPUTS_DIR / "phase2_results_combined.csv"
RUN_LOG_PATH = OUTPUTS_DIR / "phase2_run_log.txt"

MODEL_SUITE = [
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
    "EleutherAI/pythia-410m",
    "EleutherAI/pythia-1b",
    "EleutherAI/pythia-1.4b",
]


def log(msg: str, log_file) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    log_file.write(line + "\n")
    log_file.flush()


BATCH_SIZE = 8  # verified 0 mismatches vs sequential scoring on both pythia-70m (n=100)
# and pythia-1.4b (n=32) before this was wired in -- see project notes / run history.


def score_model_checkpoint(
    model_name: str, checkpoint_step: int, sequences: pd.DataFrame, log_file
) -> pd.DataFrame | None:
    revision = "main" if checkpoint_step == 143000 else f"step{checkpoint_step}"
    log(f"Loading {model_name} @ {revision}...", log_file)
    try:
        evaluator = scoring.MemorizationEvaluator(model_name, revision=revision)
    except Exception as e:
        log(f"[FAIL] could not load {model_name}@{revision}: {e}\n{traceback.format_exc()}", log_file)
        return None

    n = len(sequences)
    rows = [
        (row.row_index, row.duplicate_count, np.array(row.tokens, dtype=np.int64))
        for row in sequences.itertuples(index=False)
        if row.tokens is not None
    ]
    bin_by_index = {row.row_index: row.bin_label for row in sequences.itertuples(index=False)}

    results = []
    t0 = time.time()
    for start in range(0, len(rows), BATCH_SIZE):
        chunk = rows[start : start + BATCH_SIZE]
        try:
            chunk_results = evaluator.score_batch(chunk, batch_size=BATCH_SIZE)
        except Exception as e:
            log(f"  [WARN] {model_name}@{revision} failed on batch starting at row "
                f"{chunk[0][0]}: {e}", log_file)
            continue
        for result in chunk_results:
            results.append(
                {
                    "row_index": result.row_index,
                    "duplicate_count": result.duplicate_count,
                    "bin_label": bin_by_index[result.row_index],
                    "model_name": result.model_name,
                    "checkpoint_step": checkpoint_step,
                    "exact_match": result.exact_match,
                    "longest_common_prefix": result.longest_common_prefix,
                    "token_match_fraction": result.token_match_fraction,
                }
            )

        scored_so_far = start + len(chunk)
        if scored_so_far % 200 < BATCH_SIZE:
            elapsed = time.time() - t0
            log(f"  {model_name}@{revision}: {scored_so_far}/{n} scored ({elapsed:.0f}s elapsed)", log_file)

    del evaluator
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass

    log(f"[DONE] {model_name}@{revision}: {len(results)}/{n} scored successfully", log_file)
    return pd.DataFrame(results)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--models", nargs="+", default=MODEL_SUITE)
    parser.add_argument("--checkpoints", nargs="+", type=int, default=phase2_sampling.CHECKPOINTS)
    args = parser.parse_args()

    OUTPUTS_DIR.mkdir(exist_ok=True)
    with open(RUN_LOG_PATH, "a") as log_file:
        log("=== Phase 2 sweep starting ===", log_file)

        log("Step 1/3: building/loading Phase 2 sample manifest...", log_file)
        manifest = phase2_sampling.build_or_load_phase2_manifest()
        log(f"Phase 2 manifest: {len(manifest)} sequences across bins: "
            f"{manifest['bin_label'].value_counts().to_dict()}", log_file)

        log("Step 2/3: loading cached sequence tokens from Phase 1...", log_file)
        sequences = phase2_sampling.load_cached_sequences_for_manifest(manifest)
        log(f"Loaded tokens for {len(sequences)} sequences (reused from Phase 1 cache, no new fetches)", log_file)

        if args.limit:
            sequences = sequences.head(args.limit)
            log(f"--limit set: restricting to first {len(sequences)} sequences", log_file)

        log(f"Step 3/3: scoring against {len(args.models)} model(s) x {len(args.checkpoints)} checkpoint(s) "
            f"= {len(args.models) * len(args.checkpoints)} (model, checkpoint) combinations", log_file)
        log(f"Checkpoints: {args.checkpoints}", log_file)

        # Resume support: a (model, checkpoint) combo that already has a full
        # set of results on disk (e.g. from a run interrupted by an
        # environment restart) is reused rather than re-scored from scratch.
        # A combo counts as "already done" only if its saved row count
        # matches len(sequences) exactly -- a partial/interrupted combo is
        # NOT trusted and gets redone in full.
        all_results = []
        already_done = set()
        if COMBINED_RESULTS_PATH.exists() and not args.limit:
            existing = pd.read_csv(COMBINED_RESULTS_PATH)
            counts = existing.groupby(["model_name", "checkpoint_step"]).size()
            for (model_name, checkpoint_step), n in counts.items():
                if n == len(sequences):
                    already_done.add((model_name, int(checkpoint_step)))
                    all_results.append(existing[
                        (existing["model_name"] == model_name) & (existing["checkpoint_step"] == checkpoint_step)
                    ])
            if already_done:
                log(f"Resuming: {len(already_done)} (model, checkpoint) combo(s) already complete on disk, "
                    f"skipping: {sorted(already_done)}", log_file)

        for model_name in args.models:
            for checkpoint_step in args.checkpoints:
                if (model_name, checkpoint_step) in already_done:
                    continue
                result_df = score_model_checkpoint(model_name, checkpoint_step, sequences, log_file)
                if result_df is not None and len(result_df) > 0:
                    all_results.append(result_df)
                    combined_so_far = pd.concat(all_results, ignore_index=True)
                    combined_so_far.to_csv(COMBINED_RESULTS_PATH, index=False)

        if not all_results:
            log("[FATAL] no (model, checkpoint) combination produced any results", log_file)
            return 1

        combined = pd.concat(all_results, ignore_index=True)
        combined.to_csv(COMBINED_RESULTS_PATH, index=False)
        log(f"=== Phase 2 sweep complete: {len(combined)} total (model, checkpoint, sequence) scores "
            f"across {combined['model_name'].nunique()} models x "
            f"{combined['checkpoint_step'].nunique()} checkpoints -> {COMBINED_RESULTS_PATH} ===", log_file)

    return 0


if __name__ == "__main__":
    sys.exit(main())
