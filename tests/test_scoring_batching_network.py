"""Batched generation was added to scoring.py for throughput. This is not a
free optimization -- fp16 batched generation on MPS was found to give
numerically DIFFERENT results than sequential scoring at batch_size=16
(2/16 mismatches on real sequences, including one exact_match flip), almost
certainly an MPS fp16 precision issue (confirmed: fp32 eliminated it
entirely, 0/16). batch_size=8 was empirically verified as safe (0/100
mismatches on pythia-70m, 0/32 on pythia-1.4b) before being wired into
run_phase2_sweep.py. This test locks that verification in as a regression
check -- if a future dependency bump reintroduces batch-size-dependent
drift, this should catch it.

Run explicitly with: pytest -m network
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import scoring

pytestmark = pytest.mark.network

SEQUENCES_CACHE = Path(__file__).resolve().parent.parent / "src" / "outputs" / "phase1_sequences_cache.parquet"


def _load_sample_rows(n: int, seed: int):
    if not SEQUENCES_CACHE.exists():
        pytest.skip("requires outputs/phase1_sequences_cache.parquet -- run Phase 1 first")
    cache = pd.read_parquet(SEQUENCES_CACHE)
    sample = cache.sample(n=n, random_state=seed)
    import numpy as np

    return [
        (int(r.row_index), int(r.duplicate_count), np.array(r.tokens, dtype=np.int64))
        for r in sample.itertuples()
    ]


def test_batched_scoring_matches_sequential_at_batch_size_8_on_small_model():
    rows = _load_sample_rows(n=40, seed=42)
    evaluator = scoring.MemorizationEvaluator("EleutherAI/pythia-70m", revision="main")

    sequential = {
        idx: evaluator.score_sequence(idx, dup, toks) for idx, dup, toks in rows
    }
    batched = {r.row_index: r for r in evaluator.score_batch(rows, batch_size=8)}

    mismatches = [
        idx
        for idx in sequential
        if sequential[idx].exact_match != batched[idx].exact_match
        or sequential[idx].longest_common_prefix != batched[idx].longest_common_prefix
    ]
    assert mismatches == [], f"batch_size=8 diverged from sequential at indices: {mismatches}"
