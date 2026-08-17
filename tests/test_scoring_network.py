"""Integration test: does our scoring pipeline reproduce EleutherAI's own
published memorization labels? This is the core Phase 1 validation step --
if pythia-70m does NOT register exact_match=True on sequences EleutherAI
itself recorded as memorized by pythia-70m, nothing downstream (duplication-
count correlation, checkpoint dynamics) can be trusted.

Downloads the real pythia-70m model (~150MB in fp16). Run explicitly with:
pytest -m network
"""
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pile_access as pa
import scoring

pytestmark = pytest.mark.network

MEMORIZED_PARQUET = Path(__file__).resolve().parent.parent / "src" / "data_cache" / "duped.70m_memorized.parquet"


@pytest.fixture(scope="module")
def evaluator_70m():
    return scoring.MemorizationEvaluator("EleutherAI/pythia-70m", revision="main")


def test_reproduces_known_memorized_sequences(evaluator_70m):
    assert MEMORIZED_PARQUET.exists(), "run verify_data_structures.py first to populate data_cache/"
    df = pd.read_parquet(MEMORIZED_PARQUET)

    # Sample a handful of EleutherAI's own recorded "memorized by pythia-70m"
    # sequences and check our pipeline agrees under their own definition.
    sample = df.sample(n=8, random_state=0)
    agreements = 0
    for _, row in sample.iterrows():
        idx = int(row["index"])
        recorded_tokens = np.array(row["tokens"], dtype=np.uint16)
        result = evaluator_70m.score_sequence(idx, duplicate_count=-1, full_tokens=recorded_tokens)
        if result.exact_match:
            agreements += 1

    # Greedy decoding is deterministic and EleutherAI used the same protocol,
    # so we expect close to 8/8 agreement. We don't require literally 100%
    # (library/precision differences across transformers versions are
    # possible) but a majority disagreeing would mean the pipeline is broken.
    assert agreements >= 6, f"only {agreements}/8 known-memorized sequences reproduced as exact_match"


def test_scores_a_definitely_non_memorized_random_sequence_as_not_exact(evaluator_70m):
    # A sanity check in the other direction: an arbitrary training row that
    # was NOT in EleutherAI's memorized set for pythia-70m should almost
    # never come back as an exact match (it would be a surprising coincidence).
    full_tokens = pa.fetch_row_tokens(50_000_000)  # arbitrary index, far from any hand-picked example
    result = evaluator_70m.score_sequence(50_000_000, duplicate_count=-1, full_tokens=full_tokens)
    assert result.exact_match is False
