"""Integration tests that hit the real Hugging Face-hosted files. These are
deliberately NOT mocked: the whole point of this pipeline is trust built on
verified real data, so the ground truth here is EleutherAI's own published
values, not a fixture we wrote ourselves.

Run explicitly with: pytest -m network
Excluded from the default run (see pytest.ini) so the fast unit tests can be
run offline/instantly during normal development.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pile_access as pa

pytestmark = pytest.mark.network


def test_fetch_row_zero_matches_known_token_ids():
    # First tokens of row 0, confirmed by manual decode during Phase 1 setup
    # (decodes to " ODTS SAMs also enables selective growth of the second
    # metal onto the cores...", a real Pile passage).
    tokens = pa.fetch_row_tokens(0)
    assert len(tokens) == pa.ROW_TOKENS
    expected_first_10 = [26514, 6901, 32579, 84, 671, 13276, 13687, 3116, 273, 253]
    assert tokens[:10].tolist() == expected_first_10


def test_fetch_row_matches_eleutherai_recorded_memorized_tokens():
    # Cross-dataset check: EleutherAI/pythia-memorized-evals records the
    # tokens it evaluated for memorization at each index. If our independent
    # range-fetch from the raw training-data shards doesn't match, the index
    # spaces are NOT the same and nothing downstream can be trusted.
    import io

    import pandas as pd
    import requests

    url = (
        "https://huggingface.co/datasets/EleutherAI/pythia-memorized-evals/"
        "resolve/main/data/duped.70m-00000-of-00001-319f1171eab23260.parquet"
    )
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    df = pd.read_parquet(io.BytesIO(resp.content))

    # Check three different rows, not just one, to rule out a coincidental match.
    for i in (0, 100, 1000):
        row = df.iloc[i]
        idx = int(row["index"])
        recorded = np.array(row["tokens"], dtype=np.uint16)
        fetched = pa.fetch_row_tokens(idx)
        assert np.array_equal(fetched[: len(recorded)], recorded), f"mismatch at index {idx}"


def test_fetch_row_straddling_shard_boundary_is_internally_consistent():
    # The row identified in test_pile_access.py as straddling the shard-0/
    # shard-1 boundary should still assemble into a full, well-formed row
    # when actually fetched over the network (not just in the offset math).
    straddling_row = 7_320_644
    tokens = pa.fetch_row_tokens(straddling_row)
    assert len(tokens) == pa.ROW_TOKENS
    assert tokens.dtype == np.uint16
