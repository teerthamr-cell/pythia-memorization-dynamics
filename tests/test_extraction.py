import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import extraction


def test_fetch_row_with_retry_returns_tokens_on_first_success():
    fake_tokens = np.arange(2049, dtype=np.uint16)
    with patch("extraction.pa.fetch_row_tokens", return_value=fake_tokens) as mock_fetch:
        result = extraction._fetch_row_with_retry(0)
    assert result == list(range(64))
    assert mock_fetch.call_count == 1


def test_fetch_row_with_retry_succeeds_after_transient_failures():
    fake_tokens = np.arange(2049, dtype=np.uint16)
    side_effects = [requests.RequestException("timeout"), requests.RequestException("timeout"), fake_tokens]
    with patch("extraction.pa.fetch_row_tokens", side_effect=side_effects) as mock_fetch:
        with patch("extraction.time.sleep"):  # don't actually wait during tests
            result = extraction._fetch_row_with_retry(0, max_attempts=3)
    assert result == list(range(64))
    assert mock_fetch.call_count == 3


def test_fetch_row_with_retry_returns_none_after_exhausting_attempts():
    with patch("extraction.pa.fetch_row_tokens", side_effect=requests.RequestException("down")) as mock_fetch:
        with patch("extraction.time.sleep"):
            result = extraction._fetch_row_with_retry(0, max_attempts=3)
    assert result is None
    assert mock_fetch.call_count == 3


def test_fetch_row_with_retry_does_not_swallow_unexpected_exception_types():
    # Only network/runtime errors should be retried -- a bug elsewhere
    # (e.g. a TypeError from a code change) must still surface loudly.
    with patch("extraction.pa.fetch_row_tokens", side_effect=TypeError("bug")):
        with pytest.raises(TypeError):
            extraction._fetch_row_with_retry(0)


def test_manifest_is_deterministic_given_fixed_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(extraction, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(extraction, "MANIFEST_PATH", tmp_path / "manifest.csv")
    monkeypatch.setattr(extraction, "DUP_COUNTS_PARQUET", extraction.DUP_COUNTS_PARQUET)

    if not extraction.DUP_COUNTS_PARQUET.exists():
        pytest.skip("requires the cached duplicate-counts parquet (run verify_data_structures.py first)")

    monkeypatch.setattr(extraction, "TARGET_PER_BIN", 5)
    df1 = extraction.build_or_load_manifest()
    (tmp_path / "manifest.csv").unlink()
    df2 = extraction.build_or_load_manifest()
    assert df1.equals(df2)
    assert set(df1["bin_label"]) <= {
        "1-1", "2-4", "5-16", "17-64", "65-256", "257-1024", "1025-4096", "4097+"
    }
