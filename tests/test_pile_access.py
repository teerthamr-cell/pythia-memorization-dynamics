"""Unit tests for pile_access.py's byte-offset/shard math. No network calls --
these must pass before any code that depends on pile_access is trusted."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import pile_access as pa


def test_constants_match_confirmed_values():
    # These numbers were confirmed against the live HF files in
    # verify_data_structures.py; a change here should only ever follow a new
    # confirmed reading of the real files, never be adjusted to make a test pass.
    assert pa.ROW_TOKENS == 2049
    assert pa.TOKEN_BYTES == 2
    assert pa.ROW_BYTES == 4098
    assert pa.TOTAL_ROWS == 146_432_000
    assert pa.SHARD_BYTES == 30_000_000_000
    assert pa.NUM_SHARDS == 21


def test_total_bytes_equals_sum_of_confirmed_shard_sizes():
    # Shard sizes independently confirmed via HEAD requests: shards 0..19 are
    # exactly 30,000,000,000 bytes, shard 20 (the remainder) is 78,336,000.
    confirmed_total = 20 * 30_000_000_000 + 78_336_000
    assert pa.TOTAL_BYTES == confirmed_total


def test_row_zero_is_a_single_span_at_shard_zero():
    spans = pa.row_byte_spans(0)
    assert spans == [(0, 0, pa.ROW_BYTES)]


def test_row_at_end_of_shard_zero_is_a_single_span():
    # Last row that fits entirely within shard 0.
    last_full_row_in_shard0 = (pa.SHARD_BYTES // pa.ROW_BYTES) - 1
    spans = pa.row_byte_spans(last_full_row_in_shard0)
    assert len(spans) == 1
    shard_index, offset, length = spans[0]
    assert shard_index == 0
    assert length == pa.ROW_BYTES
    assert offset + length <= pa.SHARD_BYTES


def test_row_straddling_shard_boundary_returns_two_spans():
    # Row 7,320,644 starts at byte 29,999,999,112 and ends at
    # 30,000,003,210 -- it crosses the shard-0/shard-1 boundary at
    # byte 30,000,000,000.
    straddling_row = 7_320_644
    start = straddling_row * pa.ROW_BYTES
    assert start < pa.SHARD_BYTES < start + pa.ROW_BYTES, (
        "test fixture assumption broken -- recompute straddling_row"
    )

    spans = pa.row_byte_spans(straddling_row)
    assert len(spans) == 2

    shard0, off0, len0 = spans[0]
    shard1, off1, len1 = spans[1]
    assert shard0 == 0
    assert shard1 == 1
    assert off1 == 0
    assert off0 + len0 == pa.SHARD_BYTES
    assert len0 + len1 == pa.ROW_BYTES


def test_last_row_is_in_final_shard():
    spans = pa.row_byte_spans(pa.TOTAL_ROWS - 1)
    assert len(spans) == 1
    shard_index, offset, length = spans[0]
    assert shard_index == pa.NUM_SHARDS - 1
    assert length == pa.ROW_BYTES
    final_shard_size = pa.TOTAL_BYTES - (pa.NUM_SHARDS - 1) * pa.SHARD_BYTES
    assert offset + length == final_shard_size


@pytest.mark.parametrize("bad_index", [-1, pa.TOTAL_ROWS, pa.TOTAL_ROWS + 1000])
def test_out_of_range_row_index_raises(bad_index):
    with pytest.raises(ValueError):
        pa.row_byte_spans(bad_index)


def test_shard_name_formatting():
    assert pa.shard_name(0) == "document-00000-of-00020.bin"
    assert pa.shard_name(20) == "document-00020-of-00020.bin"


def test_spans_always_sum_to_row_bytes_across_a_scan_of_boundary_candidates():
    # Sanity-sweep every row index near every shard boundary (not just the
    # one hand-picked straddling case above) to make sure the arithmetic
    # generalizes rather than happening to work for one example.
    for shard_index in range(pa.NUM_SHARDS - 1):
        boundary = (shard_index + 1) * pa.SHARD_BYTES
        approx_row = boundary // pa.ROW_BYTES
        for row in range(approx_row - 2, approx_row + 3):
            if not (0 <= row < pa.TOTAL_ROWS):
                continue
            spans = pa.row_byte_spans(row)
            total_len = sum(length for _, _, length in spans)
            assert total_len == pa.ROW_BYTES, f"row {row} spans don't sum to one row"
            # spans must be contiguous and in order
            for (s1, o1, l1), (s2, o2, l2) in zip(spans, spans[1:]):
                assert s2 == s1 + 1
                assert o2 == 0
                assert o1 + l1 == pa.SHARD_BYTES
