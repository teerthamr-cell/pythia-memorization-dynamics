import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import sampling


@pytest.mark.parametrize(
    "count,expected_label",
    [
        (0, None),
        (1, "1-1"),
        (2, "2-4"),
        (4, "2-4"),
        (5, "5-16"),
        (16, "5-16"),
        (17, "17-64"),
        (64, "17-64"),
        (65, "65-256"),
        (256, "65-256"),
        (257, "257-1024"),
        (1024, "257-1024"),
        (1025, "1025-4096"),
        (4096, "1025-4096"),
        (4097, "4097+"),
        (10_000_000, "4097+"),
    ],
)
def test_find_bin_boundaries(count, expected_label):
    b = sampling.find_bin(count)
    if expected_label is None:
        assert b is None
    else:
        low, high = sampling.DUP_COUNT_BINS[b]
        assert sampling.bin_label(low, high) == expected_label


def test_bins_are_contiguous_and_non_overlapping():
    bins = sampling.DUP_COUNT_BINS
    for (low1, high1), (low2, _high2) in zip(bins, bins[1:]):
        assert high1 is not None, "only the last bin may be unbounded"
        assert low2 == high1 + 1, f"gap or overlap between bins ending at {high1} and starting at {low2}"
    assert bins[-1][1] is None


def _write_fixture_parquet(path, index_count_pairs):
    table = pa.table(
        {
            "Index": pa.array([i for i, _ in index_count_pairs], type=pa.int64()),
            "Counts": pa.array([c for _, c in index_count_pairs], type=pa.int64()),
        }
    )
    pq.write_table(table, path)


def test_stratified_sample_respects_target_and_real_availability(tmp_path):
    # Bin "1-1" (count=1) gets 100 rows available; bin "4097+" gets only 2.
    # A stratified sample must never fabricate more than what's really there.
    rows = []
    for i in range(100):
        rows.append((i, 1))  # bin "1-1"
    for i in range(100, 130):
        rows.append((i, 10))  # bin "5-16"
    rows.append((9000, 5_000_000))  # bin "4097+"
    rows.append((9001, 6_000_000))  # bin "4097+"

    fixture_path = tmp_path / "fixture.parquet"
    _write_fixture_parquet(fixture_path, rows)

    sampled = sampling.stratified_sample(str(fixture_path), target_per_bin=10, seed=42, batch_size=17)
    summary = sampling.summarize_sample(sampled)

    assert summary["1-1"] == 10  # capped at target, 100 were available
    assert summary["5-16"] == 10  # capped at target, 30 were available
    assert summary["4097+"] == 2  # only 2 existed -- real availability, not padded
    assert summary["2-4"] == 0  # none existed for this bin

    # Every sampled index must actually have a count inside its assigned bin
    for row in sampled:
        low, high = sampling.DUP_COUNT_BINS[row.bin_index]
        assert row.count >= low
        assert high is None or row.count <= high


def test_stratified_sample_no_duplicate_indices_within_a_bin(tmp_path):
    rows = [(i, 1) for i in range(50)]
    fixture_path = tmp_path / "fixture.parquet"
    _write_fixture_parquet(fixture_path, rows)

    sampled = sampling.stratified_sample(str(fixture_path), target_per_bin=10, seed=1, batch_size=7)
    indices = [row.index for row in sampled]
    assert len(indices) == len(set(indices))


def test_stratified_sample_is_deterministic_given_seed(tmp_path):
    rows = [(i, (i % 5000) + 1) for i in range(500)]
    fixture_path = tmp_path / "fixture.parquet"
    _write_fixture_parquet(fixture_path, rows)

    sample_a = sampling.stratified_sample(str(fixture_path), target_per_bin=5, seed=7)
    sample_b = sampling.stratified_sample(str(fixture_path), target_per_bin=5, seed=7)
    assert [(r.index, r.count) for r in sample_a] == [(r.index, r.count) for r in sample_b]
