"""
Stratified sampling of training-sequence indices by duplication count.

A uniform random sample over the 146,432,000 training sequences would be
dominated by count=1 sequences (median duplicate count in a spot-checked
row group was 2) and would contain almost no highly-duplicated examples --
exactly the regime the paper's finding (higher duplication -> more
memorization) is about. So we sample per-bin across log-spaced duplication-
count bins instead, and report the REAL number obtained per bin (bins with
few real examples will legitimately come back smaller than the target;
never padded or fabricated to hit a round number).

Sampling is done as a single streaming pass over the local parquet cache
(reservoir sampling per bin, batch_size rows at a time) so peak memory stays
small regardless of the 146M-row table size -- same chunked-processing
approach used for the OneK1K project on this machine's 8GB RAM.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import pyarrow.parquet as pq

# (low, high) inclusive; high=None means unbounded above.
DUP_COUNT_BINS: list[tuple[int, int | None]] = [
    (1, 1),
    (2, 4),
    (5, 16),
    (17, 64),
    (65, 256),
    (257, 1024),
    (1025, 4096),
    (4097, None),
]


def bin_label(low: int, high: int | None) -> str:
    return f"{low}-{high}" if high is not None else f"{low}+"


def find_bin(count: int) -> int | None:
    for i, (low, high) in enumerate(DUP_COUNT_BINS):
        if count >= low and (high is None or count <= high):
            return i
    return None


@dataclass
class SampledRow:
    index: int
    count: int
    bin_index: int


def stratified_sample(
    parquet_path: str,
    target_per_bin: int,
    seed: int = 0,
    batch_size: int = 1_000_000,
) -> list[SampledRow]:
    """Reservoir-sample up to target_per_bin (Index, Counts) rows per
    duplication-count bin by streaming the parquet file once."""
    rng = random.Random(seed)
    reservoirs: list[list[SampledRow]] = [[] for _ in DUP_COUNT_BINS]
    seen_in_bin = [0] * len(DUP_COUNT_BINS)

    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=batch_size, columns=["Index", "Counts"]):
        indices = batch.column("Index").to_numpy()
        counts = batch.column("Counts").to_numpy()
        for idx, count in zip(indices, counts):
            b = find_bin(int(count))
            if b is None:
                continue
            seen_in_bin[b] += 1
            reservoir = reservoirs[b]
            if len(reservoir) < target_per_bin:
                reservoir.append(SampledRow(int(idx), int(count), b))
            else:
                j = rng.randint(0, seen_in_bin[b] - 1)
                if j < target_per_bin:
                    reservoir[j] = SampledRow(int(idx), int(count), b)

    return [row for reservoir in reservoirs for row in reservoir]


def summarize_sample(rows: list[SampledRow]) -> dict[str, int]:
    """Real per-bin counts obtained -- always reported, never assumed equal
    to the target (rigor rule: state real sample sizes)."""
    summary = {bin_label(*b): 0 for b in DUP_COUNT_BINS}
    for row in rows:
        low, high = DUP_COUNT_BINS[row.bin_index]
        summary[bin_label(low, high)] += 1
    return summary
