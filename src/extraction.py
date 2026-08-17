"""
Builds the fixed Phase 1 sample manifest (same 2000 sequences used for every
model, so results are comparable across model sizes) and fetches+caches the
first 64 tokens (32-token prompt + 32-token true continuation) of each.

The manifest is generated once and cached to disk so re-running the sweep
(e.g. after a crash) reuses the exact same sample rather than silently
resampling.
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

import pile_access as pa
import sampling

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
MANIFEST_PATH = OUTPUTS_DIR / "phase1_sample_manifest.csv"
SEQUENCES_CACHE_PATH = OUTPUTS_DIR / "phase1_sequences_cache.parquet"
DUP_COUNTS_PARQUET = Path(__file__).resolve().parent / "data_cache" / "duped_num_duplicates.parquet"

TARGET_PER_BIN = 250
SAMPLE_SEED = 1234


def build_or_load_manifest() -> pd.DataFrame:
    if MANIFEST_PATH.exists():
        return pd.read_csv(MANIFEST_PATH)

    rows = sampling.stratified_sample(
        str(DUP_COUNTS_PARQUET), target_per_bin=TARGET_PER_BIN, seed=SAMPLE_SEED, batch_size=2_000_000
    )
    df = pd.DataFrame(
        {
            "row_index": [r.index for r in rows],
            "duplicate_count": [r.count for r in rows],
            "bin_label": [sampling.bin_label(*sampling.DUP_COUNT_BINS[r.bin_index]) for r in rows],
        }
    )
    OUTPUTS_DIR.mkdir(exist_ok=True)
    df.to_csv(MANIFEST_PATH, index=False)
    return df


def _fetch_row_with_retry(row_index: int, max_attempts: int = 3) -> list[int] | None:
    """Fetch one row's tokens with retries for transient network errors.
    Returns None (never raises) if all attempts fail, so one bad row can't
    take down a multi-hour unattended run -- the caller records the failure
    explicitly rather than silently dropping it."""
    for attempt in range(max_attempts):
        try:
            tokens = pa.fetch_row_tokens(row_index)
            return tokens[:64].tolist()
        except (requests.RequestException, RuntimeError) as e:
            if attempt == max_attempts - 1:
                print(f"  [WARN] row {row_index} failed after {max_attempts} attempts: {e}")
                return None
            time.sleep(2**attempt)
    return None


def build_or_load_sequence_cache(manifest: pd.DataFrame) -> pd.DataFrame:
    if SEQUENCES_CACHE_PATH.exists():
        return pd.read_parquet(SEQUENCES_CACHE_PATH)

    records = []
    n = len(manifest)
    for i, row in enumerate(manifest.itertuples(index=False)):
        if i % 200 == 0:
            print(f"  fetching sequence {i}/{n}...")
        tokens = _fetch_row_with_retry(row.row_index)
        records.append(
            {
                "row_index": row.row_index,
                "duplicate_count": row.duplicate_count,
                "bin_label": row.bin_label,
                "tokens": tokens,  # None if fetch failed after retries
            }
        )

    df = pd.DataFrame(records)
    n_failed = df["tokens"].isna().sum()
    if n_failed:
        print(f"  [WARN] {n_failed}/{n} sequences failed to fetch and will be excluded from scoring")
    OUTPUTS_DIR.mkdir(exist_ok=True)
    df.to_parquet(SEQUENCES_CACHE_PATH)
    return df
