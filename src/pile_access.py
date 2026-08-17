"""
Random-access reader for the Pythia "standard" (non-deduplicated) preshuffled
Pile training data, and for the matching per-sequence duplication-count table.

Every constant here was confirmed against the live files before this module
was written (see verify_data_structures.py for the checks and their output):

- EleutherAI/pile-standard-pythia-preshuffled stores training data as a single
  logical Megatron MMapIndexedDataset blob (MMIDIDX v1, dtype=uint16), split
  into 21 raw byte-chunked shard files (document-00000-of-00020.bin ...
  document-00020-of-00020.bin) that concatenate back into one file. Shards are
  NOT row-aligned: a row can straddle a shard boundary.
- Every row is exactly 2049 tokens (Pythia's training sequence length).
- Total rows = 146,432,000 = 143,000 training steps * 1024 batch size. This is
  the same index space used by usvsnsp/duped-num-duplicates (duplication
  counts) and EleutherAI/pythia-memorized-evals (ground-truth memorized
  sequences) -- confirmed by an exact byte-for-byte match at index 28866
  between a fresh range-fetch here and EleutherAI's own recorded tokens.
"""
from __future__ import annotations

import numpy as np
import requests

PILE_DATA_BASE = "https://huggingface.co/datasets/EleutherAI/pile-standard-pythia-preshuffled/resolve/main"
DUP_COUNTS_URL = "https://huggingface.co/datasets/usvsnsp/duped-num-duplicates/resolve/main/data/train-00000-of-00001-0af281fb929b7d87.parquet"

ROW_TOKENS = 2049
TOKEN_BYTES = 2  # uint16
ROW_BYTES = ROW_TOKENS * TOKEN_BYTES
TOTAL_ROWS = 146_432_000
SHARD_BYTES = 30_000_000_000  # size of every shard except the last
TOTAL_BYTES = TOTAL_ROWS * ROW_BYTES
NUM_SHARDS = -(-TOTAL_BYTES // SHARD_BYTES)  # ceil division


def shard_name(shard_index: int) -> str:
    return f"document-{shard_index:05d}-of-{NUM_SHARDS - 1:05d}.bin"


def row_byte_spans(row_index: int) -> list[tuple[int, int, int]]:
    """Return [(shard_index, offset_in_shard, length), ...] needed to cover
    one row. Normally one span; two if the row straddles a shard boundary."""
    if not (0 <= row_index < TOTAL_ROWS):
        raise ValueError(f"row_index {row_index} out of range [0, {TOTAL_ROWS})")

    start = row_index * ROW_BYTES
    end = start + ROW_BYTES  # exclusive
    spans = []
    pos = start
    while pos < end:
        shard_index = pos // SHARD_BYTES
        shard_start = shard_index * SHARD_BYTES
        offset_in_shard = pos - shard_start
        remaining_in_shard = SHARD_BYTES - offset_in_shard
        length = min(end - pos, remaining_in_shard)
        spans.append((shard_index, offset_in_shard, length))
        pos += length
    return spans


def fetch_row_tokens(row_index: int, timeout: int = 30) -> np.ndarray:
    """Fetch exactly one training row (2049 uint16 token ids) via HTTP range
    requests, without downloading any shard file in full."""
    spans = row_byte_spans(row_index)
    chunks = []
    for shard_index, offset, length in spans:
        url = f"{PILE_DATA_BASE}/{shard_name(shard_index)}"
        headers = {"Range": f"bytes={offset}-{offset + length - 1}"}
        resp = requests.get(url, headers=headers, timeout=timeout)
        resp.raise_for_status()
        if resp.status_code != 206:
            raise RuntimeError(
                f"expected 206 Partial Content for row {row_index}, got {resp.status_code}"
            )
        if len(resp.content) != length:
            raise RuntimeError(
                f"expected {length} bytes for row {row_index} shard {shard_index}, "
                f"got {len(resp.content)}"
            )
        chunks.append(resp.content)

    raw = b"".join(chunks)
    if len(raw) != ROW_BYTES:
        raise RuntimeError(f"assembled row {row_index} has {len(raw)} bytes, expected {ROW_BYTES}")
    return np.frombuffer(raw, dtype=np.uint16)
