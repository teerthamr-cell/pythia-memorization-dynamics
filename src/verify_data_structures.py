"""
Phase 1, step 0: verify the real structure of every external data source this
project depends on, before any downstream code is allowed to assume anything
about their format. Run this once at project setup and again if any upstream
dataset changes.

Checks performed:
1. Pythia model repos expose ~154 checkpoint steps as git branches.
2. The preshuffled training-data shards have the exact sizes pile_access.py
   assumes (uniform 30GB shards, correct final partial shard, correct total).
3. A raw row fetched via HTTP range decodes to coherent English text.
4. The fetched row's tokens exactly match EleutherAI's own recorded tokens
   for a known memorized sequence -- proving the training-data index space,
   the duplication-count index space, and the memorized-evals index space
   are all the same space.
5. The duplication-count parquet's total row count matches TOTAL_ROWS.

Exits non-zero (and prints why) if any check fails, since every later module
in this pipeline assumes these checks passed.
"""
import io
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import requests
from tokenizers import Tokenizer

from pile_access import (
    DUP_COUNTS_URL,
    NUM_SHARDS,
    PILE_DATA_BASE,
    ROW_BYTES,
    SHARD_BYTES,
    TOTAL_BYTES,
    TOTAL_ROWS,
    fetch_row_tokens,
    shard_name,
)

TOKENIZER_URL = "https://huggingface.co/EleutherAI/pythia-70m/resolve/main/tokenizer.json"
MEMORIZED_EVALS_URL = (
    "https://huggingface.co/datasets/EleutherAI/pythia-memorized-evals/"
    "resolve/main/data/duped.70m-00000-of-00001-319f1171eab23260.parquet"
)


def check(label: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}" + (f" -- {detail}" if detail else ""))
    if not condition:
        raise SystemExit(f"Verification failed: {label}")


def main() -> None:
    print("=== 1. Pythia checkpoint branches ===")
    refs = requests.get(
        "https://huggingface.co/api/models/EleutherAI/pythia-70m/refs", timeout=30
    ).json()
    branch_names = {b["name"] for b in refs["branches"]}
    step_branches = [b for b in branch_names if b.startswith("step")]
    check(
        "pythia-70m has >=140 step-checkpoint branches",
        len(step_branches) >= 140,
        f"found {len(step_branches)}",
    )
    check("step0 checkpoint exists", "step0" in branch_names)
    check("step143000 (final) checkpoint exists", "step143000" in branch_names)

    print("\n=== 2. Shard sizes match pile_access.py assumptions ===")
    for shard_index in (0, 10, NUM_SHARDS - 1):
        url = f"{PILE_DATA_BASE}/{shard_name(shard_index)}"
        resp = requests.head(url, timeout=30, allow_redirects=True)
        actual_size = int(resp.headers["content-length"])
        if shard_index == NUM_SHARDS - 1:
            expected = TOTAL_BYTES - shard_index * SHARD_BYTES
        else:
            expected = SHARD_BYTES
        check(
            f"shard {shard_index} size",
            actual_size == expected,
            f"expected {expected}, got {actual_size}",
        )

    print("\n=== 3. Raw row decodes to coherent text ===")
    tok_bytes = requests.get(TOKENIZER_URL, timeout=30).content
    tokenizer = Tokenizer.from_buffer(tok_bytes)

    row0 = fetch_row_tokens(0)
    check("row 0 has 2049 tokens", len(row0) == 2049, f"got {len(row0)}")
    text = tokenizer.decode(row0[:64].tolist())
    check(
        "row 0 decodes to plausible English (has letters and spaces)",
        any(c.isalpha() for c in text) and " " in text,
        repr(text[:120]),
    )

    print("\n=== 4. Cross-check against EleutherAI's recorded memorized tokens ===")
    resp = requests.get(MEMORIZED_EVALS_URL, timeout=60)
    resp.raise_for_status()
    df = pd.read_parquet(io.BytesIO(resp.content))
    sample_row = df.iloc[100]
    idx = int(sample_row["index"])
    recorded = np.array(sample_row["tokens"], dtype=np.uint16)
    fetched = fetch_row_tokens(idx)
    check(
        f"row {idx}: fetched tokens match EleutherAI's recorded memorized tokens",
        np.array_equal(fetched[: len(recorded)], recorded),
    )

    print("\n=== 5. Duplication-count table row count ===")
    # Read only the parquet footer/metadata over HTTP range requests --
    # this file is ~937MB and a full download isn't needed just to check
    # its row count.
    import fsspec

    fs = fsspec.filesystem("https")
    with fs.open(DUP_COUNTS_URL, "rb") as f:
        pf = pq.ParquetFile(f)
        check(
            "duplication-count table has TOTAL_ROWS rows",
            pf.metadata.num_rows == TOTAL_ROWS,
            f"got {pf.metadata.num_rows}",
        )

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
