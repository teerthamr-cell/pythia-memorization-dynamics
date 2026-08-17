"""
Phase 3 predictability baseline: is a sequence's true continuation just
generically predictable text (a common phrase, boilerplate, a repeated
pattern) independent of whether any model was trained on it?

Uses zlib compression ratio of the continuation's decoded text -- a standard
proxy for surface redundancy/predictability used in memorization-measurement
literature (e.g. Carlini et al.'s "Extracting Training Data from Large
Language Models" uses zlib entropy the same way, as a filter/covariate
distinguishing genuinely-memorized text from generically-compressible text).
Lower ratio = more compressible = more generic/predictable regardless of
training. This requires no external model or download -- it's a property of
the continuation text alone.
"""
from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from scoring import CONTINUATION_LEN, PROMPT_LEN

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
PHASE1_SEQUENCES_CACHE_PATH = OUTPUTS_DIR / "phase1_sequences_cache.parquet"
PREDICTABILITY_PATH = OUTPUTS_DIR / "phase3_predictability_baseline.csv"
PREDICTABILITY_FULL_PHASE1_PATH = OUTPUTS_DIR / "phase4_predictability_baseline_full.csv"


def compression_ratio(text: str) -> float:
    """compressed_size / raw_size of the UTF-8 encoding of text, using
    zlib at max compression. Returns 1.0 for empty text (no redundancy to
    exploit). Lower = more compressible = more predictable/generic."""
    raw = text.encode("utf-8")
    if len(raw) == 0:
        return 1.0
    compressed = zlib.compress(raw, level=9)
    return len(compressed) / len(raw)


def compute_predictability_for_sequences(sequences: pd.DataFrame, tokenizer) -> pd.DataFrame:
    """sequences: DataFrame with row_index, duplicate_count, bin_label,
    tokens (list of >= PROMPT_LEN+CONTINUATION_LEN token ids)."""
    records = []
    for row in sequences.itertuples(index=False):
        tokens = row.tokens
        if tokens is None or len(tokens) < PROMPT_LEN + CONTINUATION_LEN:
            continue
        continuation_tokens = tokens[PROMPT_LEN : PROMPT_LEN + CONTINUATION_LEN]
        text = tokenizer.decode(continuation_tokens)
        records.append(
            {
                "row_index": row.row_index,
                "duplicate_count": row.duplicate_count,
                "bin_label": row.bin_label,
                "predictability_score": compression_ratio(text),
            }
        )
    return pd.DataFrame(records)


def build_or_load_predictability_baseline() -> pd.DataFrame:
    if PREDICTABILITY_PATH.exists():
        return pd.read_csv(PREDICTABILITY_PATH)

    if not PHASE1_SEQUENCES_CACHE_PATH.exists():
        raise FileNotFoundError(f"{PHASE1_SEQUENCES_CACHE_PATH} not found -- run Phase 1 first")

    import phase2_sampling

    manifest = phase2_sampling.build_or_load_phase2_manifest()
    sequences = phase2_sampling.load_cached_sequences_for_manifest(manifest)

    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    result = compute_predictability_for_sequences(sequences, tokenizer)

    OUTPUTS_DIR.mkdir(exist_ok=True)
    result.to_csv(PREDICTABILITY_PATH, index=False)
    return result


def build_or_load_predictability_baseline_full_phase1() -> pd.DataFrame:
    """Same metric, computed over Phase 1's full 2000-sequence sample
    (stratified across all 8 duplication bins) rather than Phase 2's
    1100-sequence subset (enriched for the top 4 bins). Used for Phase 4's
    predictive-validation model, where a representative-of-Phase-1-sampling
    dataset is preferable to an enriched one."""
    if PREDICTABILITY_FULL_PHASE1_PATH.exists():
        return pd.read_csv(PREDICTABILITY_FULL_PHASE1_PATH)

    if not PHASE1_SEQUENCES_CACHE_PATH.exists():
        raise FileNotFoundError(f"{PHASE1_SEQUENCES_CACHE_PATH} not found -- run Phase 1 first")

    sequences = pd.read_parquet(PHASE1_SEQUENCES_CACHE_PATH)
    tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
    result = compute_predictability_for_sequences(sequences, tokenizer)

    OUTPUTS_DIR.mkdir(exist_ok=True)
    result.to_csv(PREDICTABILITY_FULL_PHASE1_PATH, index=False)
    return result


if __name__ == "__main__":
    df = build_or_load_predictability_baseline()
    print(f"{len(df)} sequences scored")
    print(df["predictability_score"].describe())
