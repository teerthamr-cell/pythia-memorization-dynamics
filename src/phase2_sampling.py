"""
Phase 2 sample selection: which of Phase 1's 2000 sequences to track across
training checkpoints, and which checkpoints to use.

Design rationale (judgment call, made explicitly so it's auditable):
- Tracking all 2000 sequences x all 154 checkpoints x 5 models is not
  laptop-feasible (each checkpoint is a separate full model download; at
  ~150MB-2.8GB per checkpoint depending on model size, even a handful of
  checkpoints across 5 models is tens of GB). We select a fixed CHECKPOINTS
  list spanning Pythia's log-spaced-early / linear-late schedule instead of
  all steps.
- Sequences from the lowest duplication bin (count=1) were ~0% memorized at
  the FINAL checkpoint in Phase 1 for every model size -- tracking their
  trajectory across checkpoints is very unlikely to be informative (they
  almost certainly stay at 0 throughout), so most of the Phase 2 sample is
  drawn from the bins that showed real signal in Phase 1 (65-256 and above),
  with only a modest control group from the bottom bin to confirm the "stays
  near zero throughout training" assumption rather than just assert it.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
PHASE1_MANIFEST_PATH = OUTPUTS_DIR / "phase1_sample_manifest.csv"
PHASE1_SEQUENCES_CACHE_PATH = OUTPUTS_DIR / "phase1_sequences_cache.parquet"
PHASE2_MANIFEST_PATH = OUTPUTS_DIR / "phase2_sample_manifest.csv"

# Log-spaced early (captures fast/early emergence) then linear-late
# (captures the gradual-buildup regime), ending at the final checkpoint so
# results are directly comparable to Phase 1's revision="main" results.
CHECKPOINTS: list[int] = [0, 1000, 8000, 32000, 96000, 143000]

# (bin_label, how many of that bin's 250 Phase 1 sequences to carry into Phase 2)
BIN_SAMPLE_PLAN: list[tuple[str, int]] = [
    ("1-1", 100),        # control: expected to stay near zero throughout training
    ("2-4", 0),
    ("5-16", 0),
    ("17-64", 0),
    ("65-256", 250),
    ("257-1024", 250),
    ("1025-4096", 250),
    ("4097+", 250),
]


def build_or_load_phase2_manifest(seed: int = 99) -> pd.DataFrame:
    if PHASE2_MANIFEST_PATH.exists():
        return pd.read_csv(PHASE2_MANIFEST_PATH)

    if not PHASE1_MANIFEST_PATH.exists():
        raise FileNotFoundError(f"{PHASE1_MANIFEST_PATH} not found -- run Phase 1 first")

    manifest = pd.read_csv(PHASE1_MANIFEST_PATH)
    parts = []
    for bin_label, n in BIN_SAMPLE_PLAN:
        if n == 0:
            continue
        available = manifest[manifest["bin_label"] == bin_label]
        if len(available) < n:
            raise ValueError(
                f"bin {bin_label} has only {len(available)} sequences available, requested {n}"
            )
        parts.append(available.sample(n=n, random_state=seed))

    phase2_manifest = pd.concat(parts, ignore_index=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    phase2_manifest.to_csv(PHASE2_MANIFEST_PATH, index=False)
    return phase2_manifest


def load_cached_sequences_for_manifest(manifest: pd.DataFrame) -> pd.DataFrame:
    """Phase 1 already fetched+cached tokens for every one of these
    row_indexes (Phase 2's manifest is a subset of Phase 1's) -- reuse that
    cache instead of re-fetching over the network."""
    if not PHASE1_SEQUENCES_CACHE_PATH.exists():
        raise FileNotFoundError(f"{PHASE1_SEQUENCES_CACHE_PATH} not found -- run Phase 1 first")

    cache = pd.read_parquet(PHASE1_SEQUENCES_CACHE_PATH)
    merged = manifest[["row_index", "duplicate_count", "bin_label"]].merge(
        cache[["row_index", "tokens"]], on="row_index", how="left"
    )
    n_missing = merged["tokens"].isna().sum()
    if n_missing:
        raise ValueError(
            f"{n_missing} Phase 2 sequences are missing from the Phase 1 cache -- "
            "this should never happen since Phase 2 is a subset of Phase 1's manifest"
        )
    return merged
