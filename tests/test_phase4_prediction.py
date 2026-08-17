import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import phase4_prediction as p4


def _make_fake_dataset(n_sequences=200, n_models=5, seed=0):
    rng = np.random.default_rng(seed)
    bins = ["1-1", "2-4", "5-16", "17-64", "65-256", "257-1024", "1025-4096", "4097+"]
    sequence_bins = {i: bins[i % len(bins)] for i in range(n_sequences)}

    rows = []
    for seq_id, bin_label in sequence_bins.items():
        for model_i in range(n_models):
            rows.append(
                {
                    "row_index": seq_id,
                    "bin_label": bin_label,
                    "model_name": f"model_{model_i}",
                    "duplicate_count": rng.integers(1, 100),
                    "exact_match": bool(rng.integers(0, 2)),
                }
            )
    return pd.DataFrame(rows)


def test_split_by_sequence_has_no_row_index_overlap():
    data = _make_fake_dataset()
    train, test = p4.split_by_sequence(data)
    overlap = set(train["row_index"]) & set(test["row_index"])
    assert overlap == set()


def test_split_by_sequence_keeps_all_models_for_a_sequence_together():
    data = _make_fake_dataset()
    train, test = p4.split_by_sequence(data)

    for row_index, group in train.groupby("row_index"):
        assert row_index not in set(test["row_index"])
    for row_index, group in test.groupby("row_index"):
        assert row_index not in set(train["row_index"])

    # every sequence that appears in train should have all n_models rows
    n_models = data["model_name"].nunique()
    train_counts = train.groupby("row_index").size()
    test_counts = test.groupby("row_index").size()
    assert (train_counts == n_models).all()
    assert (test_counts == n_models).all()


def test_split_by_sequence_covers_every_row():
    data = _make_fake_dataset()
    train, test = p4.split_by_sequence(data)
    assert len(train) + len(test) == len(data)


def test_split_by_sequence_test_fraction_is_approximately_correct():
    data = _make_fake_dataset(n_sequences=1000)
    train, test = p4.split_by_sequence(data)
    n_seq_train = train["row_index"].nunique()
    n_seq_test = test["row_index"].nunique()
    frac = n_seq_test / (n_seq_train + n_seq_test)
    assert abs(frac - p4.TEST_FRACTION) < 0.02


def test_split_by_sequence_preserves_bin_proportions_roughly():
    data = _make_fake_dataset(n_sequences=800)
    train, test = p4.split_by_sequence(data)

    train_seqs = train[["row_index", "bin_label"]].drop_duplicates()
    test_seqs = test[["row_index", "bin_label"]].drop_duplicates()

    train_props = train_seqs["bin_label"].value_counts(normalize=True).sort_index()
    test_props = test_seqs["bin_label"].value_counts(normalize=True).sort_index()

    for bin_label in train_props.index:
        assert abs(train_props[bin_label] - test_props[bin_label]) < 0.05


def test_split_is_deterministic_given_fixed_random_state():
    data = _make_fake_dataset()
    train1, test1 = p4.split_by_sequence(data)
    train2, test2 = p4.split_by_sequence(data)
    assert set(train1["row_index"]) == set(train2["row_index"])
    assert set(test1["row_index"]) == set(test2["row_index"])
