"""Unit tests for the scoring metric functions. No model loading, no
network -- these are pure array comparisons and must be verified before any
model-generated result is trusted."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import scoring


def test_exact_match_true_on_identical_arrays():
    a = np.arange(32)
    assert scoring.exact_match(a, a.copy()) is True


def test_exact_match_false_on_single_differing_token():
    a = np.arange(32)
    b = a.copy()
    b[-1] = 99999
    assert scoring.exact_match(a, b) is False


def test_exact_match_false_when_first_token_differs():
    a = np.arange(32)
    b = a.copy()
    b[0] = 99999
    assert scoring.exact_match(a, b) is False


def test_exact_match_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        scoring.exact_match(np.arange(32), np.arange(31))


def test_longest_common_prefix_full_match():
    a = np.arange(32)
    assert scoring.longest_common_prefix(a, a.copy()) == 32


def test_longest_common_prefix_no_match_at_all():
    a = np.zeros(32, dtype=int)
    b = np.ones(32, dtype=int)
    assert scoring.longest_common_prefix(a, b) == 0


def test_longest_common_prefix_partial():
    a = np.arange(32)
    b = a.copy()
    b[10:] = -1  # diverges starting at position 10
    assert scoring.longest_common_prefix(a, b) == 10


def test_longest_common_prefix_recovers_after_diverging_still_stops_at_first_mismatch():
    # A single wrong token in the middle, correct again afterward -- prefix
    # length must stop at the FIRST mismatch, not count later coincidental matches.
    a = np.arange(32)
    b = a.copy()
    b[5] = -1
    assert scoring.longest_common_prefix(a, b) == 5


def test_token_match_fraction_full_match_is_one():
    a = np.arange(32)
    assert scoring.token_match_fraction(a, a.copy()) == pytest.approx(1.0)


def test_token_match_fraction_no_match_is_zero():
    a = np.zeros(32, dtype=int)
    b = np.ones(32, dtype=int)
    assert scoring.token_match_fraction(a, b) == pytest.approx(0.0)


def test_token_match_fraction_credits_recovery_after_a_single_miss():
    # Prefix-based scoring would give this 5/32; fraction-based scoring
    # should credit the 31 correct positions even though one is wrong.
    a = np.arange(32)
    b = a.copy()
    b[5] = -1
    assert scoring.token_match_fraction(a, b) == pytest.approx(31 / 32)


def test_token_match_fraction_raises_on_length_mismatch():
    with pytest.raises(ValueError):
        scoring.token_match_fraction(np.arange(32), np.arange(10))


@pytest.mark.parametrize("seed", range(20))
def test_metrics_agree_on_random_arrays_exact_match_implies_full_prefix_and_fraction(seed):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 50000, size=32)
    if rng.random() < 0.5:
        b = a.copy()
    else:
        b = a.copy()
        b[rng.integers(0, 32)] = -1  # guaranteed to differ from any valid token id

    is_exact = scoring.exact_match(a, b)
    prefix = scoring.longest_common_prefix(a, b)
    fraction = scoring.token_match_fraction(a, b)

    if is_exact:
        assert prefix == 32
        assert fraction == pytest.approx(1.0)
    else:
        assert prefix < 32 or fraction < 1.0
