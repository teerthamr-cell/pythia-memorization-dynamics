import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import predictability_baseline as pb


def test_highly_repetitive_text_has_low_compression_ratio():
    text = "the the the the the the the the the the the the the the the the "
    assert pb.compression_ratio(text) < 0.3


def test_empty_text_returns_one():
    assert pb.compression_ratio("") == 1.0


def test_repetitive_text_compresses_better_than_varied_text():
    repetitive = "banana banana banana banana banana banana banana banana"
    varied = "quixotic zephyr bungalow marmalade trombone giraffe volcano nectarine"
    assert pb.compression_ratio(repetitive) < pb.compression_ratio(varied)


def test_ratio_is_bounded_reasonably():
    # zlib has a small fixed overhead, so short varied text can compress to
    # slightly larger than original -- ratio should still be roughly bounded.
    text = "The quick brown fox jumps over the lazy dog near the riverbank."
    ratio = pb.compression_ratio(text)
    assert 0 < ratio < 2.0


def test_longer_repetition_compresses_more_than_shorter_repetition():
    short_rep = "ab " * 5
    long_rep = "ab " * 50
    # zlib's fixed header overhead matters more for short text, so a longer
    # repeated pattern should show a clearly lower (better) ratio.
    assert pb.compression_ratio(long_rep) < pb.compression_ratio(short_rep)


def test_compute_predictability_for_sequences_skips_short_sequences():
    import pandas as pd

    class FakeTokenizer:
        def decode(self, tokens):
            return " ".join(str(t) for t in tokens)

    df = pd.DataFrame(
        [
            {"row_index": 1, "duplicate_count": 5, "bin_label": "5-16", "tokens": list(range(64))},
            {"row_index": 2, "duplicate_count": 5, "bin_label": "5-16", "tokens": list(range(10))},  # too short
            {"row_index": 3, "duplicate_count": 5, "bin_label": "5-16", "tokens": None},  # missing
        ]
    )
    result = pb.compute_predictability_for_sequences(df, FakeTokenizer())
    assert list(result["row_index"]) == [1]


def test_compute_predictability_uses_only_the_continuation_not_the_prompt():
    import pandas as pd

    captured = {}

    class RecordingTokenizer:
        def decode(self, tokens):
            captured["tokens"] = list(tokens)
            return "x"

    tokens = list(range(64))  # prompt = 0..31, continuation = 32..63
    df = pd.DataFrame([{"row_index": 1, "duplicate_count": 5, "bin_label": "5-16", "tokens": tokens}])
    pb.compute_predictability_for_sequences(df, RecordingTokenizer())
    assert captured["tokens"] == list(range(32, 64))
