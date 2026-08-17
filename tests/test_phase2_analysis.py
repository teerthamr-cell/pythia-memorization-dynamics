import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import phase2_analysis as p2


def test_onset_step_never_memorized_returns_none():
    trajectory = [(0, False), (1000, False), (8000, False), (143000, False)]
    assert p2.compute_onset_step(trajectory) is None


def test_onset_step_memorized_from_the_start():
    trajectory = [(0, True), (1000, True), (8000, True), (143000, True)]
    assert p2.compute_onset_step(trajectory) == 0


def test_onset_step_sudden_emergence_late():
    trajectory = [(0, False), (1000, False), (8000, False), (32000, True), (96000, True), (143000, True)]
    assert p2.compute_onset_step(trajectory) == 32000


def test_onset_step_not_memorized_by_final_checkpoint_returns_none_even_if_memorized_earlier():
    # A spurious/unstable exact match earlier in training that did NOT
    # persist to the final tested checkpoint should not count as "onset" --
    # the sequence isn't stably memorized at the end of our schedule.
    trajectory = [(0, False), (1000, True), (8000, False), (143000, False)]
    assert p2.compute_onset_step(trajectory) is None


def test_onset_step_ignores_an_earlier_spurious_flip_and_uses_the_stable_run():
    # True at step 1000 (spurious/noisy), False again at 8000, then stably
    # True from 32000 onward. Onset should be 32000 (the start of the
    # unbroken run ending at the final checkpoint), not 1000.
    trajectory = [(0, False), (1000, True), (8000, False), (32000, True), (96000, True), (143000, True)]
    assert p2.compute_onset_step(trajectory) == 32000


def test_onset_step_handles_out_of_order_input():
    trajectory = [(143000, True), (0, False), (32000, True), (8000, False), (96000, True)]
    assert p2.compute_onset_step(trajectory) == 32000


def test_onset_step_single_checkpoint_memorized():
    assert p2.compute_onset_step([(143000, True)]) == 143000


def test_onset_step_single_checkpoint_not_memorized():
    assert p2.compute_onset_step([(143000, False)]) is None


def test_onset_step_empty_trajectory_returns_none():
    assert p2.compute_onset_step([]) is None


def test_partial_credit_count_zero_for_sudden_jump():
    # Straight from 0.0 to 1.0 between the checkpoint before onset and onset itself.
    trajectory = [(0, 0.0), (1000, 0.0), (32000, 1.0), (143000, 1.0)]
    assert p2.count_partial_credit_checkpoints_before_onset(trajectory, onset_step=32000) == 0


def test_partial_credit_count_counts_intermediate_scores():
    trajectory = [(0, 0.0), (1000, 0.3), (8000, 0.6), (32000, 1.0), (143000, 1.0)]
    assert p2.count_partial_credit_checkpoints_before_onset(trajectory, onset_step=32000) == 2


def test_partial_credit_count_ignores_checkpoints_at_or_after_onset():
    trajectory = [(0, 0.3), (32000, 1.0), (96000, 1.0)]
    # only the one checkpoint before onset (step 0) should count
    assert p2.count_partial_credit_checkpoints_before_onset(trajectory, onset_step=32000) == 1


def test_partial_credit_count_zero_score_and_full_score_not_counted_as_partial():
    trajectory = [(0, 0.0), (1000, 1.0), (32000, 1.0)]
    assert p2.count_partial_credit_checkpoints_before_onset(trajectory, onset_step=32000) == 0
