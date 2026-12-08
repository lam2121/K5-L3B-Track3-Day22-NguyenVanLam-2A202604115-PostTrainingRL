"""Bonus S4 tests: hand-calculated Dr. GRPO examples vs GRPO and DAPO."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo_objective import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_dr_grpo_advantages_hand_example():
    # Hand calculation: rewards = [1.0, 0.9, 1.0, 1.0], mean = 0.975
    advs, zero_frac = dr_grpo_advantages([1.0, 0.9, 1.0, 1.0], 4)
    assert advs == pytest.approx([0.025, -0.075, 0.025, 0.025])
    assert zero_frac == 0.0

    # Matches group_advantages(..., scale="none") and avoids std amplification.
    base_advs, base_zero = group_advantages([1.0, 0.9, 1.0, 1.0], 4, scale="none")
    assert advs == pytest.approx(base_advs)
    assert zero_frac == base_zero

    std_advs, _ = group_advantages([1.0, 0.9, 1.0, 1.0], 4, scale="group", eps=0.0)
    assert abs(std_advs[1]) == pytest.approx(1.5)
    assert abs(advs[1]) == pytest.approx(0.075)


def test_dr_grpo_advantages_zero_std_and_empty():
    assert dr_grpo_advantages([], 4) == ([], 0.0)
    assert dr_grpo_advantages([1.0, 1.0, 0.5, 0.5], 2) == ([0.0, 0.0, 0.0, 0.0], 1.0)


def test_dr_grpo_aggregate_loss_hand_example_vs_grpo_dapo():
    per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
    mask = [[1], [1, 1, 1, 0]]
    # Sum of kept losses = -1 + 1 + 1 + 1 = 2.0; B = 2, max_len = 4 -> 2 / 8 = 0.25
    assert aggregate_loss(per_token, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(per_token, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(per_token, mask, max_len=4) == pytest.approx(0.25)


def test_dr_grpo_aggregate_edge_cases():
    assert dr_grpo_aggregate_loss([], [], max_len=4) == 0.0
    assert dr_grpo_aggregate_loss([[3.0], []], [[0], []], max_len=4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[1]], max_len=0)
    with pytest.raises(ValueError):
        dr_grpo_advantages([1.0, 2.0], 3)
