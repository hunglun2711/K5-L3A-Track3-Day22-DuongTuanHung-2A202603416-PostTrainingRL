"""Hand-calculated unit tests for Bonus S4 objective variants (Dr. GRPO & GSPO)."""

import math
import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    gspo_sequence_loss,
    sequence_importance_ratio,
)


def test_dr_grpo_advantage_hand_calc():
    # Rewards [1, 0, 0, 1] -> mean = 0.5 -> unscaled advantages [0.5, -0.5, -0.5, 0.5]
    advs, frac = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    assert advs == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert frac == 0.0

    # Low-variance group [1, 1, 1, 0.9]: mean = 0.975 -> no division by tiny std!
    advs2, _ = dr_grpo_advantages([1.0, 1.0, 1.0, 0.9], G=4)
    assert advs2 == pytest.approx([0.025, 0.025, 0.025, -0.075])


def test_dr_grpo_vs_grpo_vs_dapo_loss_hand_calc():
    tokens = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    # With max_completion_len=4 and 2 sequences: (-1 + 3) / (2 * 4) = 0.25
    assert dr_grpo_aggregate_loss(tokens, mask, max_completion_len=4) == pytest.approx(0.25)


def test_gspo_sequence_ratio_and_loss_hand_calc():
    # Token ratios 2.0 and 0.5 -> log ratios ln(2) and -ln(2) -> geometric mean = 1.0
    log_ratios = [math.log(2.0), math.log(0.5), math.log(10.0)]
    mask = [1, 1, 0]  # 3rd token masked out
    seq_ratio = sequence_importance_ratio(log_ratios, mask)
    assert seq_ratio == pytest.approx(1.0)
    assert gspo_sequence_loss(log_ratios, mask, adv=1.0) == pytest.approx(-1.0)

    # Uniform ratio 1.35 across kept tokens with adv=1.0, eps_high=0.28 -> clipped at 1.28
    assert gspo_sequence_loss([math.log(1.35), math.log(1.35)], [1, 1], adv=1.0) == pytest.approx(-1.28)
