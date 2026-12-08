"""Bonus S4: Dr. GRPO (unbiased length/difficulty) and GSPO (sequence-level IS) variants."""

import math

from rlvr.objectives import clipped_token_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Dr. GRPO removes std division (`scale='none'`) to avoid difficulty bias."""
    return group_advantages(rewards, G, scale="none")


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_completion_len: int,
) -> float:
    """Dr. GRPO normalizes kept token losses by `batch_size * max_completion_len`."""
    if type(max_completion_len) is not int or max_completion_len < 1:
        raise ValueError("max_completion_len must be a positive int")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")
    if not per_token:
        return 0.0
    total = 0.0
    for row_t, row_m in zip(per_token, mask):
        if not isinstance(row_t, list) or not isinstance(row_m, list) or len(row_t) != len(row_m):
            raise ValueError("Each row must have matching lengths")
        for val, m in zip(row_t, row_m):
            if type(val) not in (int, float) or not math.isfinite(val):
                raise ValueError("Token loss must be finite number")
            if type(m) is not int or m not in (0, 1):
                raise ValueError("Mask must be 0 or 1")
            if m == 1:
                total += float(val)
    return float(total / (len(per_token) * max_completion_len))


def sequence_importance_ratio(log_ratios: list[float], mask: list[int]) -> float:
    """GSPO geometric-mean importance ratio: exp(mean(log_ratios where mask == 1))."""
    if not isinstance(log_ratios, list) or not isinstance(mask, list) or len(log_ratios) != len(mask):
        raise ValueError("log_ratios and mask must have equal length")
    kept = []
    for lr, m in zip(log_ratios, mask):
        if type(lr) not in (int, float) or not math.isfinite(lr):
            raise ValueError("log_ratios must be finite numbers")
        if type(m) is not int or m not in (0, 1):
            raise ValueError("mask must be 0 or 1")
        if m == 1:
            kept.append(float(lr))
    if not kept:
        return 1.0
    return float(math.exp(sum(kept) / len(kept)))


def gspo_sequence_loss(
    log_ratios: list[float],
    mask: list[int],
    adv: float,
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> float:
    """GSPO clips at the sequence importance ratio level instead of per-token."""
    if not any(m == 1 for m in mask):
        return 0.0
    seq_ratio = sequence_importance_ratio(log_ratios, mask)
    return clipped_token_loss(seq_ratio, adv, eps_low=eps_low, eps_high=eps_high)
