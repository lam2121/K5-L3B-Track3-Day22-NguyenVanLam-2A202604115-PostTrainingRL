"""Bonus S4: Dr. GRPO objective variant (unbiased advantage & constant length normalization)."""

import math


def _require_strict_int(value, name: str, *, min_value: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} phải là int >= {min_value}, nhận {value!r}.")
    return value


def _require_finite_float(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số thực hữu hạn (không phải bool).")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} phải hữu hạn, nhận {value!r}.")
    return result


def dr_grpo_advantages(rewards: list[float], G: int) -> tuple[list[float], float]:
    """Compute Dr. GRPO mean-centered advantages without group std division.

    Removing the `1 / (std_g + eps)` denominator eliminates difficulty bias
    where low-variance prompts receive disproportionately large gradient weights.

    Hand example:
        rewards = [1.0, 0.9, 1.0, 1.0], G = 4
        mean = 3.9 / 4 = 0.975
        Dr. GRPO advantages = [0.025, -0.075, 0.025, 0.025]
        (Standard GRPO divides by std = 0.05 -> [+0.5, -1.5, +0.5, +0.5],
         amplifying a tiny 0.1 reward difference by ~20x.)
    """
    g_val = _require_strict_int(G, "G", min_value=1)
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list số hữu hạn.")
    vals = [_require_finite_float(r, "rewards[]") for r in rewards]
    if len(vals) % g_val != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not vals:
        return ([], 0.0)

    advantages: list[float] = []
    zero_std_groups = 0
    num_groups = len(vals) // g_val
    for start in range(0, len(vals), g_val):
        group = vals[start:start + g_val]
        if all(v == group[0] for v in group):
            zero_std_groups += 1
            advantages.extend([0.0] * g_val)
            continue
        mean_g = math.fsum(group) / g_val
        if g_val > 1:
            std_g = math.sqrt(math.fsum((v - mean_g) ** 2 for v in group) / (g_val - 1))
            if std_g <= 1e-8:
                zero_std_groups += 1
        for r in group:
            diff = r - mean_g
            advantages.append(0.0 if diff == 0.0 else diff)

    return advantages, zero_std_groups / num_groups


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_len: int = 128,
) -> float:
    """Aggregate masked token losses using Dr. GRPO's constant `(B * max_len)` normalizer.

    Hand example:
        per_token = [[-1.0], [1.0, 1.0, 1.0, 5.0]]
        mask      = [[1],    [1,   1,   1,   0]]
        max_len   = 4
        Unmasked loss sum = -1.0 + (1.0 + 1.0 + 1.0) = 2.0
        - GRPO:    ((-1 / 1) + (3 / 3)) / 2 = 0.0   (upweights short completion)
        - DAPO:    2.0 / 4                  = 0.5   (divides by realized tokens)
        - Dr.GRPO: 2.0 / (2 * 4)            = 0.25  (unbiased constant normalizer)
    """
    max_len_val = _require_strict_int(max_len, "max_len", min_value=1)
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng số hàng.")
    if not per_token:
        return 0.0

    kept_losses: list[float] = []
    for row_losses, row_mask in zip(per_token, mask):
        if (not isinstance(row_losses, list) or not isinstance(row_mask, list)
                or len(row_losses) != len(row_mask)):
            raise ValueError("Mỗi hàng per_token và mask phải cùng độ dài.")
        for loss_val, mask_val in zip(row_losses, row_mask):
            val = _require_finite_float(loss_val, "per_token[][]")
            if isinstance(mask_val, bool) or not isinstance(mask_val, int) or mask_val not in (0, 1):
                raise ValueError("mask phải là int 0 hoặc 1.")
            if mask_val == 1:
                kept_losses.append(val)

    return math.fsum(kept_losses) / (len(per_token) * max_len_val)
