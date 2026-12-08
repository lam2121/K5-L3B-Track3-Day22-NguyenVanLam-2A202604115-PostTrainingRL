"""Scalar exercises for grouped policy objectives."""

import math


def _require_finite_float(value, name: str, *, non_negative: bool = False) -> float:
    """Validate that value is a finite number (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số thực hữu hạn (không phải bool).")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} phải hữu hạn, nhận {value!r}.")
    if non_negative and result < 0.0:
        raise ValueError(f"{name} phải không âm, nhận {value!r}.")
    return result


def _sample_mean_and_std(values: list[float]) -> tuple[float, float]:
    """Return (mean, sample std with N-1 denominator) guarding equal floats."""
    n = len(values)
    if all(v == values[0] for v in values):
        return values[0], 0.0
    mean_val = math.fsum(values) / n
    if n <= 1:
        return mean_val, 0.0
    var = math.fsum((v - mean_val) ** 2 for v in values) / (n - 1)
    return mean_val, math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if isinstance(G, bool) or not isinstance(G, int) or G < 1:
        raise ValueError(f"G phải là int dương, nhận {G!r}.")
    if not isinstance(scale, str) or scale not in {"group", "batch", "none"}:
        raise ValueError(f"scale phải thuộc group, batch, none, nhận {scale!r}.")
    eps_val = _require_finite_float(eps, "eps", non_negative=True)
    if not isinstance(rewards, list):
        raise ValueError("rewards phải là list số hữu hạn.")
    values = [_require_finite_float(r, "rewards[]") for r in rewards]
    if len(values) % G != 0:
        raise ValueError(f"Độ dài rewards ({len(values)}) phải là bội của G ({G}).")
    if not values:
        return ([], 0.0)

    batch_std = _sample_mean_and_std(values)[1] if scale == "batch" else 0.0
    advantages: list[float] = []
    zero_std_groups = 0
    num_groups = len(values) // G

    for start in range(0, len(values), G):
        group = values[start:start + G]
        mean_g, std_g = _sample_mean_and_std(group)
        metric_std = batch_std if scale == "batch" else std_g
        if metric_std <= 1e-8:
            zero_std_groups += 1
        denom = 1.0 if scale == "none" else metric_std + eps_val
        for r in group:
            diff = r - mean_g
            advantages.append(0.0 if denom == 0.0 or diff == 0.0 else diff / denom)

    return (advantages, zero_std_groups / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    ratio_val = _require_finite_float(ratio, "ratio", non_negative=True)
    adv_val = _require_finite_float(adv, "adv")
    eps_low_val = _require_finite_float(eps_low, "eps_low", non_negative=True)
    eps_high_val = eps_low_val if eps_high is None else _require_finite_float(
        eps_high, "eps_high", non_negative=True
    )
    clipped = min(max(ratio_val, 1.0 - eps_low_val), 1.0 + eps_high_val)
    surrogate = min(ratio_val * adv_val, clipped * adv_val)
    return 0.0 if surrogate == 0.0 else -surrogate


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if not isinstance(loss_type, str) or loss_type not in {"grpo", "dapo"}:
        raise ValueError(f"loss_type phải là grpo hoặc dapo, nhận {loss_type!r}.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list có cùng số hàng.")

    kept_rows: list[list[float]] = []
    for row_losses, row_mask in zip(per_token, mask):
        if (not isinstance(row_losses, list) or not isinstance(row_mask, list)
                or len(row_losses) != len(row_mask)):
            raise ValueError("Mỗi hàng của per_token và mask phải là list cùng độ dài.")
        kept: list[float] = []
        for loss_val, mask_val in zip(row_losses, row_mask):
            val = _require_finite_float(loss_val, "per_token[][]")
            if isinstance(mask_val, bool) or not isinstance(mask_val, int) or mask_val not in (0, 1):
                raise ValueError(f"mask phải là int 0 hoặc 1, nhận {mask_val!r}.")
            if mask_val == 1:
                kept.append(val)
        kept_rows.append(kept)

    if not kept_rows:
        return 0.0
    if loss_type == "grpo":
        row_means = [math.fsum(row) / len(row) if row else 0.0 for row in kept_rows]
        return math.fsum(row_means) / len(row_means)
    total_tokens = sum(len(row) for row in kept_rows)
    if total_tokens == 0:
        return 0.0
    return math.fsum(val for row in kept_rows for val in row) / total_tokens
