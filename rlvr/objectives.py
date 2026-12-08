"""Scalar exercises for grouped policy objectives."""

import math


def _is_finite_num(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57."""
    if not isinstance(rewards, list) or any(not _is_finite_num(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if not _is_int(G) or G < 1:
        raise ValueError("G must be a positive int")
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) must be a multiple of G")
    if not _is_finite_num(eps) or eps < 0:
        raise ValueError("eps must be a finite non-negative number")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale must be 'group', 'batch', or 'none'")

    if not rewards:
        return ([], 0.0)

    batch_std = _sample_std(rewards) if scale == "batch" else 0.0
    num_groups = len(rewards) // G
    zero_std_groups = 0
    advantages: list[float] = []

    for idx in range(0, len(rewards), G):
        group = rewards[idx:idx + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        ref_std = batch_std if scale == "batch" else std_g
        if ref_std <= 1e-8:
            zero_std_groups += 1
        denom = 1.0 if scale == "none" else (ref_std + eps)
        if denom == 0.0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend([(r - mean_g) / denom for r in group])

    return (advantages, float(zero_std_groups / num_groups))


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61."""
    if not _is_finite_num(ratio) or ratio < 0:
        raise ValueError("ratio must be a finite non-negative number")
    if not _is_finite_num(adv):
        raise ValueError("adv must be a finite number")
    if not _is_finite_num(eps_low) or eps_low < 0:
        raise ValueError("eps_low must be a finite non-negative number")
    if eps_high is not None and (not _is_finite_num(eps_high) or eps_high < 0):
        raise ValueError("eps_high must be None or a finite non-negative number")

    hi = eps_low if eps_high is None else eps_high
    clipped = min(max(ratio, 1.0 - eps_low), 1.0 + hi)
    return float(-min(ratio * adv, clipped * adv))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63."""
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type must be 'grpo' or 'dapo'")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")

    for row_l, row_m in zip(per_token, mask):
        if not isinstance(row_l, list) or not isinstance(row_m, list) or len(row_l) != len(row_m):
            raise ValueError("each row of per_token and mask must have equal length")
        for val in row_l:
            if not _is_finite_num(val):
                raise ValueError("token loss must be a finite number")
        for m in row_m:
            if not _is_int(m) or m not in (0, 1):
                raise ValueError("mask values must be 0 or 1")

    if not per_token:
        return 0.0

    if loss_type == "grpo":
        row_means: list[float] = []
        for row_l, row_m in zip(per_token, mask):
            kept = [val for val, m in zip(row_l, row_m) if m == 1]
            row_means.append(sum(kept) / len(kept) if kept else 0.0)
        return float(sum(row_means) / len(row_means))

    total_loss = 0.0
    total_tokens = 0
    for row_l, row_m in zip(per_token, mask):
        for val, m in zip(row_l, row_m):
            if m == 1:
                total_loss += val
                total_tokens += 1
    return float(total_loss / total_tokens) if total_tokens > 0 else 0.0
