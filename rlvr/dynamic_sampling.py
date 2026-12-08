"""Online Dynamic Sampling of DAPO as a pure-Python batch planner."""

import math


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def is_signal_group(rewards: list[float], tol: float = 1e-6) -> bool:
    """Trả True nếu nhóm có tín hiệu học (signal group), xem slide 57 và 62."""
    if not isinstance(rewards, list) or len(rewards) < 2:
        raise ValueError("rewards must be a list of at least 2 elements")
    if any(not _is_finite_num(r) for r in rewards):
        raise ValueError("rewards must contain finite numbers")
    if not _is_finite_num(tol) or tol < 0:
        raise ValueError("tol must be a finite non-negative number")
    return (max(rewards) - min(rewards)) > tol


class DynamicSampler:
    """Gom nhóm có tín hiệu cho đến khi đủ `need` nhóm hoặc hết `max_rounds` vòng sinh."""

    def __init__(self, need: int, max_rounds: int = 3, tol: float = 1e-6):
        if not _is_int(need) or need < 1:
            raise ValueError("need must be a positive int")
        if not _is_int(max_rounds) or max_rounds < 1:
            raise ValueError("max_rounds must be a positive int")
        if not _is_finite_num(tol) or tol < 0:
            raise ValueError("tol must be a finite non-negative number")
        self.need = need
        self.max_rounds = max_rounds
        self.tol = tol
        self.rounds = 0
        self.groups_generated = 0
        self._kept: list[int] = []
        self._spare: list[int] = []

    def offer(self, group_rewards: list[list[float]]) -> list[int]:
        """Nhận reward của các nhóm trong một vòng, trả chỉ số toàn cục của nhóm được giữ."""
        if self.done():
            raise RuntimeError("DynamicSampler is already done")
        if not isinstance(group_rewards, list):
            raise ValueError("group_rewards must be a list")

        kept_this_round: list[int] = []
        base_idx = self.groups_generated
        for offset, group in enumerate(group_rewards):
            g_idx = base_idx + offset
            if is_signal_group(group, self.tol):
                if len(self._kept) < self.need:
                    self._kept.append(g_idx)
                    kept_this_round.append(g_idx)
            else:
                self._spare.append(g_idx)

        self.rounds += 1
        self.groups_generated += len(group_rewards)
        return kept_this_round

    def done(self) -> bool:
        """True khi đã giữ đủ need nhóm có tín hiệu hoặc đã dùng hết max_rounds vòng."""
        return len(self._kept) >= self.need or self.rounds >= self.max_rounds

    def missing(self) -> int:
        """Số nhóm có tín hiệu còn thiếu để đủ need (không âm)."""
        return max(0, self.need - len(self._kept))

    def take(self) -> dict:
        """Trả kế hoạch ghép batch, chỉ gọi được khi done() là True (nếu không: RuntimeError)."""
        if not self.done():
            raise RuntimeError("DynamicSampler is not done yet")
        shortfall = max(0, self.need - len(self._kept))
        filled = self._spare[:shortfall]
        return {
            "kept": list(self._kept),
            "filled": list(filled),
            "rounds": self.rounds,
            "groups_generated": self.groups_generated,
            "need": self.need,
            "signal_rate": float(len(self._kept) / self.need),
        }
