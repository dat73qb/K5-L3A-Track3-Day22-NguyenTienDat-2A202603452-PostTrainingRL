"""Build default GRPO and DAPO trainer configuration."""

import copy
from pathlib import Path

from rlvr.evidence import read_json

_SHARED_FIELDS_PATH = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "cp3" / "profile_fields.json"


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81."""
    if name not in ("grpo", "dapo"):
        raise ValueError("name must be 'grpo' or 'dapo'")
    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("out_dir must be a non-empty str")
    if not _is_int(seed) or seed < 0:
        raise ValueError("seed must be a non-negative int")

    config = copy.deepcopy(read_json(_SHARED_FIELDS_PATH))
    config["output_dir"] = out_dir
    config["seed"] = seed
    config["fp16"] = False
    config["bf16"] = False

    if name == "grpo":
        config["loss_type"] = "grpo"
        config["epsilon"] = 0.2
        config["epsilon_high"] = 0.2
        config["mask_truncated_completions"] = False
    else:
        config["loss_type"] = "dapo"
        config["epsilon"] = 0.2
        config["epsilon_high"] = 0.28
        config["mask_truncated_completions"] = True

    return config


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81."""
    if name not in ("grpo", "dapo"):
        raise ValueError("name must be 'grpo' or 'dapo'")
    if name == "grpo":
        names = ["correctness_reward", "format_reward"]
    else:
        names = ["correctness_reward", "format_reward", "overlong_penalty"]
    return names, [1.0] * len(names)
