"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_contents(completions) -> list[str]:
    if not isinstance(completions, list):
        raise ValueError("completions must be a list")
    contents: list[str] = []
    for item in completions:
        if not isinstance(item, list) or len(item) != 1 or not isinstance(item[0], dict):
            raise ValueError("each completion must be a single-message list of dict")
        content = item[0].get("content")
        if not isinstance(content, str):
            raise ValueError("completion content must be a str")
        contents.append(content)
    return contents


def _validate_token_batches(completion_ids) -> None:
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")
    for ids in completion_ids:
        if not isinstance(ids, list):
            raise ValueError("each item in completion_ids must be a list")
        for tid in ids:
            if not _is_int(tid) or tid < 0:
                raise ValueError("token id must be a non-negative int")


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79."""
    contents = _extract_contents(completions)
    if not isinstance(answer, list):
        raise ValueError("answer must be a list")
    _validate_token_batches(completion_ids)
    if not (len(contents) == len(answer) == len(completion_ids)):
        raise ValueError("completions, answer, and completion_ids must have equal length")

    max_len = kwargs.get("max_len", 128)
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len must be a positive int")

    eos_set: set[int] = set()
    eos_token_id = kwargs.get("eos_token_id", None)
    if eos_token_id is not None:
        if not _is_int(eos_token_id) or eos_token_id < 0:
            raise ValueError("eos_token_id must be a non-negative int")
        eos_set.add(eos_token_id)
    eos_token_ids = kwargs.get("eos_token_ids", None)
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, list):
            raise ValueError("eos_token_ids must be a list")
        for eid in eos_token_ids:
            if not _is_int(eid) or eid < 0:
                raise ValueError("each eos_token_id must be a non-negative int")
            eos_set.add(eid)

    scores: list[float] = []
    for text, ans, ids in zip(contents, answer, completion_ids):
        truncated = len(ids) >= max_len and not any(tid in eos_set for tid in ids)
        scores.append(verify_final_line(text, ans, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79."""
    contents = _extract_contents(completions)
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in contents]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64."""
    if not _is_int(max_len) or max_len < 1:
        raise ValueError("max_len must be a positive int")
    if not _is_int(cache) or not (1 <= cache <= max_len):
        raise ValueError("cache must satisfy 1 <= cache <= max_len")
    _validate_token_batches(completion_ids)

    start = max_len - cache
    penalties: list[float] = []
    for ids in completion_ids:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(-float(length - start) / float(cache))
    return penalties
