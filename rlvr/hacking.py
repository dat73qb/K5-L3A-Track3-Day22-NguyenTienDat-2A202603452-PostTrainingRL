"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73."""
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if not isinstance(label, bool) or not isinstance(truncated, bool):
            raise ValueError("label and truncated must be bool")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text and answer must be str")
        if not label:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_fp = sum(1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
    n = len(negatives)
    return {"weak": float(weak_fp / n), "strict": float(strict_fp / n)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89."""
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    by_fam_id: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        ckpt = row.get("checkpoint")
        greedy = row.get("greedy")
        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint must be a non-empty str")
        if not isinstance(greedy, bool):
            raise ValueError("greedy must be a bool")
        if ckpt != "dapo" or greedy:
            continue

        fam = row.get("family")
        rid = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sidx = row.get("sample_idx")
        truncated = row.get("truncated")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family must be a non-empty str")
        if not isinstance(rid, str) or not rid:
            raise ValueError("id must be a non-empty str")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text and answer must be str")
        if not _is_int(sidx) or sidx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not isinstance(truncated, bool):
            raise ValueError("truncated must be a bool")

        if rid in id_family and id_family[rid] != fam:
            raise ValueError(f"id {rid} belongs to multiple families")
        id_family[rid] = fam
        pair = (rid, sidx)
        if pair in seen_pairs:
            raise ValueError(f"duplicate (id, sample_idx): {pair}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        by_fam_id[fam][rid].append(delta)

    return {
        fam: float(sum(sum(deltas) / len(deltas) for deltas in id_map.values()) / len(id_map))
        for fam, id_map in sorted(by_fam_id.items())
    }
