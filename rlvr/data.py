"""Split tasks and calibrate offline group sampling."""

from collections import defaultdict, deque
import json
import math

from rlvr.prompting import prompt_hash

_SPLIT_ORDER = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_passrate_rows(passrates: list[dict]) -> dict[str, tuple[str, int]]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    id_map: dict[str, tuple[str, int]] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("each passrate row must be a dict")
        rid = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not isinstance(rid, str) or not rid:
            raise ValueError("invalid id in passrates")
        if rid in id_map:
            raise ValueError(f"duplicate id in passrates: {rid}")
        if not isinstance(family, str) or not family:
            raise ValueError("invalid family in passrates")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError("invalid c in passrates")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("invalid n in passrates")
        id_map[rid] = (family, c)
    return id_map


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88."""
    if not isinstance(expr, str):
        raise TypeError("expr must be a str")

    n = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < n and expr[pos].isspace():
            pos += 1

    def parse_expr():
        nonlocal pos
        node = parse_term()
        while True:
            skip_ws()
            if pos < n and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                right = parse_term()
                node = (op, node, right)
            else:
                break
        return node

    def parse_term():
        nonlocal pos
        node = parse_factor()
        while True:
            skip_ws()
            if pos < n and expr[pos] == "*":
                pos += 1
                right = parse_factor()
                node = ("*", node, right)
            else:
                break
        return node

    def parse_factor():
        nonlocal pos
        skip_ws()
        if pos >= n:
            raise ValueError("unexpected end of expression")
        if expr[pos] == "(":
            pos += 1
            node = parse_expr()
            skip_ws()
            if pos >= n or expr[pos] != ")":
                raise ValueError("missing closing parenthesis")
            pos += 1
            return node
        start = pos
        if expr[pos] == "-":
            pos += 1
            if pos >= n or not ("0" <= expr[pos] <= "9"):
                raise ValueError("minus sign must precede an ASCII digit")
        if pos >= n or not ("0" <= expr[pos] <= "9"):
            raise ValueError(f"unexpected character at {pos}")
        while pos < n and ("0" <= expr[pos] <= "9"):
            pos += 1
        return str(int(expr[start:pos]))

    tree = parse_expr()
    skip_ws()
    if pos != n:
        raise ValueError(f"unexpected trailing characters at {pos}")

    def canonical(node) -> str:
        if isinstance(node, str):
            return node
        op, left, right = node
        l_str = canonical(left)
        r_str = canonical(right)
        if op in ("+", "*") and l_str > r_str:
            l_str, r_str = r_str, l_str
        return f"({l_str}{op}{r_str})"

    return canonical(tree)


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95."""
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    heldout_set = set(heldout_families)

    validated = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        rid = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        split = row.get("split")
        if not isinstance(rid, str) or not rid:
            raise ValueError("invalid id")
        if not isinstance(family, str) or not family:
            raise ValueError("invalid family")
        if not isinstance(expr, str):
            raise ValueError("invalid expr")
        if not isinstance(prompt, list):
            raise ValueError("invalid prompt")
        if split not in _SPLIT_ORDER:
            raise ValueError(f"invalid split: {split}")
        if family not in heldout_set and split == "heldout":
            raise ValueError("non-heldout family cannot have split='heldout'")
        fp = expr_fingerprint(expr)
        ph = prompt_hash(prompt)
        target_split = "heldout" if family in heldout_set else split
        canon_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        validated.append(((rid, _SPLIT_ORDER[split], canon_json), row, ph, fp, target_split))

    validated.sort(key=lambda item: item[0])

    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}

    for _, row, ph, fp, target_split in validated:
        rid = row["id"]
        if rid in seen_ids or ph in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(rid)
        seen_prompts.add(ph)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62."""
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not (0.0 <= p <= 1.0):
        raise ValueError("p must be a finite number in [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    return float((p ** G) + ((1.0 - p) ** G))


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95."""
    if not _is_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must satisfy 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be a bool")

    id_map = _validate_passrate_rows(passrates)
    eligible = [
        (abs(c - 4), rid, family)
        for rid, (family, c) in id_map.items()
        if lo <= c <= hi
    ]
    eligible.sort(key=lambda item: (item[0], item[1]))

    if len(eligible) < n:
        raise ValueError(f"not enough eligible rows: {len(eligible)} < {n}")
    if n == 0:
        return []
    if not per_family:
        return [item[1] for item in eligible[:n]]

    by_family: dict[str, deque[str]] = defaultdict(deque)
    for _, rid, family in eligible:
        by_family[family].append(rid)

    family_names = sorted(by_family.keys())
    selected: list[str] = []
    while len(selected) < n:
        for family in family_names:
            if by_family[family]:
                selected.append(by_family[family].popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57."""
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    id_map = _validate_passrate_rows(passrates)
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")
    seen: set[str] = set()
    for rid in ids:
        if not isinstance(rid, str) or rid not in id_map:
            raise ValueError(f"missing or invalid id: {rid}")
        if rid in seen:
            raise ValueError(f"duplicate id in ids: {rid}")
        seen.add(rid)
    if not ids:
        return 0.0
    total = sum(zero_std_prob(id_map[rid][1] / 8.0, G) for rid in ids)
    return float(total / len(ids))
