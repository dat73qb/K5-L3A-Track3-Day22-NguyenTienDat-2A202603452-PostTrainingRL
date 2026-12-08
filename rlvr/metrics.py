"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_num(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90."""
    if not _is_int(n) or not _is_int(c) or not _is_int(k):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("must satisfy 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - (math.comb(n - c, k) / math.comb(n, k)))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93."""
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, families must be dicts")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, families must be non-empty and share the exact same keys")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    by_family: dict[str, list[float]] = defaultdict(list)
    all_deltas: list[float] = []
    for rid in sorted(a.keys()):
        if not isinstance(rid, str) or not rid:
            raise ValueError("IDs must be non-empty strings")
        va, vb, fam = a[rid], b[rid], families[rid]
        if not _is_finite_num(va) or not _is_finite_num(vb):
            raise ValueError("a and b values must be finite numbers")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family names must be non-empty strings")
        delta = float(va - vb)
        by_family[fam].append(delta)
        all_deltas.append(delta)

    grouped_deltas = [by_family[fam] for fam in sorted(by_family.keys())]
    total_ids = len(all_deltas)
    point = sum(all_deltas) / total_ids

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for fam_deltas in grouped_deltas:
            m = len(fam_deltas)
            for _ in range(m):
                total += fam_deltas[rng.randrange(m)]
        boot_means.append(total / total_ids)

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = max(0, math.ceil(0.975 * iters) - 1)
    return (float(point), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91."""
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list must be a list or tuple")
    k_vals = list(k_list)
    if any(not _is_int(k) or k < 1 for k in k_vals) or len(set(k_vals)) != len(k_vals):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    by_ckpt_id: dict[tuple[str, str], list[dict]] = defaultdict(list)
    ckpt_rows: dict[str, list[dict]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        rid = row.get("id")
        sidx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("invalid checkpoint")
        if not isinstance(fam, str) or not fam:
            raise ValueError("invalid family")
        if not isinstance(rid, str) or not rid:
            raise ValueError("invalid id")
        if not _is_int(sidx) or sidx < 0:
            raise ValueError("invalid sample_idx")
        if not isinstance(greedy, bool) or not isinstance(formatted, bool) or not isinstance(truncated, bool):
            raise ValueError("greedy, formatted, truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be non-negative int")

        by_ckpt_id[(ckpt, rid)].append(row)
        ckpt_rows[ckpt].append(row)

    for (ckpt, rid), group in by_ckpt_id.items():
        if len({r["family"] for r in group}) != 1:
            raise ValueError(f"multiple families for {(ckpt, rid)}")
        if len({r["sample_idx"] for r in group}) != len(group):
            raise ValueError(f"duplicate sample_idx for {(ckpt, rid)}")
        greedy_cnt = sum(1 for r in group if r["greedy"])
        normal_cnt = len(group) - greedy_cnt
        if greedy_cnt != 1 or normal_cnt < 1:
            raise ValueError(f"invalid greedy/normal counts for {(ckpt, rid)}")
        if any(k > normal_cnt for k in k_vals):
            raise ValueError(f"k exceeds normal sample count for {(ckpt, rid)}")

    def compute_block(block: list[dict]) -> dict:
        by_id: dict[str, list[dict]] = defaultdict(list)
        for r in block:
            by_id[r["id"]].append(r)

        out: dict[str, float] = {}
        for k in k_vals:
            vals = []
            for id_rows in by_id.values():
                normal = [r for r in id_rows if not r["greedy"]]
                vals.append(pass_at_k(len(normal), sum(r["correct"] for r in normal), k))
            out[f"pass_at_{k}"] = float(sum(vals) / len(vals))

        greedy_rows = [r for r in block if r["greedy"]]
        out["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
        out["format_rate"] = float(sum(1.0 if r["formatted"] else 0.0 for r in block) / len(block))
        out["truncation_rate"] = float(sum(1.0 if r["truncated"] else 0.0 for r in block) / len(block))
        out["mean_length"] = float(sum(r["length"] for r in block) / len(block))
        return out

    result: dict[str, dict] = {}
    for ckpt in sorted(ckpt_rows.keys()):
        c_rows = ckpt_rows[ckpt]
        summary = compute_block(c_rows)
        fam_groups: dict[str, list[dict]] = defaultdict(list)
        for r in c_rows:
            fam_groups[r["family"]].append(r)
        summary["by_family"] = {
            fam: compute_block(fam_groups[fam])
            for fam in sorted(fam_groups.keys())
        }
        result[ckpt] = summary

    return result
