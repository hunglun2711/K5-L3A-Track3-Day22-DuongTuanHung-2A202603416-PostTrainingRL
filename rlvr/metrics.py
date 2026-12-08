"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, and k must be ints")
    if n < 1 or not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, and families must be dicts")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b, and families must share a non-empty set of keys")
    if type(iters) is not int or iters < 1:
        raise ValueError("iters must be a positive int")
    if type(seed) is not int:
        raise ValueError("seed must be an int")

    sorted_ids = sorted(a.keys(), key=lambda key: key if isinstance(key, str) else "")
    by_family: dict[str, list[float]] = defaultdict(list)
    total_delta = 0.0
    for task_id in a:
        if not _is_nonempty_str(task_id):
            raise ValueError("All task IDs must be non-empty strings")
        if not _is_finite_number(a[task_id]) or not _is_finite_number(b[task_id]):
            raise ValueError(f"Metric values for {task_id!r} must be finite numbers")
        if not _is_nonempty_str(families[task_id]):
            raise ValueError(f"Family name for {task_id!r} must be a non-empty string")

    for task_id in sorted_ids:
        delta = float(a[task_id]) - float(b[task_id])
        by_family[families[task_id]].append(delta)
        total_delta += delta

    n_total = len(sorted_ids)
    point_estimate = float(total_delta / n_total)
    sorted_families = sorted(by_family.keys())

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        sample_sum = 0.0
        for fam in sorted_families:
            deltas = by_family[fam]
            m = len(deltas)
            for _ in range(m):
                sample_sum += deltas[rng.randrange(m)]
        boot_means.append(sample_sum / n_total)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (point_estimate, float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _compute_group_metrics(group_rows: list[dict], ks: list[int]) -> dict:
    id_counts: dict[str, list[int]] = {}
    greedy_correct = 0
    greedy_total = 0
    fmt_sum = 0
    trunc_sum = 0
    len_sum = 0

    for row in group_rows:
        task_id = row["id"]
        if task_id not in id_counts:
            id_counts[task_id] = [0, 0]
        if row["greedy"]:
            greedy_correct += row["correct"]
            greedy_total += 1
        else:
            id_counts[task_id][0] += 1
            id_counts[task_id][1] += row["correct"]
        fmt_sum += int(row["formatted"])
        trunc_sum += int(row["truncated"])
        len_sum += row["length"]

    n_rows = len(group_rows)
    n_ids = len(id_counts)
    result = {
        f"pass_at_{k}": float(sum(pass_at_k(n, c, k) for n, c in id_counts.values()) / n_ids)
        for k in ks
    }
    result["greedy_accuracy"] = float(greedy_correct / greedy_total)
    result["format_rate"] = float(fmt_sum / n_rows)
    result["truncation_rate"] = float(trunc_sum / n_rows)
    result["mean_length"] = float(len_sum / n_rows)
    return result


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if isinstance(k_list, (str, bytes, dict)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list must be a sequence of unique positive ints")
    ks = list(k_list)
    if any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = defaultdict(set)
    pair_greedy: dict[tuple[str, str], int] = defaultdict(int)
    pair_regular: dict[tuple[str, str], int] = defaultdict(int)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, and id must be non-empty strings")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, and truncated must be bools")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if type(length) is not int or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, task_id)
        if pair in pair_family and pair_family[pair] != fam:
            raise ValueError(f"Inconsistent family for {pair}")
        pair_family[pair] = fam
        if sample_idx in pair_samples[pair]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        pair_samples[pair].add(sample_idx)
        if greedy:
            pair_greedy[pair] += 1
        else:
            pair_regular[pair] += 1
        by_ckpt[ckpt].append(row)

    max_k = max(ks) if ks else 0
    for pair in pair_family:
        if pair_greedy[pair] != 1:
            raise ValueError(f"Pair {pair} must have exactly one greedy sample")
        if pair_regular[pair] < 1 or pair_regular[pair] < max_k:
            raise ValueError(f"Pair {pair} has insufficient regular samples ({pair_regular[pair]})")

    summary: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        ckpt_summary = _compute_group_metrics(ckpt_rows, ks)
        fam_buckets: dict[str, list[dict]] = defaultdict(list)
        for row in ckpt_rows:
            fam_buckets[row["family"]].append(row)
        ckpt_summary["by_family"] = {
            fam: _compute_group_metrics(fam_buckets[fam], ks)
            for fam in sorted(fam_buckets.keys())
        }
        summary[ckpt] = ckpt_summary

    return summary
