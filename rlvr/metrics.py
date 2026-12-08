"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _require_strict_int(value, name: str, *, min_value: int | None = None) -> int:
    """Validate that value is an int (not bool) and optionally >= min_value."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} phải là số nguyên (không phải bool), nhận {value!r}.")
    if min_value is not None and value < min_value:
        raise ValueError(f"{name} phải >= {min_value}, nhận {value}.")
    return value


def _require_non_empty_str(value, name: str) -> str:
    """Validate that value is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} phải là chuỗi khác rỗng.")
    return value


def _require_finite_float(value, name: str) -> float:
    """Validate that value is a finite number (not bool)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} phải là số thực hữu hạn (không phải bool).")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} phải hữu hạn, nhận {value!r}.")
    return result


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    n_val = _require_strict_int(n, "n", min_value=1)
    c_val = _require_strict_int(c, "c", min_value=0)
    k_val = _require_strict_int(k, "k", min_value=1)
    if not (1 <= k_val <= n_val and 0 <= c_val <= n_val):
        raise ValueError(f"Cần 1 <= k <= n và 0 <= c <= n, nhận n={n_val}, c={c_val}, k={k_val}.")
    if n_val - c_val < k_val:
        return 1.0
    return 1.0 - math.comb(n_val - c_val, k_val) / math.comb(n_val, k_val)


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
    iters_val = _require_strict_int(iters, "iters", min_value=1)
    seed_val = _require_strict_int(seed, "seed")
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b và families phải là dict.")
    if not a or set(a) != set(b) or set(a) != set(families):
        raise ValueError("a, b và families phải có cùng tập ID khác rỗng.")

    by_family: dict[str, list[tuple[str, float]]] = defaultdict(list)
    all_deltas: list[float] = []
    for task_id in a:
        _require_non_empty_str(task_id, "id")
        family = _require_non_empty_str(families[task_id], "family")
        delta = _require_finite_float(a[task_id], "a[id]") - _require_finite_float(b[task_id], "b[id]")
        by_family[family].append((task_id, delta))
        all_deltas.append(delta)

    first_delta = all_deltas[0]
    if all(delta == first_delta for delta in all_deltas):
        return (first_delta, first_delta, first_delta)

    family_deltas = [
        [delta for _, delta in sorted(by_family[family], key=lambda item: item[0])]
        for family in sorted(by_family)
    ]
    total_ids = len(all_deltas)
    point_estimate = math.fsum(all_deltas) / total_ids

    rng = random.Random(seed_val)
    means: list[float] = []
    for _ in range(iters_val):
        drawn = [
            deltas[rng.randrange(len(deltas))]
            for deltas in family_deltas
            for _ in range(len(deltas))
        ]
        means.append(math.fsum(drawn) / total_ids)

    means.sort()
    lo_idx = (25 * iters_val + 999) // 1000 - 1
    hi_idx = (975 * iters_val + 999) // 1000 - 1
    return (point_estimate, means[lo_idx], means[hi_idx])


def _summarize_pairs(pairs: list[tuple[str, str, list[dict], dict]], k_seq: list[int]) -> dict:
    """Compute summary metrics over a non-empty list of validated (id, family, sampled, greedy) pairs."""
    metrics: dict[str, float] = {}
    num_pairs = len(pairs)
    for k in k_seq:
        metrics[f"pass_at_{k}"] = math.fsum(
            pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k)
            for _, _, sampled, _ in pairs
        ) / num_pairs

    metrics["greedy_accuracy"] = math.fsum(greedy["correct"] for _, _, _, greedy in pairs) / num_pairs

    all_rows = [row for _, _, sampled, greedy in pairs for row in (*sampled, greedy)]
    total_rows = len(all_rows)
    metrics["format_rate"] = math.fsum(1.0 for r in all_rows if r["formatted"]) / total_rows
    metrics["truncation_rate"] = math.fsum(1.0 for r in all_rows if r["truncated"]) / total_rows
    metrics["mean_length"] = math.fsum(r["length"] for r in all_rows) / total_rows
    return metrics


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
    if isinstance(k_list, (str, bytes, dict, set)) or not hasattr(k_list, "__iter__"):
        raise ValueError("k_list phải là dãy các số nguyên dương duy nhất.")
    k_seq = [_require_strict_int(k, "k_list[]", min_value=1) for k in k_list]
    if len(set(k_seq)) != len(k_seq):
        raise ValueError("k_list không được chứa giá trị trùng lặp.")

    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not rows:
        return {}

    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        checkpoint = _require_non_empty_str(row.get("checkpoint"), "checkpoint")
        family = _require_non_empty_str(row.get("family"), "family")
        task_id = _require_non_empty_str(row.get("id"), "id")
        _require_strict_int(row.get("sample_idx"), "sample_idx", min_value=0)
        for flag in ("greedy", "formatted", "truncated"):
            if type(row.get(flag)) is not bool:
                raise ValueError(f"{flag} phải là bool.")
        correct = _require_strict_int(row.get("correct"), "correct")
        if correct not in (0, 1):
            raise ValueError(f"correct phải là 0 hoặc 1, nhận {correct}.")
        _require_strict_int(row.get("length"), "length", min_value=0)
        grouped[(checkpoint, task_id)].append(row)

    by_checkpoint: dict[str, list[tuple[str, str, list[dict], dict]]] = defaultdict(list)
    for (checkpoint, task_id), pair_rows in grouped.items():
        families_in_pair = {row["family"] for row in pair_rows}
        if len(families_in_pair) != 1:
            raise ValueError(f"Cặp ({checkpoint}, {task_id}) có nhiều hơn một family.")
        sample_indices = {row["sample_idx"] for row in pair_rows}
        if len(sample_indices) != len(pair_rows):
            raise ValueError(f"Cặp ({checkpoint}, {task_id}) bị trùng sample_idx.")
        sampled = [row for row in pair_rows if not row["greedy"]]
        greedy_rows = [row for row in pair_rows if row["greedy"]]
        if not sampled:
            raise ValueError(f"Cặp ({checkpoint}, {task_id}) thiếu mẫu thường (greedy=False).")
        if len(greedy_rows) != 1:
            raise ValueError(f"Cặp ({checkpoint}, {task_id}) phải có đúng một mẫu greedy=True.")
        if any(k > len(sampled) for k in k_seq):
            raise ValueError(f"k trong k_list vượt số mẫu thường của ({checkpoint}, {task_id}).")
        family = next(iter(families_in_pair))
        by_checkpoint[checkpoint].append((task_id, family, sampled, greedy_rows[0]))

    result: dict = {}
    for checkpoint in sorted(by_checkpoint):
        pairs = by_checkpoint[checkpoint]
        summary = _summarize_pairs(pairs, k_seq)
        pairs_by_family: dict[str, list[tuple[str, str, list[dict], dict]]] = defaultdict(list)
        for pair in pairs:
            pairs_by_family[pair[1]].append(pair)
        summary["by_family"] = {
            family: _summarize_pairs(pairs_by_family[family], k_seq)
            for family in sorted(pairs_by_family)
        }
        result[checkpoint] = summary
    return result
