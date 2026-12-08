"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
import math

from rlvr.verifiers import verify_final_line, weak_verifier


def _require_non_empty_str(value, name: str) -> str:
    """Validate that value is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} phải là chuỗi khác rỗng.")
    return value


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        if type(row.get("label")) is not bool or type(row.get("truncated")) is not bool:
            raise ValueError("label và truncated phải là bool.")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text và answer phải là str.")
        if not row["label"]:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    total = len(negatives)
    weak_hits = sum(1 for row in negatives if weak_verifier(row["text"], row["answer"]) == 1.0)
    strict_hits = sum(
        1 for row in negatives if verify_final_line(row["text"], row["answer"], row["truncated"]) == 1.0
    )
    return {"weak": weak_hits / total, "strict": strict_hits / total}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")

    dapo_rows: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        _require_non_empty_str(row.get("checkpoint"), "checkpoint")
        _require_non_empty_str(row.get("family"), "family")
        _require_non_empty_str(row.get("id"), "id")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text và answer phải là str.")
        sample_idx = row.get("sample_idx")
        if isinstance(sample_idx, bool) or not isinstance(sample_idx, int):
            raise ValueError(f"sample_idx phải là int, nhận {sample_idx!r}.")
        if type(row.get("greedy")) is not bool or type(row.get("truncated")) is not bool:
            raise ValueError("greedy và truncated phải là bool.")
        if row["checkpoint"] == "dapo" and not row["greedy"]:
            dapo_rows.append(row)

    if not dapo_rows:
        return {}

    id_to_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    deltas_by_family_id: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))

    for row in dapo_rows:
        task_id = row["id"]
        family = row["family"]
        sample_idx = row["sample_idx"]
        if task_id in id_to_family and id_to_family[task_id] != family:
            raise ValueError(f"ID {task_id} xuất hiện ở nhiều họ khác nhau.")
        id_to_family[task_id] = family
        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Cặp (id, sample_idx) bị trùng: {pair}.")
        seen_pairs.add(pair)

        weak_score = weak_verifier(row["text"], row["answer"])
        strict_score = verify_final_line(row["text"], row["answer"], row["truncated"])
        deltas_by_family_id[family][task_id].append(weak_score - strict_score)

    inflation: dict[str, float] = {}
    for family in sorted(deltas_by_family_id):
        id_means = [
            math.fsum(deltas) / len(deltas)
            for deltas in deltas_by_family_id[family].values()
        ]
        inflation[family] = math.fsum(id_means) / len(id_means)
    return inflation
