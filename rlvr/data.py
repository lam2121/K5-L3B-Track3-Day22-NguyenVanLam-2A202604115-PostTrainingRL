"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _require_non_empty_str(value, field_name: str) -> str:
    """Validate that value is a non-empty, non-whitespace string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} phải là chuỗi khác rỗng.")
    return value


def _require_strict_int(value, field_name: str) -> int:
    """Validate that value is an int (excluding bool)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} phải là số nguyên (không phải bool).")
    return value


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    """Tokenize an integer arithmetic expression into INT, OP, and parens."""
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    expect_operand = True
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch == "(":
            if not expect_operand:
                raise ValueError(f"Thiếu toán tử trước '(' tại vị trí {i}.")
            tokens.append(("(", "("))
            i += 1
        elif ch == ")":
            if expect_operand:
                raise ValueError(f"Thiếu toán hạng trước ')' tại vị trí {i}.")
            tokens.append((")", ")"))
            i += 1
            expect_operand = False
        elif ch in {"+", "*"}:
            if expect_operand:
                raise ValueError(f"Toán tử {ch!r} không hợp lệ tại vị trí {i}.")
            tokens.append(("OP", ch))
            i += 1
            expect_operand = True
        elif ch == "-":
            if expect_operand:
                # Minus sign in operand position must immediately precede ASCII digits.
                j = i + 1
                if j >= n or not ("0" <= expr[j] <= "9"):
                    raise ValueError(f"Dấu âm phải đứng liền trước literal số nguyên tại vị trí {i}.")
                while j < n and "0" <= expr[j] <= "9":
                    j += 1
                tokens.append(("INT", str(int(expr[i:j]))))
                i = j
                expect_operand = False
            else:
                tokens.append(("OP", "-"))
                i += 1
                expect_operand = True
        elif "0" <= ch <= "9":
            if not expect_operand:
                raise ValueError(f"Thiếu toán tử trước số tại vị trí {i}.")
            j = i + 1
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("INT", str(int(expr[i:j]))))
            i = j
            expect_operand = False
        else:
            raise ValueError(f"Ký tự không hợp lệ {ch!r} tại vị trí {i}.")
    if not tokens or expect_operand:
        raise ValueError("Biểu thức rỗng hoặc kết thúc không hoàn chỉnh.")
    return tokens


def _validate_passrates(passrates: list[dict]) -> dict[str, tuple[str, int]]:
    """Validate passrate rows and return {id: (family, c)}."""
    if isinstance(passrates, (str, bytes, dict)) or not hasattr(passrates, "__iter__"):
        raise ValueError("passrates phải là chuỗi các bản ghi dict.")
    by_id: dict[str, tuple[str, int]] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        row_id = _require_non_empty_str(row.get("id"), "id")
        if row_id in by_id:
            raise ValueError(f"Trùng id trong passrates: {row_id}")
        family = _require_non_empty_str(row.get("family"), "family")
        c = _require_strict_int(row.get("c"), "c")
        if not (0 <= c <= 8):
            raise ValueError(f"Giá trị c ngoài miền [0, 8]: {c}")
        if "n" in row:
            n_val = _require_strict_int(row["n"], "n")
            if n_val != 8:
                raise ValueError(f"Trường n phải bằng 8, nhận {n_val}.")
        by_id[row_id] = (family, c)
    return by_id


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")
    tokens = _tokenize_expr(expr)
    pos = 0

    def parse_expr() -> str:
        nonlocal pos
        node = parse_term()
        while pos < len(tokens) and tokens[pos][0] == "OP" and tokens[pos][1] in {"+", "-"}:
            op = tokens[pos][1]
            pos += 1
            right = parse_term()
            if op == "+" and right < node:
                node = f"({right}+{node})"
            else:
                node = f"({node}{op}{right})"
        return node

    def parse_term() -> str:
        nonlocal pos
        node = parse_factor()
        while pos < len(tokens) and tokens[pos] == ("OP", "*"):
            pos += 1
            right = parse_factor()
            if right < node:
                node = f"({right}*{node})"
            else:
                node = f"({node}*{right})"
        return node

    def parse_factor() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("Biểu thức kết thúc bất ngờ.")
        kind, val = tokens[pos]
        if kind == "INT":
            pos += 1
            return val
        if kind == "(":
            pos += 1
            inner = parse_expr()
            if pos >= len(tokens) or tokens[pos] != (")", ")"):
                raise ValueError("Thiếu dấu ')' đóng ngoặc.")
            pos += 1
            return inner
        raise ValueError(f"Token không hợp lệ: {val!r}")

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError(f"Dư token sau biểu thức tại vị trí {pos}.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if isinstance(rows, (str, bytes, dict)) or not hasattr(rows, "__iter__"):
        raise ValueError("rows phải là chuỗi các bản ghi dict.")
    if isinstance(heldout_families, (str, bytes)) or not hasattr(heldout_families, "__iter__"):
        raise ValueError("heldout_families phải là tập hợp tên họ bài.")
    heldout_set = {_require_non_empty_str(fam, "heldout_family") for fam in heldout_families}

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng dữ liệu phải là dict.")
        row_id = _require_non_empty_str(row.get("id"), "id")
        family = _require_non_empty_str(row.get("family"), "family")
        expr = row.get("expr")
        if not isinstance(expr, str):
            raise ValueError("expr phải là chuỗi str.")
        fp = expr_fingerprint(expr)

        prompt = row.get("prompt")
        if (not isinstance(prompt, list) or not prompt
                or not all(isinstance(msg, dict) and msg for msg in prompt)):
            raise ValueError("prompt phải là danh sách message dict khác rỗng.")
        try:
            p_hash = prompt_hash(prompt)
        except (TypeError, ValueError) as exc:
            raise ValueError("prompt không tuần tự hóa JSON được.") from exc

        raw_split = row.get("split")
        if raw_split not in _SPLIT_PRIORITY:
            raise ValueError(f"split không hợp lệ: {raw_split!r}")
        if family in heldout_set:
            target_split = "heldout"
        else:
            if raw_split not in {"train_pool", "dev"}:
                raise ValueError(f"Họ {family!r} ngoài held-out không thể có split {raw_split!r}.")
            target_split = raw_split

        try:
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("Dòng dữ liệu không hợp lệ JSON.") from exc

        prepared.append((
            row_id,
            _SPLIT_PRIORITY[target_split],
            _SPLIT_PRIORITY[raw_split],
            canonical_json,
            target_split,
            p_hash,
            fp,
            row,
        ))

    prepared.sort(key=lambda item: item[:4])
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()
    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}

    for row_id, _, _, _, target_split, p_hash, fp, row in prepared:
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    G_val = _require_strict_int(G, "G")
    if G_val < 1:
        raise ValueError(f"G phải ít nhất bằng 1, nhận {G_val}.")
    if isinstance(p, bool) or not isinstance(p, (int, float)):
        raise ValueError("p phải là số thực hữu hạn (không phải bool).")
    p_val = float(p)
    if not math.isfinite(p_val) or not (0.0 <= p_val <= 1.0):
        raise ValueError(f"p phải thuộc đoạn [0, 1], nhận {p!r}.")
    if G_val == 1 or p_val == 0.0 or p_val == 1.0:
        return 1.0
    return float(p_val ** G_val + (1.0 - p_val) ** G_val)


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    n_val = _require_strict_int(n, "n")
    lo_val = _require_strict_int(lo, "lo")
    hi_val = _require_strict_int(hi, "hi")
    if n_val < 0:
        raise ValueError(f"n phải không âm, nhận {n_val}.")
    if not (0 <= lo_val <= hi_val <= 8):
        raise ValueError(f"Cần 0 <= lo <= hi <= 8, nhận lo={lo_val}, hi={hi_val}.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    validated = _validate_passrates(passrates)
    eligible = [
        (abs(c - 4), row_id, family)
        for row_id, (family, c) in validated.items()
        if lo_val <= c <= hi_val
    ]
    if len(eligible) < n_val:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện, nhỏ hơn n={n_val}.")
    if n_val == 0:
        return []

    eligible.sort(key=lambda item: (item[0], item[1]))
    if not per_family:
        return [row_id for _, row_id, _ in eligible[:n_val]]

    queues: dict[str, deque[str]] = {}
    for _, row_id, family in eligible:
        if family not in queues:
            queues[family] = deque()
        queues[family].append(row_id)

    sorted_families = sorted(queues)
    selected: list[str] = []
    while len(selected) < n_val:
        for family in sorted_families:
            q = queues[family]
            if q:
                selected.append(q.popleft())
                if len(selected) == n_val:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    G_val = _require_strict_int(G, "G")
    if G_val < 1:
        raise ValueError(f"G phải ít nhất bằng 1, nhận {G_val}.")
    validated = _validate_passrates(passrates)

    if isinstance(ids, (str, bytes, dict)) or not hasattr(ids, "__iter__"):
        raise ValueError("ids phải là danh sách chuỗi ID.")
    ids_list = list(ids)
    seen_ids: set[str] = set()
    for task_id in ids_list:
        if not isinstance(task_id, str):
            raise ValueError("Mỗi phần tử trong ids phải là str.")
        if task_id in seen_ids:
            raise ValueError(f"ID lặp trong ids: {task_id}")
        if task_id not in validated:
            raise ValueError(f"Thiếu ID trong passrates: {task_id}")
        seen_ids.add(task_id)

    if not ids_list:
        return 0.0

    total = sum(zero_std_prob(validated[task_id][1] / 8.0, G_val) for task_id in ids_list)
    return total / len(ids_list)
