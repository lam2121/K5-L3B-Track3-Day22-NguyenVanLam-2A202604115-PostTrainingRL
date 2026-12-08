"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import parse_final_line, verify_final_line


def _require_strict_int(value, name: str, *, min_value: int = 0) -> int:
    """Validate that value is an int (not bool) at least min_value."""
    if isinstance(value, bool) or not isinstance(value, int) or value < min_value:
        raise ValueError(f"{name} phải là int >= {min_value}, nhận {value!r}.")
    return value


def _extract_texts(completions) -> list[str]:
    """Validate conversational completions and return their single message contents."""
    if not isinstance(completions, list):
        raise ValueError("completions phải là list.")
    texts: list[str] = []
    for item in completions:
        if not isinstance(item, list) or len(item) != 1:
            raise ValueError("Mỗi completion phải là list chứa đúng một message.")
        message = item[0]
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ValueError("Message của completion phải là dict có content kiểu str.")
        texts.append(message["content"])
    return texts


def _validate_batch_token_ids(completion_ids) -> list[list[int]]:
    """Validate a batch of token ID lists."""
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids phải là list các list token ID.")
    for ids in completion_ids:
        if not isinstance(ids, list):
            raise ValueError("Mỗi phần tử của completion_ids phải là list.")
        for token_id in ids:
            _require_strict_int(token_id, "token_id", min_value=0)
    return completion_ids


def _collect_eos_ids(eos_token_id, eos_token_ids) -> set[int]:
    """Merge optional single and list EOS token IDs into a validated set."""
    eos_set: set[int] = set()
    if eos_token_id is not None:
        eos_set.add(_require_strict_int(eos_token_id, "eos_token_id", min_value=0))
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, (list, tuple)):
            raise ValueError("eos_token_ids phải là list EOS hoặc None.")
        for token_id in eos_token_ids:
            eos_set.add(_require_strict_int(token_id, "eos_token_ids[]", min_value=0))
    return eos_set


def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    texts = _extract_texts(completions)
    if not isinstance(answer, list):
        raise ValueError("answer phải là list.")
    ids_batch = _validate_batch_token_ids(completion_ids)
    if not (len(texts) == len(answer) == len(ids_batch)):
        raise ValueError("completions, answer và completion_ids phải có cùng độ dài.")

    max_len = _require_strict_int(kwargs.get("max_len", 128), "max_len", min_value=1)
    eos_set = _collect_eos_ids(kwargs.get("eos_token_id", None), kwargs.get("eos_token_ids", None))

    scores: list[float] = []
    for text, target, ids in zip(texts, answer, ids_batch):
        truncated = len(ids) >= max_len and not any(token_id in eos_set for token_id in ids)
        scores.append(verify_final_line(text, target, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    texts = _extract_texts(completions)
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in texts]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    max_len_val = _require_strict_int(max_len, "max_len", min_value=1)
    cache_val = _require_strict_int(cache, "cache", min_value=1)
    if cache_val > max_len_val:
        raise ValueError(f"cache ({cache_val}) không được lớn hơn max_len ({max_len_val}).")
    ids_batch = _validate_batch_token_ids(completion_ids)

    start = max_len_val - cache_val
    penalties: list[float] = []
    for ids in ids_batch:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len_val:
            penalties.append(-1.0)
        else:
            penalties.append((start - length) / cache_val)
    return penalties
