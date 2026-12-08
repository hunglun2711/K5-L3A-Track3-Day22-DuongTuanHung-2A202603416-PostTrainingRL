"""Conversational reward callbacks for TRL."""

from .verifiers import parse_final_line, verify_final_line


def _extract_texts(completions) -> list[str]:
    if not isinstance(completions, list):
        raise ValueError("completions must be a list")
    texts: list[str] = []
    for item in completions:
        if (
            not isinstance(item, list)
            or len(item) != 1
            or not isinstance(item[0], dict)
            or not isinstance(item[0].get("content"), str)
        ):
            raise ValueError("Each completion must be a single-message list with str content")
        texts.append(item[0]["content"])
    return texts


def _validate_token_ids(ids) -> list[int]:
    if not isinstance(ids, list) or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError("completion_ids entries must be lists of non-negative ints")
    return ids


def _collect_eos(kwargs) -> tuple[int, set[int]]:
    max_len = kwargs.get("max_len", 128)
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len must be a positive int")
    eos_set: set[int] = set()
    eos_token_id = kwargs.get("eos_token_id", None)
    if eos_token_id is not None:
        if type(eos_token_id) is not int or eos_token_id < 0:
            raise ValueError("eos_token_id must be a non-negative int")
        eos_set.add(eos_token_id)
    eos_token_ids = kwargs.get("eos_token_ids", None)
    if eos_token_ids is not None:
        if not isinstance(eos_token_ids, (list, tuple, set)):
            raise ValueError("eos_token_ids must be a sequence or set of non-negative ints")
        for tok in eos_token_ids:
            if type(tok) is not int or tok < 0:
                raise ValueError("eos_token_ids entries must be non-negative ints")
            eos_set.add(tok)
    return max_len, eos_set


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
    if not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("answer and completion_ids must be lists")
    if not (len(texts) == len(answer) == len(completion_ids)):
        raise ValueError("completions, answer, and completion_ids must have equal length")
    for ans in answer:
        if not isinstance(ans, str):
            raise ValueError("answer entries must be strings")
    validated_ids = [_validate_token_ids(ids) for ids in completion_ids]
    max_len, eos_set = _collect_eos(kwargs)

    scores: list[float] = []
    for text, ans, ids in zip(texts, answer, validated_ids):
        truncated = len(ids) >= max_len and not any(tok in eos_set for tok in ids)
        scores.append(float(verify_final_line(text, ans, truncated)))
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
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len must be a positive int")
    if type(cache) is not int or not 1 <= cache <= max_len:
        raise ValueError("cache must be an int in [1, max_len]")
    if not isinstance(completion_ids, list):
        raise ValueError("completion_ids must be a list")
    validated_ids = [_validate_token_ids(ids) for ids in completion_ids]

    start = max_len - cache
    penalties: list[float] = []
    for ids in validated_ids:
        length = len(ids)
        if length <= start:
            penalties.append(0.0)
        elif length >= max_len:
            penalties.append(-1.0)
        else:
            penalties.append(float((start - length) / cache))
    return penalties
