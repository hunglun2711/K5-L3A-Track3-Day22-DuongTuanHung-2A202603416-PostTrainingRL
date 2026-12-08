"""Split tasks and calibrate offline group sampling."""

import json
import math

from .prompting import prompt_hash

_VALID_SPLITS = frozenset({"train_pool", "dev", "heldout"})
_NON_HELDOUT_SPLITS = frozenset({"train_pool", "dev"})
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_nonempty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_int_not_bool(value: object) -> bool:
    return type(value) is int


def _is_finite_number(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _tokenize_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(expr)
    expect_operand = True
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if "0" <= ch <= "9":
            if not expect_operand:
                raise ValueError(f"Unexpected integer at index {i}")
            j = i + 1
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("INT", str(int(expr[i:j]))))
            i = j
            expect_operand = False
        elif ch == "-" and expect_operand:
            if i + 1 >= n or not ("0" <= expr[i + 1] <= "9"):
                raise ValueError(f"Invalid unary minus at index {i}")
            j = i + 2
            while j < n and "0" <= expr[j] <= "9":
                j += 1
            tokens.append(("INT", str(int(expr[i:j]))))
            i = j
            expect_operand = False
        elif ch in "+-*":
            if expect_operand:
                raise ValueError(f"Unexpected operator {ch!r} at index {i}")
            tokens.append(("OP", ch))
            i += 1
            expect_operand = True
        elif ch == "(":
            if not expect_operand:
                raise ValueError(f"Unexpected '(' at index {i}")
            tokens.append(("LPAREN", "("))
            i += 1
            expect_operand = True
        elif ch == ")":
            if expect_operand:
                raise ValueError(f"Unexpected ')' at index {i}")
            tokens.append(("RPAREN", ")"))
            i += 1
            expect_operand = False
        else:
            raise ValueError(f"Unsupported character {ch!r} at index {i}")
    if not tokens or expect_operand:
        raise ValueError("Empty or incomplete expression")
    return tokens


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
        raise TypeError("expr must be a str")
    tokens = _tokenize_expr(expr)
    pos = 0

    def parse_expr() -> str:
        node = parse_term()
        while pos < len(tokens) and tokens[pos] in (("OP", "+"), ("OP", "-")):
            op = tokens[pos][1]
            advance()
            right = parse_term()
            if op == "+" and node > right:
                node, right = right, node
            node = f"({node}{op}{right})"
        return node

    def parse_term() -> str:
        node = parse_factor()
        while pos < len(tokens) and tokens[pos] == ("OP", "*"):
            advance()
            right = parse_factor()
            if node > right:
                node, right = right, node
            node = f"({node}*{right})"
        return node

    def parse_factor() -> str:
        if pos >= len(tokens):
            raise ValueError("Unexpected end of expression")
        kind, val = tokens[pos]
        if kind == "INT":
            advance()
            return val
        if kind == "LPAREN":
            advance()
            inner = parse_expr()
            if pos >= len(tokens) or tokens[pos] != ("RPAREN", ")"):
                raise ValueError("Missing closing parenthesis")
            advance()
            return inner
        raise ValueError(f"Unexpected token {val!r}")

    def advance() -> None:
        nonlocal pos
        pos += 1

    result = parse_expr()
    if pos != len(tokens):
        raise ValueError("Unexpected trailing tokens")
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
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if isinstance(heldout_families, (str, bytes)) or not hasattr(heldout_families, "__iter__"):
        raise ValueError("heldout_families must be an iterable of non-empty strings")
    heldout_set = set()
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("heldout_families entries must be non-empty strings")
        heldout_set.add(fam)

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        raw_split = row.get("split")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id and family must be non-empty strings")
        if raw_split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split: {raw_split!r}")
        if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
            raise ValueError("prompt must be a non-empty list of message dicts")
        try:
            fp = expr_fingerprint(expr)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid expr in row {task_id!r}") from exc
        target_split = "heldout" if family in heldout_set else raw_split
        if family not in heldout_set and target_split not in _NON_HELDOUT_SPLITS:
            raise ValueError(f"Non-heldout family {family!r} cannot have split {raw_split!r}")
        canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        phash = prompt_hash(prompt)
        prepared.append((task_id, _SPLIT_PRIORITY[target_split], canonical_json, target_split, fp, phash, row))

    prepared.sort(key=lambda item: (item[0], item[1], item[2]))

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for task_id, _, _, target_split, fp, phash, row in prepared:
        if task_id in seen_ids or phash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(phash)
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
    if not _is_finite_number(p) or not 0.0 <= p <= 1.0:
        raise ValueError("p must be a finite number in [0, 1]")
    if not _is_int_not_bool(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    p_f = float(p)
    return float((p_f ** G) + ((1.0 - p_f) ** G))


def _validate_passrates(passrates: list[dict]) -> list[tuple[str, str, int]]:
    if not isinstance(passrates, list):
        raise ValueError("passrates must be a list")
    validated = []
    seen_ids: set[str] = set()
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate entry must be a dict")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id and family must be non-empty strings")
        if task_id in seen_ids:
            raise ValueError(f"Duplicate id in passrates: {task_id!r}")
        if not _is_int_not_bool(c) or not 0 <= c <= 8:
            raise ValueError(f"c must be an int in [0, 8], got {c!r}")
        if "n" in row:
            n_val = row["n"]
            if not _is_int_not_bool(n_val) or n_val != 8:
                raise ValueError(f"n must be int 8 when present, got {n_val!r}")
        seen_ids.add(task_id)
        validated.append((task_id, family, c))
    return validated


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
    if not _is_int_not_bool(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_int_not_bool(lo) or not _is_int_not_bool(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("lo and hi must be ints with 0 <= lo <= hi <= 8")
    if type(per_family) is not bool:
        raise ValueError("per_family must be a bool")

    validated = _validate_passrates(passrates)
    eligible = [(abs(c - 4), task_id, family) for task_id, family, c in validated if lo <= c <= hi]
    eligible.sort(key=lambda item: (item[0], item[1]))
    if len(eligible) < n:
        raise ValueError(f"Only {len(eligible)} eligible rows, need {n}")
    if n == 0:
        return []
    if not per_family:
        return [task_id for _, task_id, _ in eligible[:n]]

    by_family: dict[str, list[str]] = {}
    for _, task_id, family in eligible:
        by_family.setdefault(family, []).append(task_id)

    family_names = sorted(by_family)
    offsets = {fam: 0 for fam in family_names}
    selected: list[str] = []
    while len(selected) < n:
        for fam in family_names:
            idx = offsets[fam]
            bucket = by_family[fam]
            if idx < len(bucket):
                selected.append(bucket[idx])
                offsets[fam] = idx + 1
                if len(selected) == n:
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
    validated = _validate_passrates(passrates)
    if not _is_int_not_bool(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    if not isinstance(ids, list):
        raise ValueError("ids must be a list")
    by_id = {task_id: c for task_id, _, c in validated}
    seen: set[str] = set()
    for task_id in ids:
        if not isinstance(task_id, str) or task_id in seen or task_id not in by_id:
            raise ValueError(f"Invalid, duplicate, or missing id: {task_id!r}")
        seen.add(task_id)
    if not ids:
        return 0.0
    total = sum(zero_std_prob(by_id[task_id] / 8.0, G) for task_id in ids)
    return float(total / len(ids))
