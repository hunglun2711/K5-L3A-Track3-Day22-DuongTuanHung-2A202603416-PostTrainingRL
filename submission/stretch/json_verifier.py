"""Bonus S3: Strict JSON output verifier for net_quantity."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"0|-?[1-9][0-9]*")


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def parse_net_quantity_json(text: str) -> int | None:
    """Parse strict JSON object `{"net_quantity": <int>}`, rejecting duplicates and bools."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return None
    try:
        data = json.loads(stripped, object_pairs_hook=_no_duplicate_keys)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict) or set(data.keys()) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Return 1.0 iff text is valid strict JSON matching canonical integer answer and not truncated."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    parsed = parse_net_quantity_json(text)
    if parsed is None:
        return 0.0
    try:
        return 1.0 if str(parsed) == answer else 0.0
    except ValueError:
        return 0.0
