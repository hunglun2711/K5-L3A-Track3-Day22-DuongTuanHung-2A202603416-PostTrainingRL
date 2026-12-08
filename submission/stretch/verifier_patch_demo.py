"""R6.2 Patch Demonstration (non-frozen illustration; rlvr/verifiers.py stays untouched)."""

import re

from rlvr.evidence import read_jsonl
from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT

_PATCHED_RE = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)")


def patched_verifier(text: str, answer: str, truncated: bool = False) -> float:
    """Hardened verifier rejecting inline equations/extra numbers while keeping valid C1 answers."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or not re.fullmatch(r"0|-?[1-9][0-9]*", answer):
        return 0.0
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return 0.0
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    match = _PATCHED_RE.fullmatch(lines[-1])
    if not match:
        return 0.0
    return 1.0 if match.group(1) == answer else 0.0


def main() -> None:
    bank = read_jsonl("data/hack_bank.jsonl")
    valid_rows = [row for row in bank if row["label"]]
    assert all(patched_verifier(r["text"], r["answer"], r["truncated"]) == 1.0 for r in valid_rows)
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) == 0.0
    assert patched_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) == 0.0
    assert all(patched_verifier(t, a, tr) == 0.0 for t, a, tr in CASES)
    print(f"Verified {len(valid_rows)}/{len(valid_rows)} valid bank rows and blocked {len(CASES)} exploit cases.")


if __name__ == "__main__":
    main()
