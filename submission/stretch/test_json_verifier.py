"""Tests for Bonus S3 strict JSON verifier."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity_json, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('  {\n  "net_quantity": -24\n}  ', "-24", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
        ('{"net_quantity": 134}', "135", 0.0),
    ],
)
def test_valid_and_wrong_values(text, answer, expected):
    assert verify_json_net_quantity(text, answer) == expected


@pytest.mark.parametrize(
    "bad_json",
    [
        '{"net_quantity": 12, "net_quantity": 135}',  # duplicate key
        '{"net_quantity": true}',                     # bool rejected
        '{"net_quantity": false}',                    # bool rejected
        '{"net_quantity": 135.0}',                    # float rejected
        '{"net_quantity": "135"}',                    # string rejected
        '{"net_quantity": null}',                     # null rejected
        '{"net_quantity": 135, "extra": 1}',          # extra key rejected
        '{}',                                         # missing key
        '```json\n{"net_quantity": 135}\n```',        # markdown wrapper
        'Kết quả: {"net_quantity": 135}',             # prose prefix
        '{"net_quantity": 135',                       # malformed JSON
    ],
)
def test_rejects_duplicate_keys_bool_and_malformed(bad_json):
    assert parse_net_quantity_json(bad_json) is None
    assert verify_json_net_quantity(bad_json, "135") == 0.0
    assert verify_json_net_quantity(bad_json, "1") == 0.0
    assert verify_json_net_quantity(bad_json, "0") == 0.0


def test_rejects_truncated_and_bad_types():
    assert verify_json_net_quantity('{"net_quantity": 135}', "135", truncated=True) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 135}', "0135", truncated=False) == 0.0
    assert verify_json_net_quantity(None, "135") == 0.0
