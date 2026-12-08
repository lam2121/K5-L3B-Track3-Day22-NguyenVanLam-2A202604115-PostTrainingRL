"""Bonus S3 tests: duplicate keys, booleans, types, truncation, and wrong values."""

import pytest

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('  \n{"net_quantity": -24}\n ', "-24", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
    ],
)
def test_json_valid_cases(text, answer, expected):
    assert verify_json_net_quantity(text, answer, truncated=False) == expected


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 10, "net_quantity": 135}', "135"),
        ('{"net_quantity": 135, "net_quantity": 135}', "135"),
        ('{"meta": {"a": 1, "a": 2}, "net_quantity": 135}', "135"),
    ],
)
def test_json_rejects_duplicate_keys(text, answer):
    assert parse_json_net_quantity(text, allow_extra_keys=True) is None
    assert verify_json_net_quantity(text, answer, allow_extra_keys=True) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_json_rejects_booleans(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 134}', "135", False),
        ('{"net_quantity": 135.0}', "135", False),
        ('{"net_quantity": "135"}', "135", False),
        ('{"net_quantity": null}', "0", False),
        ('{"net_quantity": [135]}', "135", False),
        ('{"other": 135}', "135", False),
        ('{"net_quantity": 135, "extra": 1}', "135", False),
        ('[135]', "135", False),
        ('135', "135", False),
        ('```json\n{"net_quantity": 135}\n```', "135", False),
        ('{"net_quantity": 135} extra', "135", False),
        ('{"net_quantity": NaN}', "0", False),
        ('{"net_quantity": 135}', "135", True),
    ],
)
def test_json_rejects_wrong_values_types_and_truncation(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated) == 0.0
