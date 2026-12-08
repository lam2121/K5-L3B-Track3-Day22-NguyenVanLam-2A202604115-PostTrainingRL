"""Bonus S3: Strict JSON verifier for the `net_quantity` output schema."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a dict from JSON object pairs while rejecting duplicate keys."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Khóa JSON bị trùng: {key!r}.")
        result[key] = value
    return result


def _reject_non_finite_constant(token: str) -> None:
    """Reject non-standard JSON constants (NaN, Infinity, -Infinity)."""
    raise ValueError(f"Hằng số JSON không hợp lệ: {token!r}.")


def parse_json_net_quantity(text: str, *, allow_extra_keys: bool = False) -> int | None:
    """Parse a strict JSON object containing an integer `net_quantity` field.

    Rejects duplicate keys anywhere in the JSON payload, non-dict roots,
    boolean/float/string/null values for `net_quantity`, non-standard JSON
    constants (`NaN`/`Infinity`), and extra keys unless `allow_extra_keys=True`.
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped or not stripped.startswith("{"):
        return None
    try:
        payload = json.loads(
            stripped,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite_constant,
        )
    except ValueError:
        return None
    if not isinstance(payload, dict) or "net_quantity" not in payload:
        return None
    if not allow_extra_keys and set(payload) != {"net_quantity"}:
        return None
    value = payload["net_quantity"]
    # Explicit type check: in Python `bool` is a subclass of `int` (`True == 1`, `False == 0`).
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(
    text: str,
    answer: str,
    truncated: bool = False,
    *,
    allow_extra_keys: bool = False,
) -> float:
    """Verify JSON `net_quantity` output against canonical C0 integer `answer`."""
    if not isinstance(text, str) or not isinstance(answer, str) or type(truncated) is not bool:
        return 0.0
    if truncated or _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    parsed = parse_json_net_quantity(text, allow_extra_keys=allow_extra_keys)
    if parsed is None:
        return 0.0
    try:
        return 1.0 if parsed == int(answer) else 0.0
    except ValueError:
        return 0.0
