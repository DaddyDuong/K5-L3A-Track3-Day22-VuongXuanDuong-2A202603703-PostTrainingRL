"""S3 · Verifier cho đầu ra JSON có trường net_quantity.

Hợp đồng: toàn bộ completion (bỏ whitespace hai đầu) là đúng một JSON object có đúng một khóa
"net_quantity", giá trị là số nguyên JSON (không phải bool, float, chuỗi, null) và bằng answer.
Bị cắt ngang (truncated=True) luôn nhận 0.0. Chặn:
  - khóa trùng: {"net_quantity": 9, "net_quantity": 12}  (json.loads mặc định giữ giá trị cuối)
  - bool: {"net_quantity": true} (bool là int con trong Python, True == 1)
  - giá trị sai kiểu: 12.0, "12", null, NaN/Infinity, số mũ 1.2e1
  - khóa thừa, mảng, nhiều object nối nhau
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _DuplicateKey(f"Khóa trùng: {keys}")
    return dict(pairs)


def _reject_constant(name):
    raise ValueError(f"Hằng số không hợp lệ: {name}")


def parse_net_quantity(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicates,
                          parse_constant=_reject_constant, parse_float=_reject_constant)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict) or set(data) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    if (not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None
            or not isinstance(truncated, bool) or truncated):
        return 0.0
    value = parse_net_quantity(text)
    return 1.0 if value is not None and value == int(answer) else 0.0
