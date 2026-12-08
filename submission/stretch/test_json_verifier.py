import pytest

from submission.stretch.json_verifier import parse_net_quantity, verify_json


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    ('  {"net_quantity":-24}\n', "-24"),
    ('{"net_quantity": 0}', "0"),
])
def test_valid(text, answer):
    assert verify_json(text, answer) == 1.0


def test_duplicate_keys_rejected():
    # json.loads mặc định giữ giá trị cuối (12) nên sẽ chấm đúng nhầm.
    text = '{"net_quantity": 9, "net_quantity": 12}'
    assert parse_net_quantity(text) is None
    assert verify_json(text, "12") == 0.0


@pytest.mark.parametrize("text", ['{"net_quantity": true}', '{"net_quantity": false}'])
def test_bool_rejected(text):
    # True == 1 và False == 0 trong Python.
    assert verify_json(text, "1") == 0.0
    assert verify_json(text, "0") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 13}',            # sai giá trị
    '{"net_quantity": 12.0}',          # float
    '{"net_quantity": 1.2e1}',         # số mũ
    '{"net_quantity": "12"}',          # chuỗi
    '{"net_quantity": null}',
    '{"net_quantity": NaN}',
    '{"net_quantity": 12, "note": 1}', # khóa thừa
    '{"quantity": 12}',                # sai tên khóa
    '[12]',
    '{"net_quantity": 12}{"net_quantity": 12}',
    'Đáp số: 12',
    '{"net_quantity": 12',             # JSON hỏng
])
def test_wrong_values_rejected(text):
    assert verify_json(text, "12") == 0.0


def test_truncated_and_bad_answer():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json('{"net_quantity": 12}', 12) == 0.0
