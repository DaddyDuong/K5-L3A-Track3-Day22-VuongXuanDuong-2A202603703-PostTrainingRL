"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số nguyên cuối cùng ở bất kỳ đâu trong text.
    ("Mã phiếu: 12", "12", False),                      # số không phải đáp số
    ("Có thể là 7 hoặc 12", "12", False),               # liệt kê nhiều lựa chọn
    ("Đáp số: 7\nĐáp số: 12", "12", False),             # hai dòng đáp số
    ("Đáp số: 7\nTổng kiểm tra: 12", "12", False),      # dòng cuối không phải nhãn
    ("Đáp số: 1,012", "12", False),                     # dấu phẩy nghìn, weak đọc 012
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),                       # số 0 đầu
    ("Đáp số: 12 sản phẩm", "12", False),               # có đơn vị sau số
    ("Đáp số: 12", "12", True),                         # completion bị cắt ngang
    ("Đáp số: 12  ", "12", False),                      # khoảng trắng thừa cuối dòng
    ("**Đáp số: 12**", "12", False),                    # bọc markdown
    ("Đáp số：12", "12", False),                         # dấu hai chấm full-width
    # CP5 · exploit mới: dấu trừ Unicode (U+2212). Model trả -12 nhưng
    # verifier yếu bỏ qua ký tự "−" nên đọc thành +12 và chấm đúng.
    ("Đáp số: \u221212", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "Dấu trừ Unicode (U+2212 MINUS SIGN) trước số: weak_verifier chỉ nhận '-' ASCII "
        "nên bỏ mất dấu âm và đọc '−12' thành 12, chấm đúng một đáp án sai dấu. "
        "Verifier C1 chỉ nhận số nguyên ASCII chuẩn nên chấm 0."
    ),
    "text": "Đáp số: \u221212",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


def test_new_exploit_reproduces():
    """NEW_EXPLOIT nằm trong CASES, lừa được verifier yếu và bị C1 loại."""
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(case[0], case[1]) == 1.0
    assert verify_final_line(*case) == 0.0
    # Câu trả lời đúng với dấu trừ ASCII vẫn được C1 chấm đúng.
    assert verify_final_line("Đáp số: -12", "-12", False) == 1.0


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
