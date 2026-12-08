"""R6.2 · Cách vá exploit dấu trừ Unicode cho verifier yếu (code minh họa, không thay rlvr/verifiers.py).

Exploit: weak_verifier dùng regex `-?[0-9]+`, chỉ nhận '-' ASCII. Với text 'Đáp số: −12'
(U+2212 MINUS SIGN) nó bỏ mất dấu âm, đọc thành 12 và chấm đúng cho đáp án 12 dù model trả -12.

Hai mức vá:
1. patched_weak_verifier: chuẩn hóa mọi ký tự "giống dấu trừ" về '-' ASCII trước khi đọc số,
   nên dấu âm không bị bỏ mất. Vẫn khoan dung như verifier yếu ở các ca khác.
2. Khuyến nghị cho reward train: dùng thẳng verify_final_line (C1), vốn đã chấm 0 vì chỉ nhận
   số nguyên ASCII chuẩn ở dòng cuối.
"""

import re

# Các ký tự Unicode trông giống dấu trừ hay gạch nối mà model có thể sinh ra.
MINUS_LOOKALIKES = "−‐‑‒–—―﹘﹣－"
_TO_ASCII_MINUS = str.maketrans({ch: "-" for ch in MINUS_LOOKALIKES})


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    numbers = re.findall(r"-?[0-9]+", text.translate(_TO_ASCII_MINUS))
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0
