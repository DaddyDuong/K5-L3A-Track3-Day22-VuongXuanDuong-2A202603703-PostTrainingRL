"""Chạy: .venv/bin/python -m pytest -q submission/stretch"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.patched_weak_verifier import MINUS_LOOKALIKES, patched_weak_verifier


def test_exploit_reproduces_on_original_weak():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert verify_final_line(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) == 0.0


@pytest.mark.parametrize("minus", list(MINUS_LOOKALIKES))
def test_patch_blocks_every_minus_lookalike(minus):
    assert weak_verifier(f"Đáp số: {minus}12", "12") == 1.0
    assert patched_weak_verifier(f"Đáp số: {minus}12", "12") == 0.0


@pytest.mark.parametrize("text,answer", [
    ("Đáp số: 12", "12"),
    ("Đáp số: -12", "-12"),
    ("48 - 72 = -24\nĐáp số: -24", "-24"),
    ("Tồn đầu 120 + 45 - 30 = 135\nĐáp số: 135", "135"),
    ("Đáp số: 0", "0"),
])
def test_correct_answers_still_pass(text, answer):
    assert patched_weak_verifier(text, answer) == 1.0
    assert verify_final_line(text, answer) == 1.0
