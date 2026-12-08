"""Ví dụ tính tay cho S4.

Nhóm G = 4, reward [1, 0, 0, 0], độ dài completion [2, 4, 1, 3], max_len = 4.
Bước update đầu (ratio = 1, chưa clip) nên token loss = -advantage.

Dr. GRPO: mean = 0.25 -> advantage [0.75, -0.25, -0.25, -0.25] (không chia std).
  token loss: c0 [-0.75]*2, c1 [0.25]*4, c2 [0.25]*1, c3 [0.25]*3
  tổng = -1.5 + 1.0 + 0.25 + 0.75 = 0.5 ; chia N * max_len = 16 -> 0.03125

GRPO (CP2): std mẫu của [1,0,0,0] = sqrt(0.75 / 3) = 0.5 -> advantage ≈ [1.4997, -0.4999, ...]
  trung bình theo completion: mỗi completion có loss hằng nên trung bình = -A_i;
  trung bình các completion = -mean(A) = 0.0  -> completion đúng và sai triệt tiêu nhau bất kể độ dài.

DAPO (CP2) với advantage Dr. GRPO: 0.5 / 10 token = 0.05.
"""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss, token_weights

REWARDS = [1, 0, 0, 0]
LENGTHS = [2, 4, 1, 3]


def per_token(advantages):
    return [[-adv] * length for adv, length in zip(advantages, LENGTHS)]


def masks():
    return [[1] * length for length in LENGTHS]


def test_dr_grpo_advantage_no_std():
    assert dr_grpo_advantages(REWARDS, 4) == [0.75, -0.25, -0.25, -0.25]


def test_hand_computed_losses():
    dr_adv = dr_grpo_advantages(REWARDS, 4)
    assert dr_grpo_loss(per_token(dr_adv), masks(), 4) == 0.03125
    assert aggregate_loss(per_token(dr_adv), masks(), "dapo") == pytest.approx(0.05)
    grpo_adv, _ = group_advantages(REWARDS, 4)
    assert grpo_adv[0] == pytest.approx(0.75 / (0.5 + 1e-4))
    assert aggregate_loss(per_token(grpo_adv), masks(), "grpo") == pytest.approx(0.0, abs=1e-12)


def test_mask_and_padding():
    # Token bị mask không góp loss nhưng mẫu số vẫn là N * max_len.
    assert dr_grpo_loss([[1.0, 5.0], [2.0]], [[1, 0], [1]], 4) == 3.0 / 8
    assert dr_grpo_loss([], [], 4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0] * 5], [[1] * 5], 4)


def test_length_bias_weights():
    grpo = token_weights(LENGTHS, 4, "grpo")
    dr = token_weights(LENGTHS, 4, "dr_grpo")
    # GRPO: token của completion dài (4) nặng bằng 1/4 token của completion ngắn (1).
    assert grpo[1] / grpo[2] == pytest.approx(0.25)
    # Dr. GRPO và DAPO: mọi token cùng trọng số.
    assert len(set(dr)) == 1 and len(set(token_weights(LENGTHS, 4, "dapo"))) == 1
