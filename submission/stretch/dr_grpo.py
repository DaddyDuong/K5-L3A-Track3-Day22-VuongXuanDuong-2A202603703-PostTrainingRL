"""S4 · Biến thể objective Dr. GRPO ("GRPO Done Right", Liu et al. 2025), bản vô hướng thuần Python.

Hai thay đổi so với GRPO của CP2:
1. Advantage chỉ trừ trung bình nhóm, không chia std (bỏ "question-level difficulty bias":
   nhóm gần toàn đúng hoặc toàn sai có std nhỏ nên bị phóng đại khi chia std).
2. Gộp loss bằng tổng token được giữ chia cho hằng số N * max_len (không phụ thuộc độ dài
   từng completion), bỏ "length bias": GRPO chia cho |o_i| nên completion sai mà dài bị phạt
   nhẹ hơn trên mỗi token. TRL gọi là loss_type="dr_grpo".

Trọng số của một token trong completion i (N completion):
  grpo    1 / (N * |o_i|)
  dapo    1 / sum_j |o_j|
  dr_grpo 1 / (N * max_len)
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Completion dài hơn max_len.")
    # Dùng aggregate_loss để kiểm tra hình dạng và mask như CP2.
    aggregate_loss(per_token, mask, "dapo")
    if not per_token:
        return 0.0
    kept = [value for row, flags in zip(per_token, mask) for value, flag in zip(row, flags) if flag]
    return math.fsum(kept) / (len(per_token) * max_len)


def token_weights(lengths: list[int], max_len: int, loss_type: str) -> list[float]:
    """Trọng số gradient của một token thuộc từng completion."""
    n = len(lengths)
    if loss_type == "grpo":
        return [1 / (n * length) for length in lengths]
    if loss_type == "dapo":
        return [1 / sum(lengths)] * n
    if loss_type == "dr_grpo":
        return [1 / (n * max_len)] * n
    raise ValueError(loss_type)
