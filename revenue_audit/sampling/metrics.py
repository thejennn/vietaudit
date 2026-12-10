"""Chỉ số đánh giá mẫu chọn (chấm trên cùng hàm mục tiêu gốc)."""

from __future__ import annotations

import math
from typing import Iterable, Optional

from .problem import SamplingProblem


def optimality_gap(method_value: float, ilp_value: float) -> float:
    """(ILP - method) / ILP, tính trên giá trị mục tiêu gốc. 0 = đạt tối ưu."""
    if ilp_value == 0:
        return 0.0 if method_value == 0 else math.nan
    return (ilp_value - method_value) / ilp_value


def feasibility(problem: SamplingProblem, candidate_ids: Iterable[str]) -> bool:
    """True nếu tập mẫu thỏa mọi ràng buộc (K, m, phủ tháng)."""
    return problem.is_feasible(problem.indices_of(list(candidate_ids)))


def recall_at_k(problem: SamplingProblem, candidate_ids: Iterable[str]) -> Optional[float]:
    """Số lỗi bắt được trong mẫu / tổng số lỗi (cột error_code). None nếu không có lỗi nào.

    Chỉ dùng để chấm benchmark; không được dùng làm đầu vào chọn mẫu.
    """
    if problem.error_code is None:
        raise ValueError("Bài toán không có cột error_code")
    total = sum(1 for e in problem.error_code if e is not None)
    if total == 0:
        return None
    caught = sum(1 for i in problem.indices_of(list(candidate_ids)) if problem.error_code[i] is not None)
    return caught / total


def risk_coverage(problem: SamplingProblem, candidate_ids: Iterable[str]) -> float:
    """Σ risk_score của mẫu / Σ risk_score của toàn bộ ứng viên."""
    idx = problem.indices_of(list(candidate_ids))
    total = float(problem.risk.sum())
    return float(problem.risk[idx].sum()) / total if total else math.nan


def monetary_coverage(problem: SamplingProblem, candidate_ids: Iterable[str]) -> float:
    """Σ amount_vnd của mẫu / Σ amount_vnd của toàn bộ ứng viên."""
    idx = problem.indices_of(list(candidate_ids))
    total = float(problem.amount.sum())
    return float(problem.amount[idx].sum()) / total if total else math.nan
