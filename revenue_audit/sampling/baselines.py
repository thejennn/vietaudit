"""Baseline Lớp 1 (nghiệp vụ) và hàm dựng nghiệm khả thi dùng chung.

- random_sample, mus_sample: dựng nghiệm khả thi theo thứ tự ngẫu nhiên / theo xác suất tỉ lệ amount.
- top_risk, top_value: chọn top-K thuần túy, KHÔNG sửa vi phạm; cờ `feasible` cho biết có vi phạm không.
"""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from .problem import SampleResult, SamplingProblem, make_result


def constructive_select(problem: SamplingProblem, order: np.ndarray) -> Optional[list]:
    """Duyệt ứng viên theo `order` và chọn đúng K mẫu thỏa ràng buộc.

    Bước 1 (nếu bật ràng buộc tháng): với mỗi tháng lấy ứng viên đầu tiên trong thứ tự
    mà khách hàng chưa đạt m. Bước 2: lấp đầy đến K theo thứ tự, vẫn tôn trọng m.
    Trả về None nếu heuristic không tìm được nghiệm (không đảm bảo tìm được dù có nghiệm).
    """
    chosen: list = []
    chosen_set: set = set()
    cust_count: dict = {}

    def can_add(i: int) -> bool:
        return i not in chosen_set and cust_count.get(problem.customer_ids[i], 0) < problem.m

    def add(i: int) -> None:
        chosen.append(i)
        chosen_set.add(i)
        c = problem.customer_ids[i]
        cust_count[c] = cust_count.get(c, 0) + 1

    if problem.month_constraint:
        covered: set = set()
        for i in order:
            t = problem.months[i]
            if t not in covered and can_add(i):
                add(int(i))
                covered.add(t)
        if len(covered) < len(problem.distinct_months):
            return None

    for i in order:
        if len(chosen) == problem.k:
            break
        if can_add(int(i)):
            add(int(i))

    return chosen if len(chosen) == problem.k else None


def _failed(problem: SamplingProblem, method: str, runtime: float) -> SampleResult:
    return SampleResult(
        method=method, candidate_ids=[], feasible=False, objective=float("nan"),
        violations=["heuristic không tìm được nghiệm khả thi"], runtime_s=runtime,
    )


def random_sample(problem: SamplingProblem, seed: int) -> SampleResult:
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    sel = constructive_select(problem, rng.permutation(problem.n))
    if sel is None:
        return _failed(problem, "random", time.perf_counter() - t0)
    return make_result(problem, "random", sel, time.perf_counter() - t0, {"seed": seed})


def mus_sample(problem: SamplingProblem, seed: int) -> SampleResult:
    """MUS đơn giản: lấy mẫu không hoàn lại theo xác suất tỉ lệ amount (khóa Efraimidis-Spirakis).

    Đây không phải MUS đầy đủ của ISA 530 (khoảng tích lũy hệ thống); chỉ giữ ý tưởng
    "xác suất tỉ lệ với giá trị tiền", có seed để tái lập.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    w = np.clip(problem.amount, 1e-12, None)
    keys = rng.random(problem.n) ** (1.0 / w)
    order = np.argsort(-keys, kind="stable")
    sel = constructive_select(problem, order)
    if sel is None:
        return _failed(problem, "mus", time.perf_counter() - t0)
    return make_result(problem, "mus", sel, time.perf_counter() - t0, {"seed": seed})


def top_risk(problem: SamplingProblem) -> SampleResult:
    t0 = time.perf_counter()
    sel = np.argsort(-problem.risk, kind="stable")[: problem.k]
    return make_result(problem, "top_risk", sel, time.perf_counter() - t0)


def top_value(problem: SamplingProblem) -> SampleResult:
    t0 = time.perf_counter()
    sel = np.argsort(-problem.amount, kind="stable")[: problem.k]
    return make_result(problem, "top_value", sel, time.perf_counter() - t0)
