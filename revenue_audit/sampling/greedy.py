"""Greedy theo risk_score, có kiểm tra ràng buộc (xấp xỉ nhanh, không đảm bảo tối ưu)."""

from __future__ import annotations

import time

import numpy as np

from .baselines import _failed, constructive_select
from .problem import SampleResult, SamplingProblem, make_result


def greedy_by_risk(problem: SamplingProblem) -> SampleResult:
    t0 = time.perf_counter()
    # Sắp giảm dần theo risk, hòa thì theo chỉ số để kết quả xác định.
    order = np.lexsort((np.arange(problem.n), -problem.risk))
    sel = constructive_select(problem, order)
    if sel is None:
        return _failed(problem, "greedy", time.perf_counter() - t0)
    return make_result(problem, "greedy", sel, time.perf_counter() - t0)
