"""Nghiệm tham chiếu chính xác bằng OR-Tools CP-SAT (mô hình 0-1)."""

from __future__ import annotations

import time

from ortools.sat.python import cp_model

from .problem import InfeasibleError, SampleResult, SamplingProblem, make_result

# CP-SAT chỉ nhận hệ số nguyên: nhân risk với 1e9 rồi làm tròn (sai số tối đa ~1e-9 mỗi ứng viên).
RISK_SCALE = 10**9


def solve_ilp(problem: SamplingProblem, time_limit_s: float = 60.0) -> SampleResult:
    t0 = time.perf_counter()
    n = problem.n
    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"x{i}") for i in range(n)]

    model.Add(sum(x) == problem.k)

    by_customer: dict = {}
    by_month: dict = {}
    for i in range(n):
        by_customer.setdefault(problem.customer_ids[i], []).append(i)
        by_month.setdefault(problem.months[i], []).append(i)

    for idx in by_customer.values():
        model.Add(sum(x[i] for i in idx) <= problem.m)

    if problem.month_constraint:
        for idx in by_month.values():
            model.AddBoolOr([x[i] for i in idx])

    model.Maximize(sum(int(round(problem.risk[i] * RISK_SCALE)) * x[i] for i in range(n)))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    status = solver.Solve(model)

    if status == cp_model.INFEASIBLE:
        raise InfeasibleError("ILP: bài toán không có nghiệm khả thi")
    if status != cp_model.OPTIMAL:
        raise RuntimeError(f"ILP không chứng minh được tối ưu: {solver.StatusName(status)}")

    sel = [i for i in range(n) if solver.Value(x[i])]
    return make_result(
        problem, "ilp", sel, time.perf_counter() - t0,
        {"status": solver.StatusName(status), "wall_time_solver_s": solver.WallTime()},
    )
