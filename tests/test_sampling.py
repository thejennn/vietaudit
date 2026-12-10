"""Test module chọn mẫu: ràng buộc, ánh xạ ILP (đối chiếu vét cạn), QAOA smoke, metrics."""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revenue_audit.sampling import (  # noqa: E402
    InfeasibleError,
    SamplingProblem,
    greedy_by_risk,
    mus_sample,
    random_sample,
    solve_ilp,
    top_risk,
    top_value,
)
from revenue_audit.sampling.metrics import (  # noqa: E402
    feasibility,
    monetary_coverage,
    optimality_gap,
    recall_at_k,
    risk_coverage,
)
from revenue_audit.sampling.qubo import build_qubo  # noqa: E402

MONTHS = ["2026-01", "2026-02", "2026-03"]


def make_candidates(n: int, seed: int, n_customers: int | None = None, with_errors: bool = False) -> pd.DataFrame:
    """Dữ liệu ứng viên giả lập, tái lập theo seed (không phụ thuộc module data)."""
    rng = np.random.default_rng(seed)
    n_customers = n_customers or max(2, n // 3)
    df = pd.DataFrame({
        "candidate_id": [f"C{i:03d}" for i in range(n)],
        "txn_id": [f"T{i:03d}" for i in range(n)],
        "customer_id": rng.integers(0, n_customers, n).astype(str),
        "month": rng.choice(MONTHS, n),
        "risk_score": rng.random(n).round(4),
        "amount_vnd": rng.integers(1, 500, n) * 1000,
    })
    if with_errors:
        err = rng.random(n) < 0.3
        df["error_code"] = np.where(err, rng.choice(["REV-CUT-01", "REV-EXI-01", "REV-DUP-01"], n), None)
    return df


def is_valid_selection(problem: SamplingProblem, ids: list) -> bool:
    return feasibility(problem, ids)


# ---------------------------------------------------------------- ràng buộc

@pytest.mark.parametrize("seed", range(5))
def test_constraints_respected_by_random_greedy_ilp(seed):
    df = make_candidates(10, seed)
    problem = SamplingProblem.from_frame(df, k=5, m=2)

    ilp = solve_ilp(problem)
    greedy = greedy_by_risk(problem)
    rnd = random_sample(problem, seed=seed)

    for res in (ilp, greedy, rnd):
        assert res.feasible, (res.method, res.violations)
        assert len(res.candidate_ids) == 5
        assert is_valid_selection(problem, res.candidate_ids)
        counts = df.set_index("candidate_id").loc[res.candidate_ids, "customer_id"].value_counts()
        assert counts.max() <= 2
        assert set(df.set_index("candidate_id").loc[res.candidate_ids, "month"]) == set(df["month"])


def test_top_baselines_report_feasibility_without_repair():
    df = make_candidates(10, 0)
    problem = SamplingProblem.from_frame(df, k=5, m=2)
    for res in (top_risk(problem), top_value(problem)):
        assert len(res.candidate_ids) == 5
        assert res.feasible == is_valid_selection(problem, res.candidate_ids)
        assert res.feasible == (not res.violations)


def test_mus_is_seeded_and_feasible():
    df = make_candidates(12, 3)
    problem = SamplingProblem.from_frame(df, k=6, m=2)
    a = mus_sample(problem, seed=11)
    b = mus_sample(problem, seed=11)
    assert a.candidate_ids == b.candidate_ids
    assert a.feasible


def test_k_below_month_count_drops_month_constraint():
    df = make_candidates(10, 1)
    problem = SamplingProblem.from_frame(df, k=2, m=3)
    assert problem.month_constraint is False
    assert any("bỏ ràng buộc phủ tháng" in note for note in problem.notes)
    res = solve_ilp(problem)
    assert res.feasible and len(res.candidate_ids) == 2


# ---------------------------------------------------------------- ILP = vét cạn

@pytest.mark.parametrize("seed", range(12))
def test_ilp_matches_bruteforce(seed):
    rng = np.random.default_rng(1000 + seed)
    n = int(rng.integers(6, 13))
    df = make_candidates(n, 1000 + seed)
    k = int(rng.integers(2, n))
    m = int(rng.integers(1, 3))
    problem = SamplingProblem.from_frame(df, k=k, m=m)

    best = None
    for combo in itertools.combinations(range(n), k):
        if problem.is_feasible(combo):
            val = problem.objective(combo)
            if best is None or val > best:
                best = val

    if best is None:
        with pytest.raises(InfeasibleError):
            solve_ilp(problem)
    else:
        ilp = solve_ilp(problem)
        assert ilp.feasible
        assert ilp.objective == pytest.approx(best, abs=1e-6)


# ---------------------------------------------------------------- QAOA smoke

def test_qaoa_smoke_four_variables():
    from revenue_audit.sampling.qaoa import solve_qaoa

    df = pd.DataFrame({
        "candidate_id": ["c0", "c1", "c2", "c3"],
        "customer_id": ["A", "A", "B", "B"],
        "month": ["2026-01", "2026-02", "2026-01", "2026-02"],
        "risk_score": [0.9, 0.2, 0.5, 0.7],
        "amount_vnd": [10, 20, 30, 40],
    })
    problem = SamplingProblem.from_frame(df, k=2, m=1)
    res = solve_qaoa(problem, reps=1, maxiter=150, seed=7)

    assert res.method == "qaoa"
    assert isinstance(res.feasible, bool)
    assert isinstance(res.candidate_ids, list)
    assert set(res.candidate_ids) <= set(df["candidate_id"])
    assert res.feasible == (len(res.candidate_ids) == 2 and not res.violations)
    assert res.objective == pytest.approx(problem.objective(problem.indices_of(res.candidate_ids)))
    assert res.info["n_qubits"] >= 4
    assert res.info["depth"] > 0
    assert res.info["optimizer_evals"] > 0
    assert res.runtime_s > 0


def test_quadratic_program_is_minimize_with_negated_risk():
    from revenue_audit.sampling.qubo import build_quadratic_program

    df = make_candidates(6, 2)
    problem = SamplingProblem.from_frame(df, k=3, m=2)
    qp = build_quadratic_program(problem)
    lin = qp.objective.linear.to_array()
    assert qp.objective.sense.name == "MINIMIZE"
    assert [qp.variables[i].name for i in range(6)] == [f"x{i}" for i in range(6)]
    np.testing.assert_allclose(lin[:6], -problem.risk)

    _, qubo = build_qubo(problem)
    assert qubo.get_num_integer_vars() == 0
    assert qubo.get_num_binary_vars() >= 6


# ---------------------------------------------------------------- metrics (ví dụ tính tay)

def _hand_example():
    # Khách A: c0 (Jan), c1 (Feb); khách B: c2 (Jan), c3 (Feb). m=1, K=2.
    df = pd.DataFrame({
        "candidate_id": ["c0", "c1", "c2", "c3"],
        "customer_id": ["A", "A", "B", "B"],
        "month": ["2026-01", "2026-02", "2026-01", "2026-02"],
        "risk_score": [0.9, 0.5, 0.4, 0.8],
        "amount_vnd": [100, 50, 200, 10],
        "error_code": [None, "REV-CUT-01", None, "REV-DUP-01"],
    })
    return SamplingProblem.from_frame(df, k=2, m=1)


def test_metrics_hand_computed():
    p = _hand_example()
    sample = ["c0", "c3"]

    assert feasibility(p, sample) is True
    assert feasibility(p, ["c0", "c1"]) is False  # khách A vượt m=1

    assert p.objective(p.indices_of(sample)) == pytest.approx(1.7)
    assert risk_coverage(p, sample) == pytest.approx(1.7 / 2.6)
    assert monetary_coverage(p, sample) == pytest.approx(110 / 360)
    assert recall_at_k(p, sample) == pytest.approx(0.5)  # bắt REV-DUP-01 / tổng 2 lỗi

    assert optimality_gap(1.5, 2.0) == pytest.approx(0.25)
    assert optimality_gap(2.0, 2.0) == pytest.approx(0.0)


def test_recall_requires_error_column_and_handles_no_errors():
    df = make_candidates(6, 4)
    p = SamplingProblem.from_frame(df, k=2, m=2)
    with pytest.raises(ValueError):
        recall_at_k(p, ["C000", "C001"])

    df["error_code"] = None
    p = SamplingProblem.from_frame(df, k=2, m=2)
    assert recall_at_k(p, ["C000", "C001"]) is None

    assert optimality_gap(0.0, 0.0) == 0.0
    assert math.isnan(optimality_gap(1.0, 0.0))
