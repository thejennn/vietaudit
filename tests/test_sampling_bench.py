"""Test helper của benchmark chọn mẫu (Phase 5). Không chạy solver nặng."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revenue_audit.benchmark.sampling_bench import _pool, _row, summarize  # noqa: E402
from revenue_audit.sampling import SamplingProblem  # noqa: E402
from revenue_audit.sampling.problem import make_result  # noqa: E402
from revenue_audit.sampling.baselines import top_risk  # noqa: E402


def _report():
    return pd.DataFrame({
        "txn_id": ["T1", "T2", "T3"],
        "risk_score": [80.0, 20.0, 50.0],
        "customer_id": [7, 8, 7],
        "invoice_date": ["2015-12-28", "2015-03-02", "2015-03-04"],
        "amount_vnd": [1000, 2000, 3000],
    })


def _gt():
    return pd.DataFrame({
        "txn_id": ["T1", "T2", "T3"],
        "is_error": ["True", "False", "True"],
        "error_code": ["REV-CUT-01", None, "REV-DUP-01"],
    })


def test_pool_scales_risk_and_builds_month_and_error_labels():
    p = _pool(_report(), _gt())
    assert list(p["candidate_id"]) == ["T1", "T2", "T3"]
    assert p["risk_score"].between(0, 1).all()
    assert p.loc[p["candidate_id"] == "T1", "risk_score"].item() == 0.8
    assert p.loc[p["candidate_id"] == "T1", "month"].item() == "2015-12"
    assert p["customer_id"].tolist() == ["7", "8", "7"]
    assert p.loc[p["candidate_id"] == "T2", "error_code"].isna().all()


def test_row_for_missing_result_is_marked_not_ok():
    p = SamplingProblem.from_frame(_pool(_report(), _gt()), k=1, m=3)
    row = _row("qaoa", 8, 1, 3, 0, p, "qaoa", None, "skipped: 28 qubit", None)
    assert row["status"] == "skipped: 28 qubit"
    assert np.isnan(row["feasible"]) and np.isnan(row["error_recall"])


def test_row_measures_error_recall_and_coverage():
    p = SamplingProblem.from_frame(_pool(_report(), _gt()), k=2, m=3)
    res = make_result(p, "top_risk", [0, 2])  # T1 và T3 đều là lỗi
    row = _row("large", 3, 2, 3, 0, p, "top_risk", res, "", 1.5)
    assert row["status"] == "ok"
    assert row["errors_in_sample"] == 2
    assert row["error_recall"] == 1.0  # 2 / 2 lỗi trong pool
    assert row["customers_covered"] == 1
    assert row["months_covered"] == 2
    assert not np.isnan(row["optimality_gap"])


def test_summarize_aggregates_by_method(tmp_path):
    p = SamplingProblem.from_frame(_pool(_report(), _gt()), k=2, m=3)
    res = top_risk(p)
    rows = [_row("large", 3, 2, 3, s, p, "top_risk", res, "", 1.0) for s in range(2)]
    path = tmp_path / "s.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    out = summarize([path])
    assert len(out) == 1
    assert out.loc[0, "runs"] == 2 and out.loc[0, "ok"] == 2
    assert out.loc[0, "feasibility"] == 1.0


def test_row_records_simulator_qubits_and_violations():
    p = SamplingProblem.from_frame(_pool(_report(), _gt()), k=2, m=1)
    # T1 và T3 cùng khách 7, vượt m=1
    res = make_result(p, "qaoa", [0, 2], info={"n_qubits": 5, "simulator": "diagonal statevector on cpu"})
    row = _row("qaoa", 3, 2, 1, 0, p, "qaoa", res, "", 1.0)
    assert row["n_qubits"] == 5 and row["simulator"] == "diagonal statevector on cpu"
    assert row["feasible"] is False and "khách 7" in row["violations"]

    classical = _row("qaoa", 3, 2, 1, 0, p, "top_risk", top_risk(p), "", 1.0)
    assert classical["simulator"] == "" and np.isnan(classical["n_qubits"])


def _pool_of(n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "candidate_id": [f"T{i}" for i in range(n)],
        "customer_id": [str(i % 5) for i in range(n)],
        "month": [f"2015-0{1 + i % 2}" for i in range(n)],
        "risk_score": [0.5 + 0.03 * i for i in range(n)],
        "amount_vnd": [1000.0 * (i + 1) for i in range(n)],
        "error_code": [None] * n,
    })


def test_run_qaoa_resume_only_solves_missing_seeds(tmp_path, monkeypatch):
    import pytest

    from revenue_audit.benchmark import sampling_bench as sb
    from revenue_audit.sampling import greedy_by_risk
    from revenue_audit.sampling import qaoa as qaoa_module

    solved = []

    def fake_solve_qaoa(problem, seed=None, simulator="aer", **_kwargs):
        solved.append(seed)
        idx = problem.indices_of(greedy_by_risk(problem).candidate_ids)
        label = "diagonal statevector on cpu (classical simulation, shots)"
        return make_result(problem, "qaoa", idx, 0.1, {"n_qubits": 9, "simulator": label})

    monkeypatch.setattr(qaoa_module, "solve_qaoa", fake_solve_qaoa)
    partial = tmp_path / "_partial.csv"
    pool = _pool_of(12)

    first = sb.run_qaoa(pool, [8], str(partial), simulator="diag", n_seeds=1)
    assert solved == [0] and len(first) == len(sb.METHODS)

    # Lần chạy sau với nhiều seed hơn: seed 0 lấy từ file tạm, chỉ giải seed 1.
    rows = sb.run_qaoa(pool, [8], str(partial), simulator="diag", n_seeds=2, resume=True)
    assert solved == [0, 1]
    assert len(rows) == 2 * len(sb.METHODS)
    assert sorted({(r["n"], r["seed"]) for r in rows}) == [(8, 0), (8, 1)]
    assert len(pd.read_csv(partial)) == 2 * len(sb.METHODS)

    # Không nối kết quả của bộ mô phỏng khác vào cùng file.
    with pytest.raises(ValueError):
        sb.run_qaoa(pool, [8], str(partial), simulator="aer", n_seeds=2, resume=True)
    with pytest.raises(ValueError):
        sb.run_qaoa(pool, [8], str(partial), simulator="diag_fixed", n_seeds=2, resume=True)
    assert solved == [0, 1]


def _fake_solver(seen: list):
    from revenue_audit.sampling import greedy_by_risk

    def fake_solve_qaoa(problem, seed=None, **_kwargs):
        seen.append((seed, set(problem.candidate_ids)))
        idx = problem.indices_of(greedy_by_risk(problem).candidate_ids)
        label = "diagonal statevector on cpu (classical simulation, shots)"
        return make_result(problem, "qaoa", idx, 0.1, {"n_qubits": 9, "simulator": label})

    return fake_solve_qaoa


def test_run_qaoa_time_budget_stops_before_starting_a_new_instance(tmp_path, monkeypatch):
    from revenue_audit.benchmark import sampling_bench as sb
    from revenue_audit.sampling import qaoa as qaoa_module

    seen = []
    monkeypatch.setattr(qaoa_module, "solve_qaoa", _fake_solver(seen))
    partial = tmp_path / "_partial.csv"

    # Ngân sách đã hết ngay từ đầu: không bài nào được bắt đầu.
    assert sb.run_qaoa(_pool_of(12), [8], str(partial), simulator="diag", n_seeds=3, time_budget_s=-1.0) == []
    assert seen == [] and not partial.exists()

    rows = sb.run_qaoa(_pool_of(12), [8], str(partial), simulator="diag", n_seeds=3,
                       time_budget_s=3600.0, resume=True)
    assert [s for s, _ in seen] == [0, 1, 2] and len(rows) == 3 * len(sb.METHODS)


def test_run_qaoa_pool_mode_selects_candidate_source(tmp_path, monkeypatch):
    import pytest

    from revenue_audit.benchmark import sampling_bench as sb
    from revenue_audit.sampling import qaoa as qaoa_module

    seen = []
    monkeypatch.setattr(qaoa_module, "solve_qaoa", _fake_solver(seen))
    monkeypatch.setattr(sb, "TOP_POOL", 8)
    pool = _pool_of(12)  # rủi ro tăng dần theo chỉ số: 8 ứng viên rủi ro cao nhất là T4..T11
    top_ids = {f"T{i}" for i in range(4, 12)}

    sb.run_qaoa(pool, [8], str(tmp_path / "_top.csv"), simulator="diag", n_seeds=1, pool_mode="top")
    sb.run_qaoa(pool, [8], str(tmp_path / "_all.csv"), simulator="diag", n_seeds=1, pool_mode="all")
    assert seen[0][1] == top_ids
    assert seen[1][1] != top_ids and seen[1][1] <= set(pool["candidate_id"])

    with pytest.raises(ValueError):
        sb.run_qaoa(pool, [8], str(tmp_path / "_x.csv"), simulator="diag", n_seeds=1, pool_mode="khac")


def test_check_config_blocks_resume_with_different_settings(tmp_path):
    import json

    import pytest

    from revenue_audit.benchmark import sampling_bench as sb

    path = tmp_path / "_run.config.json"
    config = {"simulator": "diag", "penalty": 1.0, "pool": "top"}
    sb._check_config(path, config, resume=True)  # chưa có file: ghi mới
    assert json.loads(path.read_text(encoding="utf-8")) == config
    sb._check_config(path, config, resume=True)  # cùng cấu hình: cho qua
    with pytest.raises(SystemExit):
        sb._check_config(path, {**config, "penalty": 2.0}, resume=True)
    sb._check_config(path, {**config, "penalty": 2.0}, resume=False)  # chạy mới: ghi đè
    assert json.loads(path.read_text(encoding="utf-8"))["penalty"] == 2.0


def test_run_qaoa_resume_without_partial_file_starts_fresh(tmp_path):
    from revenue_audit.benchmark import sampling_bench as sb

    assert sb._load_partial(str(tmp_path / "khong_co.csv"), "diag") == ([], set())


def test_summarize_keeps_simulators_apart_and_reads_old_files(tmp_path):
    p = SamplingProblem.from_frame(_pool(_report(), _gt()), k=2, m=3)
    rows = []
    for sim, qubits in (("aer", 4), ("diag", 6)):
        res = make_result(p, "qaoa", [0, 2], info={"n_qubits": qubits, "simulator": sim})
        rows.append(_row("qaoa", 3, 2, 3, 0, p, "qaoa", res, "", 1.3))
    new = tmp_path / "new.csv"
    pd.DataFrame(rows).to_csv(new, index=False)
    out = summarize([new])
    assert sorted(out["simulator"]) == ["aer", "diag"]
    assert out.set_index("simulator").loc["diag", "qubits"] == "6-6"

    # File sinh trước khi có cột simulator / n_qubits vẫn tóm tắt được.
    old = tmp_path / "old.csv"
    new_cols = ["simulator", "n_qubits", "violations", "selection", "feasible_shot_fraction",
                "minqubo_feasible", "minqubo_gap", "qaoa_params"]
    pd.DataFrame(rows).drop(columns=new_cols).to_csv(old, index=False)
    out_old = summarize([old])
    assert len(out_old) == 1 and out_old.loc[0, "runs"] == 2 and out_old.loc[0, "qubits"] == ""
    assert np.isnan(out_old.loc[0, "minqubo_feasibility"])


def test_row_and_summary_keep_the_min_qubo_outcome_for_comparison(tmp_path):
    import json

    p = SamplingProblem.from_frame(_pool(_report(), _gt()), k=2, m=3)
    # Lần chạy 0: nghiệm được chọn khả thi (T1 + T3, mục tiêu 1.3); cách "giá trị QUBO thấp nhất"
    # trên cùng lần chạy cũng khả thi nhưng kém hơn (mục tiêu 1.0). ILP = 1.3.
    both = make_result(p, "qaoa", [0, 2], info={
        "n_qubits": 5, "simulator": "diag", "selection": "feasible_first",
        "feasible_shot_fraction": 0.25, "min_qubo_feasible": True, "min_qubo_objective": 1.0,
        "optimal_point": [0.1, -0.2]})
    # Lần chạy 1: cách "giá trị QUBO thấp nhất" cho nghiệm vi phạm ràng buộc.
    only_new = make_result(p, "qaoa", [0, 2], info={
        "n_qubits": 5, "simulator": "diag", "selection": "feasible_first",
        "feasible_shot_fraction": 0.01, "min_qubo_feasible": False, "min_qubo_objective": 2.0})
    rows = [_row("qaoa", 3, 2, 3, 0, p, "qaoa", both, "", 1.3),
            _row("qaoa", 3, 2, 3, 1, p, "qaoa", only_new, "", 1.3)]
    assert rows[0]["optimality_gap"] == 0.0
    assert abs(rows[0]["minqubo_gap"] - 0.3 / 1.3) < 1e-12
    assert json.loads(rows[0]["qaoa_params"]) == [0.1, -0.2] and rows[1]["qaoa_params"] == ""
    assert rows[1]["minqubo_feasible"] is False and np.isnan(rows[1]["minqubo_gap"])

    path = tmp_path / "s.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    out = summarize([path])
    assert out.loc[0, "feasibility"] == 1.0
    assert out.loc[0, "minqubo_feasibility"] == 0.5
    assert out.loc[0, "minqubo_gap"] == "0.2308"

    classical = _row("qaoa", 3, 2, 3, 0, p, "top_risk", top_risk(p), "", 1.3)
    assert classical["selection"] == "" and np.isnan(classical["minqubo_feasible"])
