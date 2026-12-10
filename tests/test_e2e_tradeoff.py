"""Test helper của bài trọn luồng (ML -> chọn mẫu). Không chạy QAOA, không đọc bench."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revenue_audit.benchmark.e2e_tradeoff import (  # noqa: E402
    _row, build_problem, run_selectors, summarize, to_rank)


def _sub(n=12):
    rng = np.random.default_rng(0)
    y = np.array([1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0][:n])
    return pd.DataFrame({
        "txn_id": [f"T{i}" for i in range(n)],
        "customer_id": [str(i % 4) for i in range(n)],
        "month": ["2015-01", "2015-02"] * (n // 2),
        "amount_vnd": rng.integers(1, 100, n).astype(float) * 1e6,
        "y": y,
        "error_code": np.where(y == 1, "REV-CUT-01", None),
    })


def test_rank_is_in_unit_interval_and_keeps_order():
    r = to_rank(np.array([0.2, 5.0, 5.0, -1.0]))
    assert ((r > 0) & (r <= 1)).all()
    assert r[1] == r[2] > r[0] > r[3]


def test_build_problem_keeps_top_n_and_labels_only_errors():
    sub = _sub()
    score = sub["y"].to_numpy() + np.linspace(0, 0.1, len(sub))
    p = build_problem(sub, to_rank(score), n=6, k=3)
    assert p.n == 6 and p.k == 3 and p.m == 2
    assert sum(e is not None for e in p.error_code) == 4  # 4 lỗi đều nằm trong top-6
    assert np.all(np.diff(p.risk) <= 0)


def test_selectors_and_rows_count_errors_against_k():
    sub = _sub()
    p = build_problem(sub, to_rank(sub["y"].to_numpy() + 0.01 * np.arange(len(sub))), n=None, k=4)
    results = run_selectors(p, seed=0, with_qaoa=False)
    assert set(results) == {"ml_topk", "greedy", "random", "mus", "ilp"}
    ilp_obj = results["ilp"][0].objective
    row = _row({"seed": 0, "scorer": "oracle", "pool": "all", "selector": "ilp", "K": 4},
               p, total_errors=4, res=results["ilp"][0], note="", ilp_obj=ilp_obj)
    assert row["feasible"] and row["optimality_gap"] == 0
    assert row["sample_size"] == 4
    assert row["precision"] == row["errors_in_sample"] / 4
    assert row["recall"] == row["errors_in_sample"] / 4


def test_summarize_separates_scorer_and_selector_effects():
    rows = []
    for seed in (0, 1):
        for scorer, prec in (("rule", 0.5), ("lgbm_raw", 1.0)):
            for selector in ("greedy", "ilp"):
                rows.append({"seed": seed, "scorer": scorer, "selector": selector, "pool": 8, "status": "ok",
                             "feasible": True, "precision": prec, "recall": prec, "optimality_gap": 0.0,
                             "runtime_s": 0.01, "n_qubits": np.nan, "scoring_s": 1.0})
    s = summarize(pd.DataFrame(rows))
    eff = s["effects"][0]
    assert round(eff["scorer_effect_pp"], 6) == 50.0
    assert eff["selector_effect_pp"] == 0.0
