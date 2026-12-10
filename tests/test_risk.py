"""Test Risk Score: điểm, lý do, thủ tục và báo cáo chứng từ (Master Doc 5.5, mục 9)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revenue_audit.scoring.risk import (  # noqa: E402
    FEATURES,
    MODEL_VERSION,
    RULE_VERSION,
    build_report,
    explain,
    load_weights,
    score,
)

WEIGHTS = {
    "model_version": MODEL_VERSION,
    "intercept": -5.0,
    "weights": {"rule_exi": 6.0, "rule_cut": 6.0, "rule_dup": 6.0, "materiality": 0.2,
                "evidence_gap": 3.0, "timing": 0.8, "anomaly": 1.2},
}


def _row(**kw) -> pd.Series:
    base = {k: 0.0 for k in FEATURES}
    base.update(kw)
    return pd.Series(base)


def test_score_is_0_to_100_and_monotonic_in_rule_signal():
    clean = score(pd.DataFrame([_row()]), WEIGHTS).iloc[0]
    flagged = score(pd.DataFrame([_row(rule_exi=1.0)]), WEIGHTS).iloc[0]
    assert 0 <= clean <= 100 and 0 <= flagged <= 100
    assert flagged > clean


def test_explain_lists_reasons_and_procedure_for_flagged_row():
    reasons, procs = explain(_row(rule_exi=1.0, evidence_gap=0.5, anomaly=0.99))
    assert any("chứng từ giao hàng" in r for r in reasons)
    assert any("chưa đầy đủ" in r for r in reasons)
    assert any("Bất thường" in r for r in reasons)
    assert any("phiếu giao" in p.lower() for p in procs)


def test_explain_ignores_mid_range_continuous_signals():
    # Xếp hạng 0.5 không đủ để nêu lý do: tránh nhiễu cho nửa số giao dịch.
    reasons, procs = explain(_row(materiality=0.5, anomaly=0.5))
    assert reasons == []
    assert procs and procs[0].startswith("Không có cờ rule")


def test_build_report_sorted_with_evidence_and_versions():
    txn = pd.DataFrame([
        {"txn_id": "T1", "invoice_no": "I1", "delivery_id": None, "entry_id": "E1", "customer_id": "C1",
         "amount_vnd": "500", "invoice_date": "2015-06-05", "delivery_date": None,
         "posting_date": "2015-06-05", "needs_review": "False", "match_method": "exact"},
        {"txn_id": "T2", "invoice_no": "I2", "delivery_id": "D2", "entry_id": "E2", "customer_id": "C2",
         "amount_vnd": "900", "invoice_date": "2015-06-05", "delivery_date": "2015-06-06",
         "posting_date": "2015-06-05", "needs_review": "False", "match_method": "exact"},
    ])
    dn = pd.DataFrame({"delivery_id": ["D2"], "confirmed": ["True"]})
    led = pd.DataFrame({"entry_id": ["E1", "E2"], "account": ["511", "511"], "invoice_no": ["I1", "I2"]})
    rep = build_report(txn, dn, led, WEIGHTS)

    assert list(rep["risk_score"]) == sorted(rep["risk_score"], reverse=True)
    assert rep.loc[rep["txn_id"] == "T1", "rule_exi"].item() == 1.0
    assert set(["invoice_no", "delivery_id", "entry_id", "reasons", "procedure",
                "rule_version", "model_version"]).issubset(rep.columns)
    assert (rep["rule_version"] == RULE_VERSION).all()
    assert (rep["model_version"] == MODEL_VERSION).all()


def test_load_weights_rejects_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_weights(tmp_path / "none.json")


def test_load_weights_rejects_incomplete_weights(tmp_path):
    import json

    p = tmp_path / "w.json"
    p.write_text(json.dumps({"intercept": 0.0, "weights": {"rule_exi": 1.0}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_weights(p)


def test_shipped_weights_cover_all_features():
    w = load_weights()
    assert set(w["weights"]) == set(FEATURES)
