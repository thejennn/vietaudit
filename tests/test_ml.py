"""Test đặc trưng ML và các hàm chỉ số của thí nghiệm EXP-ML trên dữ liệu nhỏ tự dựng."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revenue_audit.benchmark.ml_eval import best_f1_threshold, prf, ranking_metrics  # noqa: E402
from revenue_audit.ml import features as features_module  # noqa: E402
from revenue_audit.ml.features import ML_FEATURES, build_ml_features  # noqa: E402


def _frames():
    txn = pd.DataFrame({
        "txn_id": ["T1", "T2", "T3", "T4", "T5"],
        "invoice_no": ["INV1", "INV2", "INV3", "INV4", "INV5"],
        "customer_id": ["7", "7", "7", "8", "8"],
        "invoice_date": ["2015-12-28", "2015-03-02", "2015-03-02", "2015-05-10", "2015-05-10"],
        "delivery_date": ["2016-01-02", "2015-03-03", None, "2015-05-11", "2015-05-11"],
        "posting_date": ["2015-12-28", "2015-03-02", "2015-03-02", "2015-05-08", "2015-05-10"],
        "delivery_id": ["D1", "D2", None, "D4", "D5"],
        "amount_vnd": ["1000", "3000", "5000", "2000", "2000"],
        "match_confidence": ["1.0", "1.0", "1.0", "0.5", "1.0"],
    })
    dn = pd.DataFrame({"delivery_id": ["D1", "D2", "D4", "D5"], "confirmed": ["True", "True", "False", "True"]})
    led = pd.DataFrame({
        "entry_id": ["E1", "E2", "E3", "E4", "E4D", "E5", "X9"],
        "account": ["511", "511", "511", "511", "511", "511", "131"],
        "invoice_no": ["INV1", "INV2", "INV3", "INV4", "INV4", "INV5", "INV5"],
    })
    return txn, dn, led


def test_features_have_fixed_columns_and_no_missing_values():
    f = build_ml_features(*_frames())
    assert list(f.columns) == ["txn_id"] + ML_FEATURES
    assert list(f["txn_id"]) == ["T1", "T2", "T3", "T4", "T5"]
    assert not f[ML_FEATURES].isna().any().any()


def test_feature_values_on_hand_built_transactions():
    f = build_ml_features(*_frames()).set_index("txn_id")
    # T1: hóa đơn 28/12, giao 02/01 năm sau, ghi sổ 28/12.
    assert f.at["T1", "days_invoice_to_delivery"] == 5 and f.at["T1", "year_end_window"] == 1.0
    assert f.at["T1", "days_posting_to_delivery"] == 5 and f.at["T1", "days_invoice_to_posting"] == 0
    assert f.at["T2", "year_end_window"] == 0.0
    # T3: không có phiếu giao.
    assert f.at["T3", "delivery_missing"] == 1.0 and f.at["T3", "delivery_confirmed"] == 0.0
    assert f.at["T3", "days_invoice_to_delivery"] == 0
    # T4: phiếu giao chưa xác nhận, bút toán 511 ghi trùng, ghi sổ trước ngày giao 3 ngày.
    assert f.at["T4", "delivery_confirmed"] == 0.0 and f.at["T4", "delivery_missing"] == 0.0
    assert f.at["T4", "n_ledger_entries"] == 2 and f.at["T4", "days_posting_to_delivery"] == 3
    assert f.at["T4", "match_confidence"] == 0.5
    # T5: bút toán tài khoản 131 không được đếm.
    assert f.at["T5", "n_ledger_entries"] == 1
    # T4 và T5: cùng khách, cùng số tiền, cùng ngày, khác số hóa đơn.
    assert f.at["T4", "n_same_customer_amount_date"] == 2 and f.at["T1", "n_same_customer_amount_date"] == 1
    # Khách 7 có 3 giao dịch 1000, 3000, 5000: z-score là -1, 0, +1.
    assert f.at["T1", "customer_txn_count"] == 3
    np.testing.assert_allclose(f.loc[["T1", "T2", "T3"], "amount_z_customer"], [-1.0, 0.0, 1.0])
    assert f.at["T4", "amount_z_customer"] == 0.0  # hai giao dịch bằng nhau: độ lệch chuẩn 0


def test_feature_module_does_not_touch_labels_or_rules():
    source = Path(features_module.__file__).read_text(encoding="utf-8")
    code = "\n".join(line for line in source.splitlines() if not line.lstrip().startswith(("#", '"""')))
    for token in ("ground_truth", "is_error", "error_code", "rules.engine", "run_rules"):
        assert token not in code


def test_ranking_metrics_on_hand_example():
    y = np.array([1, 0, 1, 0, 0, 1])
    score = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.05])
    m = ranking_metrics(y, score, k=3)
    assert m["n"] == 6 and m["errors"] == 3 and m["k"] == 3
    assert m["precision_at_k"] == pytest.approx(2 / 3) and m["recall_at_k"] == pytest.approx(2 / 3)
    assert m["auc"] == pytest.approx(5 / 9)
    # K lớn hơn cỡ tập thì lấy cả tập.
    assert ranking_metrics(y, score, k=100)["k"] == 6
    # Tập chỉ có một lớp: không tính AUROC.
    assert "auc" not in ranking_metrics(np.zeros(4, dtype=int), np.arange(4.0))


def test_prf_and_threshold_selection():
    y = np.array([1, 1, 0, 0, 1])
    r = prf(y, np.array([1, 0, 1, 0, 0]))
    assert r["precision"] == 0.5 and r["recall"] == pytest.approx(1 / 3) and r["flagged"] == 2
    none = prf(y, np.zeros(5))
    assert np.isnan(none["precision"]) and none["recall"] == 0.0 and none["f1"] == 0.0

    score = np.array([0.9, 0.6, 0.5, 0.1, 0.4])
    # Ngưỡng 0.4 bắt cả 3 lỗi với 1 cảnh báo sai (F1 = 0.857), tốt hơn ngưỡng 0.6 (F1 = 0.8).
    assert best_f1_threshold(y, score) == 0.4
    # Điểm nhị phân (cờ rule): ngưỡng là 1.
    assert best_f1_threshold(np.array([1, 0, 1]), np.array([1.0, 0.0, 1.0])) == 1.0
