"""Risk scoring: tổ hợp có trọng số của các tín hiệu đã chuẩn hóa (Master Doc mục 5.5).

Các nhóm tín hiệu, mỗi nhóm chuẩn hóa về [0, 1]:
- Rule violation: ba cờ theo họ lỗi (rule_exi, rule_cut, rule_dup) từ rules/engine.py.
- Materiality: thứ hạng phần trăm của số tiền trong bộ.
- Evidence gap: tỷ lệ chứng từ thiếu/chưa đủ (không có phiếu giao, chưa xác nhận,
  không có bút toán, ghép chưa chắc chắn). Completeness = 1 - gap.
- Timing: giao dịch rơi vào cửa sổ cut-off cuối năm.
- Anomaly: Isolation Forest không nhãn trên ba đặc trưng số, chuẩn hóa thứ hạng.

Điểm = sigmoid(intercept + Σ w_i · x_i) × 100. Trọng số lưu trong scoring/weights.json,
được học bởi revenue_audit/benchmark/calibrate_risk.py trên tập train (không đặt cứng).
Module này KHÔNG đọc nhãn lỗi.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from revenue_audit.rules.engine import run_rules

RULE_VERSION = "rules-v1.0"
MODEL_VERSION = "risk-v1.0"
FEATURES = ["rule_exi", "rule_cut", "rule_dup", "materiality", "evidence_gap", "timing", "anomaly"]
WEIGHTS_PATH = Path(__file__).resolve().parent / "weights.json"

PROCEDURE = {
    "rule_exi": "Kiểm tra phiếu giao hàng: có tồn tại không, đã xác nhận chưa, và ngày chuyển giao quyền kiểm soát.",
    "rule_cut": "Đối chiếu ngày hóa đơn, ngày giao hàng và ngày ghi sổ để xác định kỳ ghi nhận doanh thu đúng.",
    "rule_dup": "Kiểm tra trùng: so sánh số hóa đơn, bút toán 511 và khách hàng/số tiền/ngày.",
}
REASON = {
    "rule_exi": "Thiếu hoặc chưa xác nhận chứng từ giao hàng",
    "rule_cut": "Có dấu hiệu ghi nhận doanh thu sai kỳ",
    "rule_dup": "Có dấu hiệu chứng từ/bút toán trùng",
    "materiality": "Giá trị giao dịch lớn trong bộ",
    "evidence_gap": "Chứng từ chưa đầy đủ hoặc ghép chưa chắc chắn",
    "timing": "Giao dịch rơi vào cửa sổ cut-off cuối năm",
    "anomaly": "Bất thường theo đặc trưng số (không nhãn)",
}
# Ngưỡng nêu lý do theo từng tín hiệu. Tín hiệu liên tục (xếp hạng) chỉ nêu khi thật cao,
# để dashboard không hiện "bất thường" cho nửa số giao dịch.
REASON_THRESHOLD = {
    "rule_exi": 0.5, "rule_cut": 0.5, "rule_dup": 0.5,
    "materiality": 0.9, "evidence_gap": 0.01, "timing": 0.5, "anomaly": 0.95,
}


def _bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin({"true", "1"})


def build_features(
    transactions: pd.DataFrame,
    delivery_notes: pd.DataFrame,
    ledger_entries: pd.DataFrame,
    seed: int = 42,
) -> pd.DataFrame:
    """Tính 7 tín hiệu cho từng txn_id. Không đọc nhãn lỗi."""
    txn = transactions.reset_index(drop=True).copy()
    txn["amount_vnd"] = txn["amount_vnd"].astype(float)
    flags = run_rules(txn, delivery_notes, ledger_entries).set_index("txn_id")
    f = pd.DataFrame(index=txn["txn_id"].to_numpy())

    f["rule_exi"] = flags[["exi_no_delivery_note", "exi_unconfirmed_delivery"]].any(axis=1).astype(float).to_numpy()
    f["rule_cut"] = flags[["cut_cross_year", "cut_lag_over_30d", "cut_posted_before_delivery"]].any(axis=1).astype(float).to_numpy()
    f["rule_dup"] = flags[["dup_invoice_no", "dup_ledger_entry", "dup_customer_amount_date"]].any(axis=1).astype(float).to_numpy()

    f["materiality"] = txn["amount_vnd"].rank(pct=True).to_numpy()

    dn = delivery_notes[["delivery_id", "confirmed"]].copy()
    dn["confirmed"] = _bool(dn["confirmed"])
    conf = txn[["delivery_id"]].merge(dn, on="delivery_id", how="left")["confirmed"]
    gap_parts = np.vstack([
        txn["delivery_id"].isna().to_numpy(),
        txn["delivery_id"].notna().to_numpy() & conf.eq(False).to_numpy(),
        txn["entry_id"].isna().to_numpy(),
        _bool(txn["needs_review"]).to_numpy(),
    ]).astype(float)
    f["evidence_gap"] = gap_parts.mean(axis=0)

    inv = pd.to_datetime(txn["invoice_date"], format="%Y-%m-%d", errors="coerce")
    dlv = pd.to_datetime(txn["delivery_date"], format="%Y-%m-%d", errors="coerce")
    post = pd.to_datetime(txn["posting_date"], format="%Y-%m-%d", errors="coerce")
    year_end_inv = (inv.dt.month == 12) & (inv.dt.day >= 20)
    early_next_del = (dlv.dt.month == 1) & (dlv.dt.day <= 10)
    f["timing"] = (year_end_inv | early_next_del).astype(float).to_numpy()

    x = np.column_stack([
        np.log1p(txn["amount_vnd"].clip(lower=0)),
        (inv - dlv).abs().dt.days.fillna(0).to_numpy(),
        (dlv - post).dt.days.fillna(0).to_numpy(),
    ])
    iso = IsolationForest(n_estimators=200, random_state=seed).fit(x)
    raw = -iso.score_samples(x)  # cao hơn = bất thường hơn
    f["anomaly"] = pd.Series(raw, index=f.index).rank(pct=True).to_numpy()
    return f.reset_index(names="txn_id")


def load_weights(path: Path = WEIGHTS_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Chưa có trọng số {path}. Chạy revenue_audit.benchmark.calibrate_risk trước.")
    w = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in FEATURES if k not in w["weights"]]
    if missing:
        raise ValueError(f"weights.json thiếu tín hiệu: {missing}")
    return w


def score(features: pd.DataFrame, weights: dict) -> pd.Series:
    """Điểm rủi ro 0–100 cho từng dòng."""
    z = np.full(len(features), float(weights["intercept"]))
    for k in FEATURES:
        z += features[k].to_numpy() * float(weights["weights"][k])
    return pd.Series(100.0 / (1.0 + np.exp(-z)), index=features.index)


def explain(row: pd.Series) -> tuple[list[str], list[str]]:
    """Lý do (tín hiệu nổi bật) và thủ tục kiểm toán khuyến nghị."""
    reasons, procs = [], []
    for k in FEATURES:
        if row[k] >= REASON_THRESHOLD[k]:
            reasons.append(REASON[k])
            if k in PROCEDURE:
                procs.append(PROCEDURE[k])
    if not procs:
        procs.append("Không có cờ rule; lấy mẫu theo điểm rủi ro nếu cần.")
    return reasons, procs


def build_report(
    transactions: pd.DataFrame,
    delivery_notes: pd.DataFrame,
    ledger_entries: pd.DataFrame,
    weights: dict,
) -> pd.DataFrame:
    """Bảng đầu ra: điểm, lý do, thủ tục và chứng từ (audit evidence) cho từng giao dịch."""
    feats = build_features(transactions, delivery_notes, ledger_entries)
    feats["risk_score"] = score(feats, weights).round(1).to_numpy()
    ex = feats.apply(lambda r: explain(r), axis=1)
    feats["reasons"] = ex.map(lambda t: "; ".join(t[0]))
    feats["procedure"] = ex.map(lambda t: " | ".join(t[1]))

    evidence = transactions[["txn_id", "invoice_no", "delivery_id", "entry_id", "customer_id", "amount_vnd",
                             "invoice_date", "delivery_date", "posting_date"]]
    out = evidence.merge(feats[["txn_id", "risk_score", "reasons", "procedure"] + FEATURES],
                         on="txn_id", how="left", validate="one_to_one")
    out["rule_version"] = RULE_VERSION
    out["model_version"] = weights.get("model_version", MODEL_VERSION)
    return out.sort_values("risk_score", ascending=False).reset_index(drop=True)


def load_and_build(bench_dir: Path, weights: dict | None = None) -> pd.DataFrame:
    bench_dir = Path(bench_dir)
    t = pd.read_csv(bench_dir / "transactions.csv", dtype=str)
    t["amount_vnd"] = t["amount_vnd"].astype(float)
    dn = pd.read_csv(bench_dir / "delivery_notes.csv", dtype=str)
    led = pd.read_csv(bench_dir / "ledger_entries.csv", dtype=str)
    return build_report(t, dn, led, weights or load_weights())
