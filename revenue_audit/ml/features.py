"""Đặc trưng thô cho mô hình học máy phát hiện giao dịch bất thường (EXP-ML).

Module này KHÔNG đọc nhãn lỗi và KHÔNG dùng kết quả của rule engine: chỉ các đại lượng tính trực
tiếp từ bảng giao dịch đã ghép, phiếu giao và sổ cái. Nhờ vậy "chỉ ML" so được với "chỉ rule".

Các phép đếm (số bút toán của một hóa đơn, số hóa đơn trùng khóa) tính trên toàn bộ bảng đầu vào;
chúng không cần nhãn nên không làm lộ nhãn giữa các tập.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DATE_FMT = "%Y-%m-%d"
ML_FEATURES = [
    "log_amount", "amount_z_customer", "customer_txn_count",
    "invoice_month", "invoice_day", "year_end_window",
    "days_invoice_to_delivery", "abs_days_invoice_delivery", "delivery_missing", "delivery_confirmed",
    "days_posting_to_delivery", "days_invoice_to_posting", "posting_missing",
    "n_ledger_entries", "n_same_invoice_no", "n_same_customer_amount_date",
    "match_confidence",
]


def _bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin({"true", "1"})


def build_ml_features(transactions: pd.DataFrame, delivery_notes: pd.DataFrame,
                      ledger_entries: pd.DataFrame) -> pd.DataFrame:
    """Một dòng cho mỗi txn_id với các cột ML_FEATURES. Khoảng cách ngày bị thiếu được điền 0;
    cờ delivery_missing / posting_missing cho biết chỗ thiếu."""
    txn = transactions.reset_index(drop=True)
    amount = txn["amount_vnd"].astype(float)
    inv = pd.to_datetime(txn["invoice_date"], format=DATE_FMT, errors="coerce")
    dlv = pd.to_datetime(txn["delivery_date"], format=DATE_FMT, errors="coerce")
    post = pd.to_datetime(txn["posting_date"], format=DATE_FMT, errors="coerce")
    customer = txn["customer_id"].astype(str)

    f = pd.DataFrame({"txn_id": txn["txn_id"].to_numpy()})
    f["log_amount"] = np.log1p(amount.clip(lower=0)).to_numpy()
    by_cust = amount.groupby(customer)
    std = by_cust.transform("std").fillna(0.0)
    f["amount_z_customer"] = np.where(std > 0, (amount - by_cust.transform("mean")) / std.where(std > 0, 1.0), 0.0)
    f["customer_txn_count"] = by_cust.transform("size").to_numpy()

    f["invoice_month"] = inv.dt.month.fillna(0).to_numpy()
    f["invoice_day"] = inv.dt.day.fillna(0).to_numpy()
    year_end_invoice = (inv.dt.month == 12) & (inv.dt.day >= 20)
    early_next_delivery = (dlv.dt.month == 1) & (dlv.dt.day <= 10)
    f["year_end_window"] = (year_end_invoice | early_next_delivery).astype(float).to_numpy()

    inv_to_dlv = (dlv - inv).dt.days
    f["days_invoice_to_delivery"] = inv_to_dlv.fillna(0).to_numpy()
    f["abs_days_invoice_delivery"] = inv_to_dlv.abs().fillna(0).to_numpy()
    f["delivery_missing"] = dlv.isna().astype(float).to_numpy()
    dn = delivery_notes[["delivery_id", "confirmed"]].copy()
    dn["confirmed"] = _bool(dn["confirmed"])
    confirmed = txn[["delivery_id"]].merge(dn, on="delivery_id", how="left")["confirmed"]
    f["delivery_confirmed"] = confirmed.eq(True).astype(float).to_numpy()

    f["days_posting_to_delivery"] = (dlv - post).dt.days.fillna(0).to_numpy()
    f["days_invoice_to_posting"] = (post - inv).dt.days.fillna(0).to_numpy()
    f["posting_missing"] = post.isna().astype(float).to_numpy()

    l511 = ledger_entries[ledger_entries["account"].astype(str) == "511"]
    per_invoice = l511.groupby(l511["invoice_no"].astype(str))["entry_id"].nunique()
    invoice_no = txn["invoice_no"].astype(str)
    f["n_ledger_entries"] = invoice_no.map(per_invoice).fillna(0).to_numpy()
    f["n_same_invoice_no"] = invoice_no.map(invoice_no.value_counts()).to_numpy()
    key = pd.DataFrame({"c": customer, "a": amount, "d": txn["invoice_date"].astype(str), "i": invoice_no})
    f["n_same_customer_amount_date"] = key.groupby(["c", "a", "d"])["i"].transform("nunique").to_numpy()

    f["match_confidence"] = pd.to_numeric(txn["match_confidence"], errors="coerce").fillna(0.0).to_numpy()
    return f[["txn_id"] + ML_FEATURES]
