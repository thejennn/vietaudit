"""Rule engine phát hiện ba nhóm ngoại lệ MVP: REV-EXI-01, REV-CUT-01, REV-DUP-01.

Đầu vào: các bảng đã ghép/nguồn (transactions, delivery_notes, ledger_entries).
KHÔNG đọc nhãn lỗi. Việc chấm điểm nằm ở revenue_audit/benchmark/rules_eval.py.

Mỗi tín hiệu là một cột bool theo txn_id. scoring/risk.py tổng hợp các tín hiệu này.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATE_FMT = "%Y-%m-%d"  # schema: ngày ISO
CUT_LAG_DAYS = 30  # lệch invoice vs delivery lớn hơn ngưỡng này là bất thường
# Bút toán 511 ghi trước ngày giao tối đa 1 ngày là bình thường (bench v2: 3.700/3.700 dòng sạch
# đều lệch đúng 1 ngày). Quá ngưỡng này thì coi là ghi nhận doanh thu trước khi giao hàng.
POST_TOLERANCE_DAYS = 1

# Tín hiệu -> mã lỗi cha (Master Doc mục 8.3)
SIGNAL_CATALOG: dict[str, str] = {
    "exi_no_delivery_note": "REV-EXI-01",
    "exi_unconfirmed_delivery": "REV-EXI-01",
    "cut_cross_year": "REV-CUT-01",
    "cut_lag_over_30d": "REV-CUT-01",
    "cut_posted_before_delivery": "REV-CUT-01",
    "dup_invoice_no": "REV-DUP-01",
    "dup_ledger_entry": "REV-DUP-01",
    "dup_customer_amount_date": "REV-DUP-01",
}


def _bool(s: pd.Series) -> pd.Series:
    """Chuẩn hóa cột bool đọc từ CSV ('True'/'False'/bool) thành bool thật."""
    return s.astype(str).str.strip().str.lower().isin({"true", "1"})


def rule_exi(txn: pd.DataFrame, delivery_notes: pd.DataFrame) -> pd.DataFrame:
    """Thiếu chứng từ giao hàng: không có phiếu giao, hoặc phiếu chưa xác nhận."""
    out = pd.DataFrame({"txn_id": txn["txn_id"]})
    out["exi_no_delivery_note"] = txn["delivery_id"].isna().to_numpy()

    dn = delivery_notes[["delivery_id", "confirmed"]].copy()
    dn["confirmed"] = _bool(dn["confirmed"])
    merged = txn[["delivery_id"]].merge(dn, on="delivery_id", how="left")
    has_dlv = txn["delivery_id"].notna().to_numpy()
    out["exi_unconfirmed_delivery"] = has_dlv & merged["confirmed"].eq(False).to_numpy()
    return out


def rule_cut(txn: pd.DataFrame) -> pd.DataFrame:
    """Ghi nhận doanh thu sai kỳ: lệch năm, lệch ngày giao quá ngưỡng, bút toán trước giao hàng."""
    inv = pd.to_datetime(txn["invoice_date"], format=DATE_FMT, errors="coerce")
    dlv = pd.to_datetime(txn["delivery_date"], format=DATE_FMT, errors="coerce")
    post = pd.to_datetime(txn["posting_date"], format=DATE_FMT, errors="coerce")
    has_dlv = dlv.notna().to_numpy()

    out = pd.DataFrame({"txn_id": txn["txn_id"]})
    out["cut_cross_year"] = has_dlv & (inv.dt.year != dlv.dt.year).to_numpy()
    out["cut_lag_over_30d"] = has_dlv & ((inv - dlv).abs().dt.days > CUT_LAG_DAYS).to_numpy()
    gap_days = (dlv - post).dt.days
    out["cut_posted_before_delivery"] = (has_dlv & post.notna().to_numpy()
                                         & (gap_days > POST_TOLERANCE_DAYS).to_numpy())
    return out


def rule_dup(txn: pd.DataFrame, ledger: pd.DataFrame) -> pd.DataFrame:
    """Trùng chứng từ: số hóa đơn trùng, bút toán 511 ghi trùng, trùng khách + tiền + ngày."""
    out = pd.DataFrame({"txn_id": txn["txn_id"]})

    inv_counts = txn["invoice_no"].value_counts()
    out["dup_invoice_no"] = txn["invoice_no"].map(inv_counts).gt(1).to_numpy()

    l511 = ledger[ledger["account"].astype(str) == "511"]
    ent_counts = l511.groupby("invoice_no")["entry_id"].nunique()
    out["dup_ledger_entry"] = txn["invoice_no"].map(ent_counts).fillna(0).gt(1).to_numpy()

    key = ["customer_id", "amount_vnd", "invoice_date"]
    distinct_inv = txn.groupby(key)["invoice_no"].transform("nunique")
    out["dup_customer_amount_date"] = distinct_inv.gt(1).to_numpy()
    return out


def run_rules(
    transactions: pd.DataFrame,
    delivery_notes: pd.DataFrame,
    ledger_entries: pd.DataFrame,
) -> pd.DataFrame:
    """Chạy toàn bộ rule, trả về một dòng cho mỗi txn_id, mỗi cột là một tín hiệu (bool)."""
    txn = transactions.reset_index(drop=True)
    flags = rule_exi(txn, delivery_notes)
    flags = flags.merge(rule_cut(txn), on="txn_id", how="left", validate="one_to_one")
    flags = flags.merge(rule_dup(txn, ledger_entries), on="txn_id", how="left", validate="one_to_one")
    for col in SIGNAL_CATALOG:
        flags[col] = flags[col].fillna(False).astype(bool)
    return flags


def load_and_run(bench_dir: Path) -> pd.DataFrame:
    """Đọc các CSV của một bộ (vd. data/bench_v2) và chạy rule. Không đọc ground truth."""
    bench_dir = Path(bench_dir)
    transactions = pd.read_csv(bench_dir / "transactions.csv", dtype=str)
    transactions["amount_vnd"] = transactions["amount_vnd"].astype(float)
    delivery_notes = pd.read_csv(bench_dir / "delivery_notes.csv", dtype=str)
    ledger = pd.read_csv(bench_dir / "ledger_entries.csv", dtype=str)
    return run_rules(transactions, delivery_notes, ledger)
