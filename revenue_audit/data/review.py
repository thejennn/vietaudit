"""Hàng đợi xem xét và kiểm tra chất lượng dữ liệu cho dữ liệu thật (không có ground truth).

- build_review_queue: mỗi giao dịch cần người xem có một lý do (reason_code) và
  ứng viên gần nhất trên sổ 511 (nếu có), kèm lệch ngày và lệch tiền.
- customer_name_check: cặp tên khách hàng gần giống nhau (có thể là cùng một khách
  viết khác nhau), để kiểm tra trước khi ghép theo tên.

Đây là công cụ hỗ trợ xem xét, không phải kết luận về sai sót.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from rapidfuzz import fuzz

from revenue_audit.data.real_adapter import RETAIL_NAME

AMOUNT_TOL = 0.01

REASONS = {
    "CHUNG_TU_DIEU_CHINH_AM": "Hóa đơn số âm (chứng từ điều chỉnh), không có bút toán 511 âm tương ứng",
    "HOA_DON_0D": "Hóa đơn 0đ (có thể là hủy)",
    "BAN_LE_KHONG_SO_HD": "Bán lẻ: sổ 511 không ghi số hóa đơn từng dòng",
    "LECH_NGAY": "Cùng khách, số tiền lệch trong 1%, ngày ghi sổ lệch quá cửa sổ ghép",
    "KHONG_THAY_TREN_SO_511": "Không có bút toán 511 nào của khách có số tiền tương tự",
    "BUT_TOAN_TRUNG": "Có hai bút toán 511 khớp cùng số hóa đơn và số tiền",
    "GHEP_MO": "Ghép mờ (không khớp khóa), cần xác nhận",
}

QUEUE_COLUMNS = ["txn_id", "invoice_series", "invoice_no", "customer_id", "invoice_date",
                 "amount_vnd", "match_method", "match_confidence", "reason_code", "reason",
                 "candidate_entry_id", "candidate_posting_date", "candidate_amount_vnd",
                 "days_diff"]


def build_review_queue(tables: dict[str, pd.DataFrame], transactions: pd.DataFrame) -> pd.DataFrame:
    led = tables["ledger_entries"]
    inv = tables["invoices"].assign(txn_id=lambda d: "TX" + d["order_id"].str[2:])
    t = transactions.merge(inv[["txn_id", "invoice_series"]], on="txn_id", how="left")
    led_511 = led[led["account"].astype(str) == "511"]
    by_cust = {c: g for c, g in led_511.groupby("customer_id")}

    rows = []
    for _, r in t[t["needs_review"]].iterrows():
        reason, cand = _classify(r, by_cust)
        rows.append({
            "txn_id": r["txn_id"],
            "invoice_series": r["invoice_series"],
            "invoice_no": r["invoice_no"],
            "customer_id": r["customer_id"],
            "invoice_date": r["invoice_date"],
            "amount_vnd": r["amount_vnd"],
            "match_method": r["match_method"],
            "match_confidence": r["match_confidence"],
            "reason_code": reason,
            "reason": REASONS[reason],
            "candidate_entry_id": cand.get("entry_id"),
            "candidate_posting_date": cand.get("posting_date"),
            "candidate_amount_vnd": cand.get("amount_vnd"),
            "days_diff": cand.get("days_diff"),
        })
    return pd.DataFrame(rows, columns=QUEUE_COLUMNS).sort_values(
        ["reason_code", "txn_id"]).reset_index(drop=True)


def _classify(r: pd.Series, by_cust: dict) -> tuple[str, dict]:
    amount = float(r["amount_vnd"])
    if r["match_method"] == "exact":
        return "BUT_TOAN_TRUNG", {}
    if r["match_method"] == "fuzzy":
        return "GHEP_MO", {}
    if amount < 0:
        return "CHUNG_TU_DIEU_CHINH_AM", {}
    if amount == 0:
        return "HOA_DON_0D", {}
    if r["customer_id"] == RETAIL_NAME:
        return "BAN_LE_KHONG_SO_HD", {}
    cands = by_cust.get(r["customer_id"])
    if cands is not None and len(cands):
        close = cands[(cands["amount_vnd"] - amount).abs() <= AMOUNT_TOL * abs(amount)]
        if len(close):
            d = (pd.to_datetime(close["posting_date"]) - pd.Timestamp(r["invoice_date"])).dt.days
            idx = d.abs().idxmin()
            return "LECH_NGAY", {"entry_id": close.at[idx, "entry_id"],
                                 "posting_date": close.at[idx, "posting_date"],
                                 "amount_vnd": int(close.at[idx, "amount_vnd"]),
                                 "days_diff": int(d.at[idx])}
    return "KHONG_THAY_TREN_SO_511", {}


def customer_name_check(tables: dict[str, pd.DataFrame], threshold: float = 90.0) -> pd.DataFrame:
    """Cặp tên khách hàng có độ giống >= threshold (token_sort_ratio). Chỉ để xem xét."""
    names = sorted(set(tables["customers"]["customer_id"]) - {RETAIL_NAME})
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            s = fuzz.token_sort_ratio(a, b)
            if s >= threshold:
                rows.append({"name_a": a, "name_b": b, "similarity": round(s, 1)})
    return pd.DataFrame(rows, columns=["name_a", "name_b", "similarity"]).sort_values(
        "similarity", ascending=False).reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    from revenue_audit.data.loader import load_source_tables
    parser = argparse.ArgumentParser(description="Hàng đợi xem xét dữ liệu thật.")
    parser.add_argument("--tables", default="data/real")
    parser.add_argument("--transactions", default="data/processed/real/transactions.csv")
    parser.add_argument("--out-dir", default="data/processed/real")
    args = parser.parse_args(argv)

    tables = load_source_tables(args.tables)
    tx = pd.read_csv(args.transactions, dtype={"invoice_no": str})
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    queue = build_review_queue(tables, tx)
    queue.to_csv(out / "review_queue.csv", index=False, encoding="utf-8-sig")
    print("review_queue:", len(queue))
    print(queue["reason_code"].value_counts().to_string())
    names = customer_name_check(tables)
    names.to_csv(out / "customer_name_check.csv", index=False, encoding="utf-8-sig")
    print("customer_name_check:", len(names))


if __name__ == "__main__":
    main()
