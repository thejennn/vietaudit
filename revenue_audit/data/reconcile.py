"""Đối chiếu bảng kê hóa đơn bán ra với sổ TK 511 sau khi ghép giao dịch.

Không dùng ground truth (dữ liệu thật không có). Kết quả là bảng số để kiểm toán viên
xem xét, không phải kết luận về sai sót.

Cách dùng:
    python -m revenue_audit.data.reconcile --tables data/real --transactions data/processed/real/transactions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from revenue_audit.data.real_adapter import RETAIL_NAME


def reconcile(tables: dict[str, pd.DataFrame], transactions: pd.DataFrame) -> pd.DataFrame:
    inv = tables["invoices"]
    led = tables["ledger_entries"]
    rows: list[dict] = []

    def add(item: str, value, note: str = "") -> None:
        rows.append({"chi_tieu": item, "gia_tri": value, "ghi_chu": note})

    add("Bảng kê: số dòng hóa đơn", len(inv))
    add("Bảng kê: tổng doanh số chưa thuế (VNĐ)", int(inv["amount_vnd"].sum()))
    neg = inv[inv["amount_vnd"] < 0]
    add("Bảng kê: hóa đơn số âm (chứng từ điều chỉnh) - số dòng", len(neg),
        f"tổng {int(neg['amount_vnd'].sum())} VNĐ")
    add("Bảng kê: hóa đơn 0đ (hủy) - số dòng", int((inv["amount_vnd"] == 0).sum()))

    add("Sổ TK 511 tổng hợp: số dòng có Có khác 0", len(led))
    add("Sổ TK 511 tổng hợp: tổng Có ròng (VNĐ)", int(led["amount_vnd"].sum()))
    add("Chênh lệch bảng kê - sổ 511 (VNĐ)",
        int(inv["amount_vnd"].sum() - led["amount_vnd"].sum()),
        "chưa giải thích; xem các dòng dưới")

    t = transactions
    for method in ["exact", "fuzzy", "none"]:
        for label, mask in [("khách có tên", t["customer_id"] != RETAIL_NAME),
                            ("bán lẻ", t["customer_id"] == RETAIL_NAME)]:
            sub = t[(t["match_method"] == method) & mask]
            add(f"Ghép {method} - {label}: số hóa đơn", len(sub),
                f"tổng {int(sub['amount_vnd'].sum())} VNĐ")

    ledger_used = set(t["entry_id"].dropna())
    unused = led[~led["entry_id"].isin(ledger_used)]
    add("Sổ 511 không ghép được với hóa đơn nào: số dòng", len(unused))
    add("Sổ 511 không ghép được: tổng Có (VNĐ)", int(unused["amount_vnd"].sum()))
    retail_gl = led[led["customer_id"] == RETAIL_NAME]
    add("Sổ 511 bán lẻ (không số hóa đơn): số dòng", len(retail_gl),
        f"tổng {int(retail_gl['amount_vnd'].sum())} VNĐ")
    retail_inv = inv[inv["customer_id"] == RETAIL_NAME]
    add("Bảng kê bán lẻ: tổng doanh số (VNĐ)", int(retail_inv["amount_vnd"].sum()),
        "so với dòng sổ 511 bán lẻ ở trên")
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Đối chiếu bảng kê với sổ 511.")
    parser.add_argument("--tables", default="data/real")
    parser.add_argument("--transactions", default="data/processed/real/transactions.csv")
    parser.add_argument("--out", default="data/processed/real/reconciliation.csv")
    args = parser.parse_args(argv)

    from revenue_audit.data.loader import load_source_tables
    tables = load_source_tables(args.tables)
    tx = pd.read_csv(args.transactions, dtype={"invoice_no": str})
    summary = reconcile(tables, tx)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out, index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
