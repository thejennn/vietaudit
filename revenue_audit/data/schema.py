"""Hợp đồng dữ liệu (docs/SCHEMA.md) cho bảng nguồn và bảng transactions.

Chỉ khai báo cột và kiểm tra cấu trúc. Module này KHÔNG đọc ground truth.

Lưu ý: invoices.invoice_no KHÔNG phải khóa duy nhất. Hai hóa đơn trùng số là tín hiệu
REV-DUP-01 mà hệ thống cần phát hiện, nên không được coi đó là lỗi dữ liệu.
"""

from __future__ import annotations

import pandas as pd

SOURCE_COLUMNS = {
    "customers": ["customer_id", "name", "region"],
    "sales_orders": ["order_id", "customer_id", "order_date", "contract_id"],
    "invoices": ["invoice_no", "customer_id", "order_id", "invoice_date", "amount_vnd",
                 "tax_vnd", "status"],
    "delivery_notes": ["delivery_id", "order_id", "invoice_no", "delivery_date", "confirmed",
                       "confirm_date"],
    "ledger_entries": ["entry_id", "account", "invoice_no", "customer_id", "posting_date",
                       "amount_vnd", "description"],
    "payments": ["payment_id", "customer_id", "invoice_no", "pay_date", "amount_vnd"],
}

# Cột tùy chọn nối thêm sau cột chuẩn. Chỉ dữ liệu thật của khách hàng dùng.
# invoice_series: ký hiệu hóa đơn (vd. 1C25TCT). Bảng bench không có cột này.
OPTIONAL_COLUMNS = {"invoices": ["invoice_series"]}

# Khóa duy nhất theo bảng (invoice_no cố ý bỏ qua, xem docstring).
UNIQUE_KEYS = {
    "customers": "customer_id",
    "sales_orders": "order_id",
    "delivery_notes": "delivery_id",
    "ledger_entries": "entry_id",
    "payments": "payment_id",
}

# Mỗi đơn hàng có đúng một hóa đơn và tối đa một phiếu giao.
ONE_PER_ORDER = {"invoices": "order_id", "delivery_notes": "order_id"}

TRANSACTION_COLUMNS = ["txn_id", "invoice_no", "delivery_id", "entry_id", "customer_id",
                       "invoice_date", "delivery_date", "posting_date", "amount_vnd",
                       "match_confidence"]
# Cột bổ sung do module matching ghi thêm (mô tả trong docs/SCHEMA.md, mục transactions).
TRANSACTION_EXTRA_COLUMNS = ["match_method", "needs_review"]

GROUND_TRUTH_COLUMNS = ["txn_id", "is_error", "error_code", "variant", "assertion",
                        "misstatement_vnd", "split"]


def check_source_tables(tables: dict[str, pd.DataFrame]) -> list[str]:
    """Trả về danh sách lỗi cấu trúc. Danh sách rỗng nghĩa là hợp lệ."""
    errors: list[str] = []
    for name, cols in SOURCE_COLUMNS.items():
        if name not in tables:
            errors.append(f"thiếu bảng {name}")
            continue
        df = tables[name]
        extra = list(df.columns[len(cols):])
        if list(df.columns[:len(cols)]) != cols or any(c not in OPTIONAL_COLUMNS.get(name, []) for c in extra):
            errors.append(f"{name}: cột {list(df.columns)} khác schema {cols}")
            continue
        key = UNIQUE_KEYS.get(name)
        if key and not df[key].is_unique:
            errors.append(f"{name}.{key} không duy nhất")
        if df.isna().all(axis=None):
            errors.append(f"{name} rỗng")
    for name, key in ONE_PER_ORDER.items():
        if name in tables and not tables[name][key].is_unique:
            errors.append(f"{name}.{key} không duy nhất (mỗi đơn tối đa một bản ghi)")
    return errors
