"""Kiểm thử hàng đợi xem xét và chuẩn hóa tên khách (revenue_audit/data/review.py, real_adapter.py)."""

import sys
import unicodedata
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from revenue_audit.data.real_adapter import RETAIL_NAME, norm_name  # noqa: E402
from revenue_audit.data.review import build_review_queue  # noqa: E402
from revenue_audit.matching.entity_resolution import build_transactions  # noqa: E402


def test_norm_name_fixes_tnh_typo_and_unicode_form():
    assert norm_name("CÔNG TY TNH ABC") == "CÔNG TY TNHH ABC"
    assert norm_name("Công ty " + unicodedata.normalize("NFD", "Vượng")) == norm_name("Công ty Vượng")
    assert norm_name("ABC� DEF") == "ABC DEF"


def _tables(invoices, ledger):
    inv = pd.DataFrame(invoices, columns=["invoice_no", "customer_id", "order_id", "invoice_date",
                                          "amount_vnd", "tax_vnd", "status", "invoice_series"])
    led = pd.DataFrame(ledger, columns=["entry_id", "account", "invoice_no", "customer_id",
                                        "posting_date", "amount_vnd", "description"])
    dn = pd.DataFrame(columns=["delivery_id", "order_id", "invoice_no", "delivery_date",
                               "confirmed", "confirm_date"])
    return {"invoices": inv, "ledger_entries": led, "delivery_notes": dn}


def test_review_reasons_for_each_case():
    invoices = [
        ("00000001", "C1", "SO000001", "2025-01-05", 1000000, 100000, "issued", "1C25"),     # khớp đúng
        ("00000002", "C1", "SO000002", "2025-01-06", -500000, -50000, "issued", "1C25MCT"),  # âm
        ("00000003", "C2", "SO000003", "2025-02-01", 0, 0, "cancelled", "1C25"),             # 0đ
        ("00000004", "C3", "SO000004", "2025-03-01", 2000000, 200000, "issued", "1C25"),      # lệch ngày
        ("00000005", "C4", "SO000005", "2025-03-02", 3000000, 300000, "issued", "1C25"),      # không thấy
        ("00000006", RETAIL_NAME, "SO000006", "2025-03-03", 700000, 70000, "issued", "0D25"),  # bán lẻ
    ]
    ledger = [
        ("GL1", "511", "00000001", "C1", "2025-01-05", 1000000, "Bán hàng C1 theo hóa đơn 00000001"),
        ("GL2", "511", None, RETAIL_NAME, "2025-03-03", 700000, "Bán lẻ xăng dầu ngày 03"),
        ("GL3", "511", None, "C3", "2025-05-20", 2000000, "Bán hàng C3 (không có số)"),
    ]
    tables = _tables(invoices, ledger)
    q = build_review_queue(tables, build_transactions(tables)).set_index("invoice_no")

    assert "00000001" not in q.index  # khớp exact, không cần xem xét
    assert q.loc["00000002", "reason_code"] == "CHUNG_TU_DIEU_CHINH_AM"
    assert q.loc["00000003", "reason_code"] == "HOA_DON_0D"
    assert q.loc["00000004", "reason_code"] == "LECH_NGAY"
    assert q.loc["00000004", "candidate_entry_id"] == "GL3"
    assert q.loc["00000004", "days_diff"] == 80
    assert q.loc["00000005", "reason_code"] == "KHONG_THAY_TREN_SO_511"
    assert q.loc["00000006", "reason_code"] == "BAN_LE_KHONG_SO_HD"
