"""Kiểm thử adapter dữ liệu thật (công ty C01 2025), đối chiếu và xử lý trường hợp biên."""

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from revenue_audit.data.real_adapter import (  # noqa: E402
    RETAIL_NAME,
    _INV_NO_RE,
    build_tables,
    norm_name,
)
from revenue_audit.data.reconcile import reconcile  # noqa: E402
from revenue_audit.data.schema import TRANSACTION_COLUMNS, check_source_tables  # noqa: E402
from revenue_audit.matching.entity_resolution import build_transactions  # noqa: E402

RAW = REPO_ROOT / "data" / "raw" / "real_2025"
needs_raw = pytest.mark.skipif(
    not (RAW / "BANG_KE_HOA_DON__CHUNG_TU_HANG_HOA__DICH_VU_BAN_RA_(MAU_QUAN_TRI).xlsx").exists(),
    reason="chưa có dữ liệu thật trong data/raw/real_2025",
)

# Số đối chiếu đã kiểm tra trên file nguồn (xem data/processed/real/reconciliation.csv).
EXPECT_INVOICES = 5367
EXPECT_INVOICE_NET = 257_990_589_166
EXPECT_GL511_NET = 255_867_809_705
EXPECT_RETAIL_NET = 11_280_153_219


# --- Hàm thuần, không cần dữ liệu thật ---

def test_norm_name_collapses_spaces_and_case():
    assert norm_name("  công ty  abc ") == "CÔNG TY ABC"
    assert norm_name(None) is None
    assert norm_name("") is None


def test_invoice_number_extracted_from_ledger_description():
    m = _INV_NO_RE.search("Bán hàng CÔNG TY X theo hóa đơn 00000063")
    assert m and m.group(1) == "00000063"
    assert _INV_NO_RE.search("Bán lẻ xăng dầu ngày 01") is None


def test_zero_and_negative_invoices_do_not_break_matching():
    inv = pd.DataFrame([
        ("00000001", "C1", "SO000001", "2025-01-05", 0, 0, "cancelled", "1C25"),
        ("00000002", "C1", "SO000002", "2025-01-06", -500000, -50000, "issued", "1C25MCT"),
    ], columns=["invoice_no", "customer_id", "order_id", "invoice_date", "amount_vnd",
                "tax_vnd", "status", "invoice_series"])
    led = pd.DataFrame([
        ("GL1", "511", "00000002", "C1", "2025-01-06", -500000,
         "Bán hàng C1 theo hóa đơn 00000002"),
    ], columns=["entry_id", "account", "invoice_no", "customer_id", "posting_date",
                "amount_vnd", "description"])
    dn = pd.DataFrame(columns=["delivery_id", "order_id", "invoice_no", "delivery_date",
                               "confirmed", "confirm_date"])
    out = build_transactions({"invoices": inv, "ledger_entries": led, "delivery_notes": dn})
    assert list(out.columns[:len(TRANSACTION_COLUMNS)]) == TRANSACTION_COLUMNS
    t = out.set_index("invoice_no")
    assert t.loc["00000002", "match_method"] == "exact"
    assert t.loc["00000001", "match_method"] == "none"


# --- Dữ liệu thật ---

@pytest.fixture(scope="module")
def real_tables():
    return build_tables(RAW)


@needs_raw
def test_real_tables_pass_schema(real_tables):
    assert check_source_tables(real_tables) == []
    assert list(real_tables["invoices"].columns)[-1] == "invoice_series"


@needs_raw
def test_real_totals_match_source_files(real_tables):
    assert len(real_tables["invoices"]) == EXPECT_INVOICES
    assert int(real_tables["invoices"]["amount_vnd"].sum()) == EXPECT_INVOICE_NET
    assert int(real_tables["ledger_entries"]["amount_vnd"].sum()) == EXPECT_GL511_NET


@needs_raw
def test_gl_keeps_only_summary_511_account(real_tables):
    # Sổ có TK 511 tổng hợp và 5111/5113 chi tiết cùng chứng từ. Chỉ giữ 511 để không đếm đôi.
    assert set(real_tables["ledger_entries"]["account"]) == {"511"}


@needs_raw
def test_retail_reconciles_exactly(real_tables):
    inv = real_tables["invoices"]
    led = real_tables["ledger_entries"]
    assert int(inv.loc[inv["customer_id"] == RETAIL_NAME, "amount_vnd"].sum()) == EXPECT_RETAIL_NET
    assert int(led.loc[led["customer_id"] == RETAIL_NAME, "amount_vnd"].sum()) == EXPECT_RETAIL_NET


@needs_raw
def test_real_matching_and_reconciliation_are_consistent(real_tables):
    t = build_transactions(real_tables)
    assert len(t) == EXPECT_INVOICES
    assert (t["match_method"] == "exact").sum() >= 3700
    # Bán lẻ không có số hóa đơn trên sổ 511, nên không được ghép exact.
    assert (t.loc[t["customer_id"] == RETAIL_NAME, "match_method"] != "exact").all()
    assert t["match_confidence"].between(0, 1).all()
    summary = reconcile(real_tables, t).set_index("chi_tieu")["gia_tri"]
    assert summary.loc["Chênh lệch bảng kê - sổ 511 (VNĐ)"] == EXPECT_INVOICE_NET - EXPECT_GL511_NET
