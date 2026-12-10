"""Kiểm thử adapter WWI (revenue_audit/data/wwi_adapter.py) trên CSV xuất từ WideWorldImporters.

Test cũ liên quan: tests/test_real_adapter.py (dữ liệu khách hàng), tests/test_generator.py (bench).
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from revenue_audit.data.schema import check_source_tables  # noqa: E402
from revenue_audit.data.wwi_adapter import USD_TO_VND, build_tables  # noqa: E402
from revenue_audit.matching.entity_resolution import build_transactions  # noqa: E402

CSV = REPO_ROOT / "data" / "raw" / "wwi" / "csv"
needs_csv = pytest.mark.skipif(not (CSV / "Sales.Invoices.csv").exists(),
                               reason="chưa xuất WWI ra CSV (data/raw/wwi/csv)")

EXPECT_INVOICES = 70_510
EXPECT_GROSS_USD = 198_043_439  # tổng ExtendedPrice (gồm thuế)
EXPECT_PAYMENTS_USD = 197_776_428
EXPECT_OUTSTANDING_USD = 267_011  # OutstandingBalance của WWI
EXPECT_MISSING_DELIVERY = 84


@pytest.fixture(scope="module")
def tables():
    return build_tables(CSV)


@needs_csv
def test_schema_and_counts(tables):
    assert check_source_tables(tables) == []
    assert len(tables["invoices"]) == EXPECT_INVOICES
    assert len(tables["ledger_entries"]) == EXPECT_INVOICES
    assert len(tables["delivery_notes"]) == EXPECT_INVOICES


@needs_csv
def test_invoice_totals_match_source(tables):
    inv = tables["invoices"]
    gross_vnd = int(inv["amount_vnd"].sum() + inv["tax_vnd"].sum())
    assert abs(gross_vnd - EXPECT_GROSS_USD * USD_TO_VND) <= EXPECT_INVOICES  # làm tròn từng dòng


@needs_csv
def test_net_plus_tax_equals_source_gross_per_invoice(tables):
    inv = tables["invoices"]
    lines = pd.read_csv(CSV / "Sales.InvoiceLines.csv")
    g = lines.groupby("InvoiceID")["ExtendedPrice"].sum()
    ids = inv["invoice_no"].str[3:].astype(int).to_numpy()
    gross = inv["amount_vnd"].to_numpy() + inv["tax_vnd"].to_numpy()
    expected = g.loc[ids].to_numpy() * USD_TO_VND
    assert (abs(gross - expected) <= 1).all()


@needs_csv
def test_missing_delivery_is_real_signal(tables):
    dn = tables["delivery_notes"]
    unconfirmed = ~dn["confirmed"].astype(bool)
    assert int(unconfirmed.sum()) == EXPECT_MISSING_DELIVERY
    assert dn.loc[unconfirmed, "delivery_date"].isna().all()


@needs_csv
def test_payments_reconcile_to_receivables(tables):
    pay = tables["payments"]
    assert (pay["amount_vnd"] > 0).all()
    paid = int(pay["amount_vnd"].sum())
    assert abs(paid - EXPECT_PAYMENTS_USD * USD_TO_VND) <= len(pay)
    inv = tables["invoices"]
    outstanding = int(inv["amount_vnd"].sum() + inv["tax_vnd"].sum()) - paid
    assert abs(outstanding - EXPECT_OUTSTANDING_USD * USD_TO_VND) <= len(pay) + EXPECT_INVOICES


@needs_csv
def test_matching_is_exact_on_wwi(tables):
    t = build_transactions(tables)
    assert set(t["match_method"]) == {"exact"}
    assert not t["needs_review"].any()
