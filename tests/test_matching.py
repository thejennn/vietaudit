"""Kiểm thử lớp dữ liệu và ghép giao dịch (revenue_audit/data/, revenue_audit/matching/)."""

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from revenue_audit.data import generator as gen  # noqa: E402
from revenue_audit.data.loader import load_source_tables  # noqa: E402
from revenue_audit.data.schema import (  # noqa: E402
    SOURCE_COLUMNS,
    TRANSACTION_COLUMNS,
    TRANSACTION_EXTRA_COLUMNS,
    check_source_tables,
)
from revenue_audit.matching.entity_resolution import build_transactions  # noqa: E402

DETECTION_DIRS = ["matching", "rules", "ml", "scoring", "sampling"]
KEY_COLS = ["txn_id", "invoice_no", "delivery_id", "entry_id", "customer_id",
            "invoice_date", "delivery_date", "posting_date", "amount_vnd"]
LOW_CONF_VALUE = 0.6


@pytest.fixture(scope="module")
def bundle():
    return gen.generate(seed=42, n=4000)


@pytest.fixture(scope="module")
def matched(bundle):
    return build_transactions(bundle["tables"])


def _norm(s):
    return s.astype(object).where(s.notna(), "").astype(str)


def test_matching_reproduces_generator_keys(bundle, matched):
    expected = bundle["transactions"].sort_values("txn_id").reset_index(drop=True)
    assert list(matched.columns) == TRANSACTION_COLUMNS + TRANSACTION_EXTRA_COLUMNS
    assert len(matched) == len(expected) == 4000
    for col in KEY_COLS:
        assert (_norm(matched[col]) == _norm(expected[col])).all(), col


def test_confidence_matches_generator_exactly(bundle, matched):
    # v1.1: không còn giá trị 0.6 gán ngẫu nhiên. Cả hai phía cùng suy ra từ số ứng viên khớp.
    expected = bundle["transactions"].sort_values("txn_id").reset_index(drop=True)
    assert set(expected["match_confidence"].unique()) <= {1.0, 0.5}
    assert (matched["match_confidence"].to_numpy() == expected["match_confidence"].to_numpy()).all()
    assert not (matched["match_confidence"] == LOW_CONF_VALUE).any()


def test_all_bench_invoices_match_exactly(matched):
    # Generator đã đảm bảo mỗi hóa đơn có bút toán 511 khớp đúng khóa.
    assert set(matched["match_method"]) == {"exact"}


def test_review_flag_follows_confidence(matched):
    unique = matched["match_confidence"] == 1.0
    assert not matched.loc[unique, "needs_review"].any()
    dup = matched["match_confidence"] == 0.5
    assert len(dup) > 0 and matched.loc[dup, "needs_review"].all()


def test_schema_check_passes_on_generated_tables(bundle):
    assert check_source_tables(bundle["tables"]) == []


def test_invoice_no_duplicates_are_not_schema_errors(bundle):
    inv = bundle["tables"]["invoices"]
    assert inv["invoice_no"].duplicated().any()
    assert check_source_tables(bundle["tables"]) == []


def test_schema_check_catches_structural_problems(bundle):
    tables = {k: v.copy() for k, v in bundle["tables"].items()}
    tables["invoices"] = tables["invoices"].drop(columns=["tax_vnd"])
    tables["delivery_notes"] = pd.concat([tables["delivery_notes"], tables["delivery_notes"].head(1)])
    errors = check_source_tables(tables)
    assert any("invoices" in e for e in errors)
    assert any("delivery_notes" in e for e in errors)


def test_loader_reads_source_tables_only(bundle, tmp_path):
    gen.write_bench(bundle, tmp_path)
    loaded = load_source_tables(tmp_path)
    assert set(loaded) == set(SOURCE_COLUMNS)
    assert list(loaded["invoices"].columns) == SOURCE_COLUMNS["invoices"]


def test_detection_code_never_reads_ground_truth():
    for d in DETECTION_DIRS:
        for py in (REPO_ROOT / "revenue_audit" / d).rglob("*.py"):
            assert "ground_truth" not in py.read_text(encoding="utf-8"), py


# --- Dữ liệu nhỏ để kiểm tra các nhánh ghép ---

def _tables(invoices, deliveries=(), ledger=()):
    empty = {c: pd.DataFrame(columns=cols) for c, cols in SOURCE_COLUMNS.items()}
    empty["invoices"] = pd.DataFrame(invoices, columns=SOURCE_COLUMNS["invoices"])
    empty["delivery_notes"] = pd.DataFrame(deliveries, columns=SOURCE_COLUMNS["delivery_notes"])
    empty["ledger_entries"] = pd.DataFrame(ledger, columns=SOURCE_COLUMNS["ledger_entries"])
    return empty


def _inv(n, invoice_no, amount=1000000, date="2026-03-10", cust="C0001"):
    return (invoice_no, cust, f"SO{n:06d}", date, amount, 100000, "issued")


def _dn(n, delivery_date="2026-03-09"):
    return (f"DN{n:06d}", f"SO{n:06d}", None, delivery_date, True, delivery_date)


def _le(entry_id, invoice_no, amount, date, cust="C0001", desc=None):
    return (entry_id, "511", invoice_no, cust, date, amount,
            desc or f"Doanh thu bán hàng {invoice_no}")


def test_exact_unique_match_has_confidence_one():
    t = build_transactions(_tables(
        [_inv(1, "INV000001")], [_dn(1)],
        [_le("LE1", "INV000001", 1000000, "2026-03-10")],
    ))
    row = t.iloc[0]
    assert row["match_method"] == "exact"
    assert row["match_confidence"] == 1.0
    assert row["entry_id"] == "LE1"
    assert not row["needs_review"]


def test_missing_delivery_is_not_a_matching_failure():
    t = build_transactions(_tables(
        [_inv(1, "INV000001")],
        [("DN000001", "SO000001", None, None, False, None)],
        [_le("LE1", "INV000001", 1000000, "2026-03-10")],
    ))
    row = t.iloc[0]
    assert pd.isna(row["delivery_id"]) and pd.isna(row["delivery_date"])
    assert row["match_method"] == "exact"


def test_duplicate_exact_entries_pick_smallest_id_with_review():
    t = build_transactions(_tables(
        [_inv(1, "INV000001")], [_dn(1)],
        [_le("LE2", "INV000001", 1000000, "2026-03-10"),
         _le("LE1", "INV000001", 1000000, "2026-03-10")],
    ))
    row = t.iloc[0]
    assert row["entry_id"] == "LE1"
    assert row["match_confidence"] == 0.5
    assert row["needs_review"]


def test_fuzzy_match_when_invoice_no_is_mistyped_in_ledger():
    # Số hóa đơn trong bút toán sai một ký tự (chữ O thay số 0). Số tiền, khách, mô tả khớp.
    t = build_transactions(_tables(
        [_inv(1, "INV000001", amount=1000000)], [_dn(1)],
        [_le("LE1", "INV0000O1", 1000000, "2026-03-11",
             desc="Doanh thu bán hàng INV000001")],
    ))
    row = t.iloc[0]
    assert row["match_method"] == "fuzzy"
    assert row["entry_id"] == "LE1"
    assert 0.8 <= row["match_confidence"] <= 1.0
    assert row["needs_review"]  # ghép mờ luôn cần người xác nhận


def test_fuzzy_ambiguous_candidates_are_not_matched():
    t = build_transactions(_tables(
        [_inv(1, "INV000001", amount=1000000)], [_dn(1)],
        [_le("LE1", "XX1", 1000000, "2026-03-11", desc="Doanh thu bán hàng INV000001"),
         _le("LE2", "XX2", 1000000, "2026-03-11", desc="Doanh thu bán hàng INV000001")],
    ))
    row = t.iloc[0]
    assert row["match_method"] == "none"
    assert row["match_confidence"] == 0.0
    assert pd.isna(row["entry_id"])
    assert row["needs_review"]


def test_no_ledger_entry_means_unmatched_for_review():
    t = build_transactions(_tables([_inv(1, "INV000001")], [_dn(1)], []))
    row = t.iloc[0]
    assert row["match_method"] == "none"
    assert row["needs_review"]
