"""Kiểm thử RevenueAudit-Bench v2 (revenue_audit/data/bench_v2.py) trên nền WWI.

Module under test: bench_v2.build, bench_v2.PLAN, split_assign; kiểm chứng matching trên bench.
Test liên quan: tests/test_generator.py (bench v1), tests/test_wwi_adapter.py (nền WWI).
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from revenue_audit.data import bench_v2 as b2  # noqa: E402
from revenue_audit.data.schema import check_source_tables  # noqa: E402
from revenue_audit.matching.entity_resolution import build_transactions  # noqa: E402

CSV = REPO_ROOT / "data" / "raw" / "wwi" / "csv"
needs_csv = pytest.mark.skipif(not (CSV / "Sales.Invoices.csv").exists(),
                               reason="chưa xuất WWI ra CSV (data/raw/wwi/csv)")


@pytest.fixture(scope="module")
def built():
    return b2.build(CSV)


@pytest.fixture(scope="module")
def gt(built):
    return built["ground_truth"]


@pytest.fixture(scope="module")
def views(built):
    """Hóa đơn, giao hàng, sổ 511 (gắn txn_id) và nhãn subtype theo txn_id."""
    t = built["tables"]
    inv = t["invoices"].assign(txn_id=lambda d: "TX" + d["order_id"].str[2:])
    dn = t["delivery_notes"].assign(txn_id=lambda d: "TX" + d["order_id"].str[2:])
    led = t["ledger_entries"]
    sub = pd.Series(built["manifest"]["error_subtypes"])
    return inv, dn, led, sub


@needs_csv
def test_schema_and_size(built):
    assert check_source_tables(built["tables"]) == []
    assert len(built["ground_truth"]) == b2.N == 4000
    assert built["manifest"]["errors"] == 300
    assert built["manifest"]["error_rate_actual"] == 0.075


@needs_csv
def test_cell_counts_follow_plan(built):
    cells = built["manifest"]["error_cell_split_counts"]
    expected = {}
    for code, var, _sub, k in b2.PLAN:
        expected[f"{code}/{var}"] = expected.get(f"{code}/{var}", 0) + k
    for key, total in expected.items():
        assert sum(cells[key].values()) == total, key
        assert total >= 25


@needs_csv
def test_pattern_a_train_val_and_b_test_yearend(gt):
    err = gt[gt["is_error"]]
    assert set(err.loc[err["variant"] == "A", "split"]) <= {"train", "val"}
    assert set(err.loc[err["variant"] == "B", "split"]) <= {"test", "yearend"}
    assert set(gt["split"]) == {"train", "val", "test", "yearend"}


@needs_csv
def test_each_txn_has_exactly_one_split(gt):
    assert gt["txn_id"].is_unique


@needs_csv
def test_cut_a1_delivery_moves_into_next_year(views):
    _inv, dn, _led, sub = views
    ids = sub[sub == "REV-CUT-01/A1"].index
    assert (dn.set_index("txn_id").loc[ids, "delivery_date"] == "2016-01-02").all()


@needs_csv
def test_cut_b1_ledger_posted_before_delivery(views):
    inv, dn, led, sub = views
    ids = sub[sub == "REV-CUT-01/B1"].index
    led511 = led[led["account"].astype(str) == "511"].copy()
    unique_no = inv[~inv["invoice_no"].duplicated(keep=False)]  # số trùng (DUP-A1) không ánh xạ được
    led511["txn_id"] = led511["invoice_no"].map(unique_no.set_index("invoice_no")["txn_id"])
    posting = led511.drop_duplicates("txn_id").set_index("txn_id")["posting_date"]
    delivery = dn.set_index("txn_id")["delivery_date"]
    gaps = (pd.to_datetime(delivery.loc[ids]) - pd.to_datetime(posting.loc[ids])).dt.days
    assert gaps.between(2, 10).all()


@needs_csv
def test_cut_gaps_exceed_30_days(views):
    inv, dn, _led, sub = views
    inv_d = inv.set_index("txn_id")["invoice_date"]
    del_d = dn.set_index("txn_id")["delivery_date"]
    for label, ok in [("REV-CUT-01/A2", lambda g: g > 30), ("REV-CUT-01/B2", lambda g: g < -30)]:
        ids = sub[sub == label].index
        gap = (pd.to_datetime(inv_d.loc[ids]) - pd.to_datetime(del_d.loc[ids])).dt.days
        assert ok(gap).all(), label


@needs_csv
def test_dup_a1_shares_invoice_number(views):
    inv, _dn, _led, sub = views
    ids = sub[sub == "REV-DUP-01/A1"].index
    dupes = inv.loc[inv["invoice_no"].duplicated(keep=False), "txn_id"]
    assert set(ids) <= set(dupes)


@needs_csv
def test_dup_b1_shares_customer_amount_date(views):
    inv, _dn, _led, sub = views
    ids = sub[sub == "REV-DUP-01/B1"].index
    grp = inv.groupby(["customer_id", "amount_vnd", "invoice_date"])["txn_id"].transform("size")
    assert set(ids) <= set(inv.loc[grp > 1, "txn_id"])


@needs_csv
def test_exi_patterns_have_no_or_unconfirmed_delivery(views):
    _inv, dn, _led, sub = views
    a1 = sub[sub == "REV-EXI-01/A1"].index
    b1 = sub[sub == "REV-EXI-01/B1"].index
    dd = dn.set_index("txn_id")
    assert dd.loc[a1, "delivery_date"].isna().all()
    assert (~dd.loc[b1, "confirmed"].astype(bool)).all()
    assert dd.loc[b1, "delivery_date"].notna().all()


@needs_csv
def test_matching_flags_only_duplicate_ledger_entries(built):
    t = build_transactions(built["tables"])
    sub = pd.Series(built["manifest"]["error_subtypes"])
    dup_ledger_ids = set(sub[sub.isin(["REV-DUP-01/A2", "REV-DUP-01/B2"])].index)
    assert set(t.loc[t["needs_review"], "txn_id"]) == dup_ledger_ids
    assert set(t.loc[~t["needs_review"], "match_confidence"]) == {1.0}


@needs_csv
def test_valid_rows_have_regular_one_day_delivery(views, gt):
    inv, dn, _led, _sub = views
    valid = gt.loc[~gt["is_error"], "txn_id"].tolist()
    inv_d = inv.set_index("txn_id")["invoice_date"]
    del_d = dn.set_index("txn_id")["delivery_date"]
    gap = (pd.to_datetime(inv_d.loc[valid]) - pd.to_datetime(del_d.loc[valid])).dt.days
    assert (gap == -1).all()
