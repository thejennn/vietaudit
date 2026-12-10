"""Kiểm thử bộ sinh RevenueAudit-Bench v1 (revenue_audit/data/generator.py)."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from revenue_audit.data import generator as gen  # noqa: E402

SCHEMA_TABLES = {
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
SCHEMA_TRANSACTIONS = ["txn_id", "invoice_no", "delivery_id", "entry_id", "customer_id",
                       "invoice_date", "delivery_date", "posting_date", "amount_vnd",
                       "match_confidence"]
SCHEMA_GROUND_TRUTH = ["txn_id", "is_error", "error_code", "variant", "assertion",
                       "misstatement_vnd", "split"]
N = 4000
SEED = 42
MIN_CELL = 25  # số mẫu tối thiểu mỗi ô mã x biến thể ở train+val+test
WINDOW_START = "2026-12-25"
WINDOW_END = "2027-01-05"


@pytest.fixture(scope="module")
def bundle():
    return gen.generate(seed=SEED, n=N)


def test_source_tables_have_schema_columns(bundle):
    for name, cols in SCHEMA_TABLES.items():
        assert list(bundle["tables"][name].columns) == cols, name
    assert list(bundle["transactions"].columns) == SCHEMA_TRANSACTIONS
    assert list(bundle["ground_truth"].columns) == SCHEMA_GROUND_TRUTH


def test_row_counts_match_transactions(bundle):
    t = bundle["tables"]
    assert len(t["sales_orders"]) == N
    assert len(t["invoices"]) == N
    assert len(t["delivery_notes"]) == N
    assert len(t["ledger_entries"]) >= 2 * N  # 511 + 131 mỗi hóa đơn, cộng bút toán trùng
    assert len(bundle["transactions"]) == N
    assert len(bundle["ground_truth"]) == N


def test_keys_unique_except_intentional_duplicates(bundle):
    t = bundle["tables"]
    gt = bundle["ground_truth"]
    assert t["customers"]["customer_id"].is_unique
    assert t["sales_orders"]["order_id"].is_unique
    assert t["delivery_notes"]["delivery_id"].is_unique
    assert t["ledger_entries"]["entry_id"].is_unique
    assert t["payments"]["payment_id"].is_unique
    inv = t["invoices"]
    # Mỗi số hóa đơn bị trùng: đúng một hóa đơn là lỗi REV-DUP-01/A1 (bản sao), phần còn lại là hợp lệ.
    gt_i = gt.set_index("txn_id")
    dup_groups = inv[inv["invoice_no"].duplicated(keep=False)].groupby("invoice_no")["order_id"].apply(list)
    assert len(dup_groups) > 0
    for no, order_ids in dup_groups.items():
        txns = ["TX" + oid[2:] for oid in order_ids]
        err = [x for x in txns if gt_i.loc[x, "is_error"]]
        assert len(err) == 1, no
        assert gt_i.loc[err[0], "error_code"] == "REV-DUP-01"
        assert bundle["manifest"]["error_subtypes"][err[0]] == "REV-DUP-01/A1"
        assert all(not gt_i.loc[x, "is_error"] for x in txns if x != err[0])


def test_each_error_code_has_variant_samples(bundle):
    gt = bundle["ground_truth"]
    for code in gt_codes():
        for variant in ("A", "B"):
            cell = gt[(gt["error_code"] == code) & (gt["variant"] == variant)]
            cnt = int(cell["split"].isin(["train", "val", "test"]).sum())
            assert cnt >= MIN_CELL, (code, variant, cnt)


def test_manifest_cell_counts_match_ground_truth(bundle):
    gt = bundle["ground_truth"]
    cells = bundle["manifest"]["error_cell_split_counts"]
    err = gt[gt["is_error"]]
    for key, by_split in cells.items():
        code, variant = key.split("/")
        sub = err[(err["error_code"] == code) & (err["variant"] == variant)]
        assert sum(by_split.values()) == len(sub), key
        for split, cnt in by_split.items():
            assert int((sub["split"] == split).sum()) == cnt, (key, split)


def test_exi_b_has_enough_test_samples(bundle):
    gt = bundle["ground_truth"]
    cnt = int(((gt["error_code"] == "REV-EXI-01") & (gt["variant"] == "B")
               & (gt["split"] == "test")).sum())
    assert cnt >= MIN_CELL, cnt


def test_yearend_rows_are_in_cutoff_window(bundle):
    t = bundle["tables"]
    gt = bundle["ground_truth"]
    inv = t["invoices"].assign(txn_id="TX" + t["invoices"]["order_id"].str[2:]).set_index("txn_id")
    dn = t["delivery_notes"].assign(txn_id="TX" + t["delivery_notes"]["order_id"].str[2:]).set_index("txn_id")
    yearend = gt.loc[gt["split"] == "yearend", "txn_id"]
    assert len(yearend) > 0
    for txn in yearend:
        inv_d = inv.loc[txn, "invoice_date"]
        dlv_d = dn.loc[txn, "delivery_date"]
        in_window = inv_d >= WINDOW_START or (
            isinstance(dlv_d, str) and WINDOW_START <= dlv_d <= WINDOW_END)
        assert in_window, txn


def gt_codes():
    return gen.ERROR_CODES


def test_error_rate_in_band(bundle):
    gt = bundle["ground_truth"]
    rate = gt["is_error"].mean()
    assert 0.05 <= rate <= 0.08


def test_no_txn_in_two_splits(bundle):
    gt = bundle["ground_truth"]
    assert gt["txn_id"].is_unique
    sets = {s: set(gt.loc[gt["split"] == s, "txn_id"]) for s in ("train", "val", "test", "yearend")}
    names = list(sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (sets[a] & sets[b]), (a, b)
    assert sum(len(s) for s in sets.values()) == N


def test_pattern_a_only_train_val_and_pattern_b_only_test(bundle):
    gt = bundle["ground_truth"]
    a = gt[(gt["is_error"]) & (gt["variant"] == "A")]
    b = gt[(gt["is_error"]) & (gt["variant"] == "B")]
    assert set(a["split"]) <= {"train", "val"}
    assert set(b["split"]) <= {"test", "yearend"}
    # Chỉ lỗi cut-off B mới được vào yearend; các mã khác của B phải ở test.
    b_yearend = b[b["split"] == "yearend"]
    assert (b_yearend["error_code"] == "REV-CUT-01").all()
    b_non_cut = b[b["error_code"] != "REV-CUT-01"]
    assert (b_non_cut["split"] == "test").all()


def test_error_rows_have_assertion_and_misstatement(bundle):
    gt = bundle["ground_truth"]
    err = gt[gt["is_error"]]
    assert err["error_code"].notna().all() and err["variant"].isin(["A", "B"]).all()
    assert err["assertion"].notna().all()
    assert (err["misstatement_vnd"] > 0).all()
    clean = gt[~gt["is_error"]]
    assert clean["error_code"].isna().all() and clean["variant"].isna().all()
    assert (clean["misstatement_vnd"] == 0).all()


def test_hard_valid_group_is_not_error(bundle):
    gt = bundle["ground_truth"].set_index("txn_id")
    hard = bundle["manifest"]["hard_valid_txn_ids"]
    for group, ids in hard.items():
        assert ids, group
        assert not gt.loc[ids, "is_error"].any(), group
        assert gt.loc[ids, "error_code"].isna().all(), group


def test_yearend_ontime_hard_valid_are_clean_and_in_window(bundle):
    t = bundle["tables"]
    inv = t["invoices"].set_index("order_id")
    ids = bundle["manifest"]["hard_valid_txn_ids"]["yearend_ontime"]
    for txn in ids:
        order_id = "SO" + txn[2:]
        assert inv.loc[order_id, "invoice_date"] >= "2026-12-25"


def test_clean_chain_dates_are_consistent(bundle):
    gt = bundle["ground_truth"]
    clean_ids = set(gt.loc[~gt["is_error"], "txn_id"])
    t = bundle["tables"]
    orders = t["sales_orders"].assign(txn_id="TX" + t["sales_orders"]["order_id"].str[2:]).set_index("txn_id")
    dn = t["delivery_notes"].assign(txn_id="TX" + t["delivery_notes"]["order_id"].str[2:]).set_index("txn_id")
    inv = t["invoices"].assign(txn_id="TX" + t["invoices"]["order_id"].str[2:]).set_index("txn_id")
    for txn in clean_ids:
        o = orders.loc[txn, "order_date"]
        d = dn.loc[txn, "delivery_date"]
        i = inv.loc[txn, "invoice_date"]
        assert o <= d <= i <= "2026-12-31", txn
        assert bool(dn.loc[txn, "confirmed"]) is True, txn


def test_same_seed_reproducible(bundle):
    again = gen.generate(seed=SEED, n=N)
    for name in SCHEMA_TABLES:
        pd.testing.assert_frame_equal(bundle["tables"][name], again["tables"][name])
    pd.testing.assert_frame_equal(bundle["transactions"], again["transactions"])
    pd.testing.assert_frame_equal(bundle["ground_truth"], again["ground_truth"])
    assert bundle["manifest"] == again["manifest"]


def test_different_seed_differs(bundle):
    other = gen.generate(seed=SEED + 1, n=N)
    assert not bundle["ground_truth"].equals(other["ground_truth"])


def test_ground_truth_ids_all_in_transactions(bundle):
    gt_ids = set(bundle["ground_truth"]["txn_id"])
    tx_ids = set(bundle["transactions"]["txn_id"])
    assert gt_ids <= tx_ids
    assert gt_ids == tx_ids


def test_match_confidence_in_range_and_low_rate(bundle):
    mc = bundle["transactions"]["match_confidence"]
    assert mc.between(0, 1).all()
    low_rate = (mc < 1.0).mean()
    assert 0.0 < low_rate <= 0.05


def test_cli_writes_outputs(tmp_path):
    out = tmp_path / "bench"
    assert gen.main(["--seed", "7", "--n", "500", "--out", str(out)]) == 0
    for name in list(SCHEMA_TABLES) + ["transactions", "ground_truth"]:
        assert (out / f"{name}.csv").exists(), name
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["generator_version"] == "v1.1"
    assert manifest["seed"] == 7
    assert manifest["n_transactions"] == 500
