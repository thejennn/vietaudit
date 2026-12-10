"""Test rule engine REV-EXI / REV-CUT / REV-DUP trên dữ liệu nhỏ dựng tay."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revenue_audit.rules.engine import (  # noqa: E402
    CUT_LAG_DAYS,
    POST_TOLERANCE_DAYS,
    SIGNAL_CATALOG,
    run_rules,
)


def _txn(rows: list[dict]) -> pd.DataFrame:
    base = {
        "txn_id": "", "invoice_no": "", "delivery_id": None, "entry_id": None,
        "customer_id": "C1", "invoice_date": "2015-06-05", "delivery_date": "2015-06-06",
        "posting_date": "2015-06-05", "amount_vnd": 1000.0,
    }
    return pd.DataFrame([{**base, **r} for r in rows])


def _dn(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["delivery_id", "confirmed"])


def _led(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["entry_id", "account", "invoice_no"])


def _flags(txn, dn=None, led=None) -> pd.DataFrame:
    dn = dn if dn is not None else _dn([])
    led = led if led is not None else _led([])
    return run_rules(txn, dn, led).set_index("txn_id")


def test_catalog_maps_every_signal_to_one_family():
    assert set(SIGNAL_CATALOG.values()) == {"REV-EXI-01", "REV-CUT-01", "REV-DUP-01"}


def test_clean_transaction_fires_nothing():
    # Bút toán ghi 1 ngày trước giao: bình thường, không cờ.
    t = _txn([{"txn_id": "T1", "invoice_no": "I1", "delivery_id": "D1"}])
    f = _flags(t, _dn([{"delivery_id": "D1", "confirmed": "True"}]),
               _led([{"entry_id": "E1", "account": "511", "invoice_no": "I1"}]))
    assert not f.loc["T1"].any()


def test_exi_no_delivery_note():
    f = _flags(_txn([{"txn_id": "T1", "invoice_no": "I1", "delivery_id": None, "delivery_date": None}]))
    assert f.loc["T1", "exi_no_delivery_note"]
    assert not f.loc["T1", "exi_unconfirmed_delivery"]


def test_exi_unconfirmed_delivery():
    t = _txn([{"txn_id": "T1", "invoice_no": "I1", "delivery_id": "D1"}])
    f = _flags(t, _dn([{"delivery_id": "D1", "confirmed": "False"}]))
    assert f.loc["T1", "exi_unconfirmed_delivery"]
    assert not f.loc["T1", "exi_no_delivery_note"]


def test_cut_cross_year():
    t = _txn([{"txn_id": "T1", "invoice_no": "I1", "delivery_id": "D1",
               "invoice_date": "2015-12-30", "delivery_date": "2016-01-02", "posting_date": "2015-12-30"}])
    f = _flags(t, _dn([{"delivery_id": "D1", "confirmed": "True"}]))
    assert f.loc["T1", "cut_cross_year"]


def test_cut_lag_over_threshold_and_not_below():
    far_day = (pd.Timestamp("2015-08-01") + pd.Timedelta(days=CUT_LAG_DAYS + 1)).strftime("%Y-%m-%d")
    far = _txn([{"txn_id": "T1", "invoice_no": "I1", "delivery_id": "D1",
                 "invoice_date": "2015-08-01", "delivery_date": far_day,
                 "posting_date": "2015-08-01"}])
    near = _txn([{"txn_id": "T2", "invoice_no": "I2", "delivery_id": "D2",
                  "invoice_date": "2015-08-01", "delivery_date": "2015-08-20",
                  "posting_date": "2015-08-01"}])
    dn = _dn([{"delivery_id": "D1", "confirmed": "True"}, {"delivery_id": "D2", "confirmed": "True"}])
    f = _flags(pd.concat([far, near], ignore_index=True), dn)
    assert f.loc["T1", "cut_lag_over_30d"]
    assert not f.loc["T2", "cut_lag_over_30d"]


def test_cut_posted_before_delivery_respects_tolerance():
    ok = _txn([{"txn_id": "T1", "invoice_no": "I1", "delivery_id": "D1",
                "posting_date": "2015-06-05", "delivery_date": f"2015-06-0{5 + POST_TOLERANCE_DAYS}"}])
    early = _txn([{"txn_id": "T2", "invoice_no": "I2", "delivery_id": "D2",
                   "posting_date": "2015-06-01", "delivery_date": "2015-06-10"}])
    dn = _dn([{"delivery_id": "D1", "confirmed": "True"}, {"delivery_id": "D2", "confirmed": "True"}])
    f = _flags(pd.concat([ok, early], ignore_index=True), dn)
    assert not f.loc["T1", "cut_posted_before_delivery"]
    assert f.loc["T2", "cut_posted_before_delivery"]


def test_dup_invoice_no_flags_both_rows():
    t = _txn([
        {"txn_id": "T1", "invoice_no": "I9", "delivery_id": "D1", "customer_id": "C1"},
        {"txn_id": "T2", "invoice_no": "I9", "delivery_id": "D2", "customer_id": "C2"},
        {"txn_id": "T3", "invoice_no": "I3", "delivery_id": "D3", "customer_id": "C3"},
    ])
    dn = _dn([{"delivery_id": d, "confirmed": "True"} for d in ["D1", "D2", "D3"]])
    f = _flags(t, dn)
    assert f.loc["T1", "dup_invoice_no"] and f.loc["T2", "dup_invoice_no"]
    assert not f.loc["T3", "dup_invoice_no"]


def test_dup_ledger_entry_on_same_invoice():
    t = _txn([{"txn_id": "T1", "invoice_no": "I1", "delivery_id": "D1"},
              {"txn_id": "T2", "invoice_no": "I2", "delivery_id": "D2"}])
    dn = _dn([{"delivery_id": "D1", "confirmed": "True"}, {"delivery_id": "D2", "confirmed": "True"}])
    led = _led([{"entry_id": "E1", "account": "511", "invoice_no": "I1"},
                {"entry_id": "E2", "account": "511", "invoice_no": "I1"},
                {"entry_id": "E3", "account": "511", "invoice_no": "I2"}])
    f = _flags(t, dn, led)
    assert f.loc["T1", "dup_ledger_entry"]
    assert not f.loc["T2", "dup_ledger_entry"]


def test_dup_customer_amount_date_with_distinct_invoices():
    t = _txn([
        {"txn_id": "T1", "invoice_no": "I1", "delivery_id": "D1", "customer_id": "C1", "amount_vnd": 500.0},
        {"txn_id": "T2", "invoice_no": "I2", "delivery_id": "D2", "customer_id": "C1", "amount_vnd": 500.0},
        {"txn_id": "T3", "invoice_no": "I3", "delivery_id": "D3", "customer_id": "C1", "amount_vnd": 999.0},
    ])
    dn = _dn([{"delivery_id": d, "confirmed": "True"} for d in ["D1", "D2", "D3"]])
    f = _flags(t, dn)
    assert f.loc["T1", "dup_customer_amount_date"] and f.loc["T2", "dup_customer_amount_date"]
    assert not f.loc["T3", "dup_customer_amount_date"]


@pytest.mark.skipif(not (Path(__file__).resolve().parents[1] / "data" / "bench_v2" / "manifest.json").exists(),
                    reason="chưa sinh bench_v2")
def test_bench_v2_detects_all_injected_errors():
    from revenue_audit.benchmark.rules_eval import evaluate

    res = evaluate(Path(__file__).resolve().parents[1] / "data" / "bench_v2")
    assert res["n_errors"] == 300
    for code, per_split in res["detect"].items():
        assert per_split["overall"]["recall"] == 1.0, code
    # Tỷ lệ dòng sạch bị gắn cờ phải thấp (donor của cặp trùng và cuối năm còn lại).
    assert res["fp_clean"]["rate"] < 0.02
