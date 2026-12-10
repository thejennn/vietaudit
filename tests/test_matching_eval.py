"""Test thí nghiệm ghép chứng từ có nhiễu (EXP-MATCH) trên bảng nhỏ tự dựng."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revenue_audit.benchmark.matching_eval import (  # noqa: E402
    NOISE_KINDS,
    perturb_ledger,
    score_links,
    truth_links,
)
from revenue_audit.matching.entity_resolution import build_transactions  # noqa: E402


def _tables(n: int = 8) -> dict[str, pd.DataFrame]:
    """n hóa đơn, bút toán thẳng hàng theo dòng; hóa đơn cuối có bút toán ghi trùng."""
    inv = pd.DataFrame({
        "invoice_no": [f"INV{100 + 10 * i:06d}" for i in range(n)],
        "customer_id": [10 + i for i in range(n)],
        "order_id": [f"SO{i + 1:06d}" for i in range(n)],
        "invoice_date": ["2015-03-10"] * n,
        "amount_vnd": [1_000_000 * (i + 1) for i in range(n)],
    })
    led = pd.DataFrame({
        "entry_id": [f"WL{i + 1:06d}" for i in range(n)],
        "account": 511,
        "invoice_no": inv["invoice_no"],
        "customer_id": inv["customer_id"],
        "posting_date": inv["invoice_date"],
        "amount_vnd": inv["amount_vnd"],
        "description": "Bán hàng theo hóa đơn " + inv["invoice_no"],
    })
    dup = led.iloc[[n - 1]].assign(entry_id=led["entry_id"].iloc[n - 1] + "D")
    dn = pd.DataFrame({
        "delivery_id": [f"DN{i + 1:06d}" for i in range(n)],
        "order_id": inv["order_id"],
        "delivery_date": ["2015-03-11"] * n,
    })
    return {"invoices": inv, "ledger_entries": pd.concat([led, dup], ignore_index=True), "delivery_notes": dn}


def test_truth_links_follow_row_alignment_and_include_duplicate_entries():
    tables = _tables()
    truth = truth_links(tables)
    assert truth["TX000001"] == {"WL000001"}
    assert truth["TX000008"] == {"WL000008", "WL000008D"}

    broken = dict(tables)
    broken["ledger_entries"] = tables["ledger_entries"].iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError):
        truth_links(broken)


def test_clean_tables_match_perfectly_and_only_the_duplicate_needs_review():
    tables = _tables()
    res = score_links(build_transactions(tables), truth_links(tables))
    assert res["precision"] == 1.0 and res["recall"] == 1.0 and res["wrong"] == 0
    assert res["needs_review"] == 1 and res["wrong_auto_accepted"] == 0


def test_perturb_ledger_is_seeded_covers_every_kind_and_leaves_input_untouched():
    tables = _tables()
    before = tables["ledger_entries"].copy()
    noisy_a, kinds_a = perturb_ledger(tables, noise_rate=1.0, decoy_rate=0.25, seed=3)
    noisy_b, kinds_b = perturb_ledger(tables, noise_rate=1.0, decoy_rate=0.25, seed=3)

    pd.testing.assert_frame_equal(tables["ledger_entries"], before)
    pd.testing.assert_frame_equal(noisy_a["ledger_entries"], noisy_b["ledger_entries"])
    assert kinds_a == kinds_b
    # 7 bút toán không bị ghi trùng đều bị nhiễu; bút toán ghi trùng thì không.
    assert len(kinds_a) == 7 and "TX000008" not in kinds_a
    assert set(kinds_a.values()) == set(NOISE_KINDS)
    led = noisy_a["ledger_entries"]
    assert led["entry_id"].str.startswith("DECOY").sum() == 2
    assert len(led) == len(before) + 2


def test_decoy_can_cause_a_wrong_link_but_it_is_flagged_for_review():
    tables = _tables()
    led = tables["ledger_entries"].copy()
    # Bút toán thật của hóa đơn đầu mất số hóa đơn; thêm bút toán của giao dịch khác rất giống.
    led.loc[0, ["invoice_no", "description"]] = ["", "Bán hàng"]
    decoy = {"entry_id": "DECOY00000", "account": 511, "invoice_no": "INV000101", "customer_id": 10,
             "posting_date": "2015-03-11", "amount_vnd": 1_000_000,
             "description": "Bán hàng theo hóa đơn INV000101"}
    noisy = dict(tables)
    noisy["ledger_entries"] = pd.concat([led, pd.DataFrame([decoy])], ignore_index=True)

    txns = build_transactions(noisy)
    first = txns.set_index("txn_id").loc["TX000001"]
    assert first["entry_id"] == "DECOY00000" and first["match_method"] == "fuzzy"

    res = score_links(txns, truth_links(tables), {"TX000001": "missing_ref"})
    assert res["wrong"] == 1 and res["wrong_auto_accepted"] == 0
    assert res["correct"] == 7 and res["recall"] == 7 / 8 and res["precision"] == 7 / 8
    assert res["by_kind"]["missing_ref"] == {"n": 1, "correct": 0, "wrong": 1, "unmatched": 0}
    assert res["auto_accepted"] == res["auto_accepted_correct"] == 6


def test_small_amount_difference_is_recovered_by_fuzzy_matching_and_large_one_is_left_open():
    tables = _tables()
    led = tables["ledger_entries"].copy()
    led.loc[1, "amount_vnd"] = int(2_000_000 * 1.002)  # lệch 0,2%
    led.loc[2, "amount_vnd"] = int(3_000_000 * 1.008)  # lệch 0,8%
    noisy = dict(tables)
    noisy["ledger_entries"] = led

    t = build_transactions(noisy).set_index("txn_id")
    assert t.at["TX000002", "entry_id"] == "WL000002" and t.at["TX000002", "match_method"] == "fuzzy"
    assert pd.isna(t.at["TX000003", "entry_id"]) and bool(t.at["TX000003", "needs_review"])
