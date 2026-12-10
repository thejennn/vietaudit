"""Ghép hóa đơn -> phiếu giao -> bút toán 511 từ bảng nguồn. Không dùng ground truth.

Quy tắc:
1. Phiếu giao: nối exact theo order_id. delivery_date null nghĩa là không có phiếu giao.
2. Bút toán 511: nối exact theo (invoice_no, customer_id, amount_vnd).
   - đúng 1 ứng viên: match_confidence = 1.0, match_method = "exact".
   - nhiều ứng viên (bút toán ghi trùng): chọn entry_id nhỏ nhất, match_confidence = 0.5,
     needs_review = True (cần người xác nhận bút toán nào đúng).
   - không có ứng viên: thử fuzzy. Ứng viên cùng khách hàng, lệch tiền <= 1%, lệch ngày
     <= 7. Điểm = 0.5 * độ gần tiền + 0.5 * độ khớp số hóa đơn trong mô tả. Chấp nhận nếu
     điểm >= FUZZY_ACCEPT và chỉ có một ứng viên đạt ngưỡng (nếu không, ghép thất bại).
   - không ghép được: entry_id null, match_confidence = 0.0, needs_review = True.
3. txn_id = "TX" + số của order_id (quy ước v1, khớp khóa của ground truth).

match_confidence được tính từ dữ liệu, không gán ngẫu nhiên.

Cách dùng:
    python -m revenue_audit.matching.entity_resolution --bench data/bench --out data/processed/transactions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from revenue_audit.data.loader import load_source_tables
from revenue_audit.data.schema import TRANSACTION_COLUMNS, TRANSACTION_EXTRA_COLUMNS

FUZZY_MAX_DAYS = 7
FUZZY_MAX_REL_AMOUNT = 0.01
FUZZY_ACCEPT = 0.8
EXACT_KEY = ["invoice_no", "customer_id", "amount_vnd"]


def build_transactions(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Trả về một dòng cho mỗi hóa đơn, đúng cột TRANSACTION_COLUMNS + cột bổ sung."""
    inv = tables["invoices"].copy()
    inv["txn_id"] = "TX" + inv["order_id"].str[2:]

    deliv = _link_deliveries(inv, tables["delivery_notes"])
    links = _link_ledger(inv, tables["ledger_entries"])

    t = (inv[["txn_id", "invoice_no", "customer_id", "invoice_date", "amount_vnd"]]
         .merge(deliv, on="txn_id", how="left", validate="one_to_one")
         .merge(links, on="txn_id", how="left", validate="one_to_one"))
    t["match_method"] = t["match_method"].fillna("none")
    t["match_confidence"] = t["match_confidence"].fillna(0.0).astype(float)
    t["needs_review"] = (t["match_method"] != "exact") | (t["match_confidence"] < 1.0)
    out = t[TRANSACTION_COLUMNS + TRANSACTION_EXTRA_COLUMNS]
    return out.sort_values("txn_id").reset_index(drop=True)


def _link_deliveries(inv: pd.DataFrame, dn: pd.DataFrame) -> pd.DataFrame:
    d = dn[["order_id", "delivery_id", "delivery_date"]]
    m = inv[["txn_id", "order_id"]].merge(d, on="order_id", how="left", validate="one_to_one")
    no_delivery = m["delivery_date"].isna()
    m.loc[no_delivery, ["delivery_id", "delivery_date"]] = None
    return m[["txn_id", "delivery_id", "delivery_date"]]


def _link_ledger(inv: pd.DataFrame, ledger: pd.DataFrame) -> pd.DataFrame:
    led = ledger[ledger["account"].astype(str) == "511"].copy()
    led_cols = ["entry_id", "posting_date", "description"] + EXACT_KEY

    exact = inv[["txn_id"] + EXACT_KEY].merge(led[led_cols], on=EXACT_KEY, how="left")
    exact = exact.dropna(subset=["entry_id"]).sort_values(["txn_id", "entry_id"])
    n_exact = exact.groupby("txn_id")["entry_id"].size()
    first = exact.drop_duplicates("txn_id", keep="first").set_index("txn_id")
    used_entries = set(exact["entry_id"])

    res = pd.DataFrame({"txn_id": inv["txn_id"].to_numpy()})
    res = res.merge(first[["entry_id", "posting_date"]].reset_index(), on="txn_id", how="left")
    res["match_method"] = None
    res["match_confidence"] = np.nan
    n = res["txn_id"].map(n_exact).fillna(0).astype(int)
    has_exact = n >= 1
    res.loc[has_exact, "match_method"] = "exact"
    res.loc[has_exact, "match_confidence"] = np.where(n[has_exact] == 1, 1.0, 0.5)

    # Fuzzy chỉ xét bút toán chưa được nối exact với hóa đơn nào.
    free = led[~led["entry_id"].isin(used_entries)]
    cands_by_cust = {cust: g.set_index("entry_id") for cust, g in free.groupby("customer_id")}
    inv_by_txn = inv.set_index("txn_id")
    led_by_entry = led.set_index("entry_id")
    for i in res.index[~has_exact]:
        txn = res.at[i, "txn_id"]
        row = inv_by_txn.loc[txn]
        entry, score = _fuzzy(row, cands_by_cust.get(row["customer_id"]))
        if entry is not None:
            res.at[i, "entry_id"] = entry
            res.at[i, "posting_date"] = led_by_entry.at[entry, "posting_date"]
            res.at[i, "match_method"] = "fuzzy"
            res.at[i, "match_confidence"] = round(score, 3)

    return res[["txn_id", "entry_id", "posting_date", "match_method", "match_confidence"]]


def _fuzzy(row: pd.Series, cands: pd.DataFrame | None) -> tuple[str | None, float]:
    """Trả về (entry_id, điểm) nếu ghép được một cách duy nhất, ngược lại (None, điểm tốt nhất)."""
    if cands is None or cands.empty:
        return None, 0.0
    amount = abs(float(row["amount_vnd"]))  # hóa đơn điều chỉnh có thể âm
    if amount == 0:  # hóa đơn hủy/0đ: không so được sai lệch tương đối, không ghép mờ
        return None, 0.0
    inv_date = pd.Timestamp(row["invoice_date"])
    scored = []
    for entry_id, c in cands.iterrows():
        rel = abs(abs(float(c["amount_vnd"])) - amount) / amount
        if rel > FUZZY_MAX_REL_AMOUNT:
            continue
        if abs((pd.Timestamp(c["posting_date"]) - inv_date).days) > FUZZY_MAX_DAYS:
            continue
        text = fuzz.partial_ratio(str(row["invoice_no"]), str(c["description"])) / 100
        score = 0.5 * (1 - rel / FUZZY_MAX_REL_AMOUNT) + 0.5 * text
        scored.append((score, entry_id))
    if not scored:
        return None, 0.0
    scored.sort(reverse=True)
    best, entry = scored[0]
    if best < FUZZY_ACCEPT:
        return None, best
    if len(scored) > 1 and scored[1][0] >= FUZZY_ACCEPT:
        return None, best
    return entry, best


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ghép giao dịch từ bảng nguồn.")
    parser.add_argument("--bench", default="data/bench")
    parser.add_argument("--out", default="data/processed/transactions.csv")
    args = parser.parse_args(argv)

    tables = load_source_tables(args.bench)
    t = build_transactions(tables)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out, index=False)
    print(f"transactions: {len(t)} -> {out}")
    print(t["match_method"].value_counts().to_string())
    print(f"needs_review: {int(t['needs_review'].sum())}")


if __name__ == "__main__":
    main()
