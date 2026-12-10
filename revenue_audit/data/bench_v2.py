"""RevenueAudit-Bench v2: giao dịch thật từ WWI + lỗi tiêm có nhãn (pattern A/B).

Khác v1 (dữ liệu tổng hợp): nền giao dịch là hóa đơn thật của WWI năm 2015. Lỗi được tiêm
vào một số giao dịch theo taxonomy của Master Doc, mỗi mã lỗi có biến thể A (train/val)
và B (test). Ground truth ghi ngay lúc tiêm, tách file.

Quy ước:
- Mẫu 4.000 hóa đơn năm 2015 (seed 42). Loại 84 hóa đơn chưa xác nhận giao hàng tự nhiên
  (không biết là lỗi hay không) nên không đưa vào mẫu.
- Tỷ lệ lỗi 7,5% = 300 giao dịch, chia 10 biến thể (xem PLAN).
- txn_id = "TX" + số đơn hàng, như v1.
- Donor (nguồn trùng) là giao dịch hợp lệ, không bị tiêm lỗi.

Hạn chế (ghi trong manifest):
- Bút toán 511 suy ra từ hóa đơn (WWI không có sổ cái).
- Thanh toán không gắn hóa đơn.
- Độ trễ giao hàng tự nhiên luôn 1 ngày; lỗi CUT dựa trên khoảng lệch lớn (>30 ngày).
- Nhãn chưa được chuyên gia kiểm toán duyệt (Master Doc yêu cầu, chưa làm).

Cách dùng:
    python -m revenue_audit.data.bench_v2 --csv data/raw/wwi/csv --out data/bench_v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revenue_audit.data.generator import ASSERTIONS
from revenue_audit.data.schema import SOURCE_COLUMNS, check_source_tables
from revenue_audit.data.wwi_adapter import build_tables as build_wwi

BENCH_VERSION = "v2"
YEAR = "2015"
N = 4000
SEED = 42
WINDOW = ("2015-12-25", "2016-01-05")  # cửa sổ cut-off cuối năm (holdout yearend)
YE_INVOICE = ("2015-12-26", "2015-12-31")  # hóa đơn cuối năm dùng cho CUT-A1

# (mã lỗi, biến thể, subtype, số mẫu). Tổng 300 = 7,5% của 4.000.
PLAN = [
    ("REV-CUT-01", "A", "A1", 30),  # hóa đơn cuối năm, giao hàng sang năm sau
    ("REV-CUT-01", "A", "A2", 30),  # hóa đơn lệch sau ngày giao trên 30 ngày
    ("REV-CUT-01", "B", "B1", 30),  # bút toán 511 ghi trước ngày giao
    ("REV-CUT-01", "B", "B2", 30),  # hóa đơn trước ngày giao trên 30 ngày
    ("REV-DUP-01", "A", "A1", 25),  # hai hóa đơn trùng số hóa đơn
    ("REV-DUP-01", "A", "A2", 25),  # bút toán 511 ghi trùng hai lần (cùng ngày)
    ("REV-DUP-01", "B", "B1", 25),  # trùng khách hàng + số tiền + ngày, khác số hóa đơn
    ("REV-DUP-01", "B", "B2", 25),  # bút toán 511 ghi trùng hai lần (lệch 1 ngày)
    ("REV-EXI-01", "A", "A1", 40),  # hóa đơn không có phiếu giao
    ("REV-EXI-01", "B", "B1", 40),  # phiếu giao chưa xác nhận
]
SUBTYPE_DESCRIPTIONS = {
    "REV-CUT-01/A1": "hóa đơn 26-31/12/2015, giao hàng sang 2016",
    "REV-CUT-01/A2": "hóa đơn lệch sau ngày giao trên 30 ngày",
    "REV-CUT-01/B1": "bút toán 511 ghi trước ngày giao",
    "REV-CUT-01/B2": "hóa đơn trước ngày giao trên 30 ngày",
    "REV-DUP-01/A1": "hai hóa đơn trùng số hóa đơn",
    "REV-DUP-01/A2": "bút toán 511 ghi trùng hai lần, cùng ngày",
    "REV-DUP-01/B1": "trùng khách hàng + số tiền + ngày, khác số hóa đơn",
    "REV-DUP-01/B2": "bút toán 511 ghi trùng hai lần, lệch 1 ngày",
    "REV-EXI-01/A1": "hóa đơn không có phiếu giao",
    "REV-EXI-01/B1": "phiếu giao có nhưng chưa xác nhận",
}


def base_frame(full: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Một dòng cho mỗi hóa đơn năm 2015 đã xác nhận giao hàng (nguồn mẫu)."""
    inv = full["invoices"]
    dn = full["delivery_notes"]
    so = full["sales_orders"]
    led = full["ledger_entries"]
    base = inv.merge(dn[["order_id", "delivery_id", "delivery_date", "confirmed", "confirm_date"]],
                     on="order_id", how="left", validate="one_to_one")
    base = base.merge(so[["order_id", "order_date"]], on="order_id", how="left", validate="one_to_one")
    l511 = led[led["account"].astype(str) == "511"][["invoice_no", "entry_id", "posting_date"]]
    base = base.merge(l511, on="invoice_no", how="left", validate="one_to_one")
    base = base[base["invoice_date"].str.startswith(YEAR)]
    base = base[base["confirmed"].astype(bool)].reset_index(drop=True)
    base["txn_id"] = "TX" + base["order_id"].str[2:]
    return base


def _pick(rng, used: np.ndarray, mask: np.ndarray, k: int, label: str) -> np.ndarray:
    cand = np.flatnonzero(mask & ~used)
    if len(cand) < k:
        raise ValueError(f"không đủ ứng viên cho {label}: cần {k}, có {len(cand)}")
    chosen = rng.choice(cand, size=k, replace=False)
    used[chosen] = True
    return chosen


def inject(base: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    s = base.iloc[rng.choice(len(base), size=n, replace=False)].reset_index(drop=True).copy()
    # Cột ledger tách khỏi cột hóa đơn để có thể lệch nhau (CUT-B, DUP-A1/B1).
    s["gl_invoice_no"] = s["invoice_no"]
    s["gl_customer"] = s["customer_id"]
    s["gl_amount"] = s["amount_vnd"]
    s["gl_posting"] = s["invoice_date"]
    s["gl_dup"] = False
    s["dup_shift"] = 0
    s["code"] = None
    s["variant"] = None
    s["subtype"] = None
    used = np.zeros(n, dtype=bool)
    inv_d = pd.to_datetime(s["invoice_date"])
    del_d = pd.to_datetime(s["delivery_date"])
    in_ye_inv = ((inv_d >= YE_INVOICE[0]) & (inv_d <= YE_INVOICE[1])).to_numpy()
    in_window_del = ((del_d >= WINDOW[0]) & (del_d <= WINDOW[1])).to_numpy()
    anyrow = np.ones(n, dtype=bool)
    plan = {(c, v, sub): k for c, v, sub, k in PLAN}

    # Chọn trước các ca cần điều kiện thời gian, rồi các ca còn lại.
    ids = {
        "CUT-A1": _pick(rng, used, in_ye_inv, plan[("REV-CUT-01", "A", "A1")], "CUT-A1"),
        "CUT-B1": _pick(rng, used, in_window_del, plan[("REV-CUT-01", "B", "B1")], "CUT-B1"),
        "CUT-A2": _pick(rng, used, anyrow, plan[("REV-CUT-01", "A", "A2")], "CUT-A2"),
        "CUT-B2": _pick(rng, used, anyrow, plan[("REV-CUT-01", "B", "B2")], "CUT-B2"),
        "EXI-A1": _pick(rng, used, anyrow, plan[("REV-EXI-01", "A", "A1")], "EXI-A1"),
        "EXI-B1": _pick(rng, used, anyrow, plan[("REV-EXI-01", "B", "B1")], "EXI-B1"),
        "DUP-A2": _pick(rng, used, anyrow, plan[("REV-DUP-01", "A", "A2")], "DUP-A2"),
        "DUP-B2": _pick(rng, used, anyrow, plan[("REV-DUP-01", "B", "B2")], "DUP-B2"),
        "DUP-A1": _pick(rng, used, anyrow, plan[("REV-DUP-01", "A", "A1")], "DUP-A1"),
        "DUP-B1": _pick(rng, used, anyrow, plan[("REV-DUP-01", "B", "B1")], "DUP-B1"),
    }
    donors_a = _pick(rng, used, anyrow, plan[("REV-DUP-01", "A", "A1")], "donor DUP-A1")
    donors_b = _pick(rng, used, anyrow, plan[("REV-DUP-01", "B", "B1")], "donor DUP-B1")

    for key, code, var, sub in [
        ("CUT-A1", "REV-CUT-01", "A", "A1"), ("CUT-A2", "REV-CUT-01", "A", "A2"),
        ("CUT-B1", "REV-CUT-01", "B", "B1"), ("CUT-B2", "REV-CUT-01", "B", "B2"),
        ("DUP-A1", "REV-DUP-01", "A", "A1"), ("DUP-A2", "REV-DUP-01", "A", "A2"),
        ("DUP-B1", "REV-DUP-01", "B", "B1"), ("DUP-B2", "REV-DUP-01", "B", "B2"),
        ("EXI-A1", "REV-EXI-01", "A", "A1"), ("EXI-B1", "REV-EXI-01", "B", "B1"),
    ]:
        s.loc[ids[key], ["code", "variant", "subtype"]] = [code, var, sub]

    # Áp dụng lỗi.
    d = pd.to_datetime(s["delivery_date"])
    for i in ids["CUT-A1"]:  # giao hàng sang 2016, hóa đơn cuối 2015
        s.loc[i, ["delivery_date", "confirm_date"]] = "2016-01-02"
    for i in ids["CUT-A2"]:  # hóa đơn lệch sau ngày giao 35 ngày
        new = (d[i] + pd.Timedelta(days=35)).strftime("%Y-%m-%d")
        s.loc[i, ["invoice_date", "gl_posting"]] = new
    for i in ids["CUT-B1"]:  # bút toán ghi trước ngày giao 2-10 ngày
        k = int(rng.integers(2, 11))
        s.loc[i, "gl_posting"] = (d[i] - pd.Timedelta(days=k)).strftime("%Y-%m-%d")
    for i in ids["CUT-B2"]:  # hóa đơn trước ngày giao 35 ngày
        new = (d[i] - pd.Timedelta(days=35)).strftime("%Y-%m-%d")
        s.loc[i, ["invoice_date", "gl_posting"]] = new
    for v, j in zip(ids["DUP-A1"], donors_a):  # trùng số hóa đơn với donor
        s.loc[v, ["invoice_no", "gl_invoice_no"]] = s.loc[j, "invoice_no"]
    for i in ids["DUP-A2"]:
        s.loc[i, "gl_dup"] = True
    for i in ids["DUP-B2"]:
        s.loc[i, "gl_dup"] = True
        s.loc[i, "dup_shift"] = 1
    for v, j in zip(ids["DUP-B1"], donors_b):  # trùng khách + tiền + ngày, khác số hóa đơn
        s.loc[v, ["customer_id", "gl_customer", "amount_vnd", "tax_vnd", "gl_amount",
                  "invoice_date", "gl_posting", "delivery_date", "confirm_date"]] = [
            s.loc[j, "customer_id"], s.loc[j, "customer_id"], s.loc[j, "amount_vnd"],
            s.loc[j, "tax_vnd"], s.loc[j, "amount_vnd"], s.loc[j, "invoice_date"],
            s.loc[j, "invoice_date"], s.loc[j, "delivery_date"], s.loc[j, "confirm_date"]]
    for i in ids["EXI-A1"]:  # không có phiếu giao
        s.loc[i, ["delivery_date", "confirmed", "confirm_date"]] = [None, False, None]
    for i in ids["EXI-B1"]:  # có phiếu giao nhưng chưa xác nhận
        s.loc[i, ["confirmed", "confirm_date"]] = [False, None]
    return s


def split_assign(s: pd.DataFrame, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed + 1)
    split = pd.Series(index=s.index, dtype=object)
    inv_d = pd.to_datetime(s["invoice_date"])
    del_d = pd.to_datetime(s["delivery_date"])
    in_window = ((inv_d >= WINDOW[0]) & (inv_d <= WINDOW[1])) | \
                ((del_d >= WINDOW[0]) & (del_d <= WINDOW[1]))
    is_err = s["code"].notna()
    for idx in s.index[is_err]:
        if s.at[idx, "variant"] == "A":
            split[idx] = "train" if rng.random() < 0.75 else "val"
        elif s.at[idx, "code"] == "REV-CUT-01" and s.at[idx, "subtype"] == "B1":
            split[idx] = "yearend"
        else:
            split[idx] = "test"
    for idx in s.index[~is_err]:
        if in_window[idx]:
            split[idx] = "yearend"
        else:
            r = rng.random()
            split[idx] = "train" if r < 0.75 else ("val" if r < 0.85 else "test")
    return split


def build(csv_dir: Path, n: int = N, seed: int = SEED) -> dict:
    full = build_wwi(csv_dir)
    base = base_frame(full)
    if len(base) < n:
        raise ValueError(f"nền {len(base)} < {n}")
    s = inject(base, n, seed)
    s["split"] = split_assign(s, seed)

    inv_out = pd.DataFrame({
        "invoice_no": s["invoice_no"], "customer_id": s["customer_id"],
        "order_id": s["order_id"], "invoice_date": s["invoice_date"],
        "amount_vnd": s["amount_vnd"].astype("int64"), "tax_vnd": s["tax_vnd"].astype("int64"),
        "status": "issued",
    })[SOURCE_COLUMNS["invoices"]]
    so_out = pd.DataFrame({
        "order_id": s["order_id"], "customer_id": s["customer_id"],
        "order_date": s["order_date"], "contract_id": None,
    })[SOURCE_COLUMNS["sales_orders"]]
    dn_out = pd.DataFrame({
        "delivery_id": s["delivery_id"], "order_id": s["order_id"],
        "invoice_no": s["invoice_no"], "delivery_date": s["delivery_date"],
        "confirmed": s["confirmed"].astype(bool), "confirm_date": s["confirm_date"],
    })[SOURCE_COLUMNS["delivery_notes"]]

    gl = pd.DataFrame({
        "entry_id": s["entry_id"], "account": "511", "invoice_no": s["gl_invoice_no"],
        "customer_id": s["gl_customer"], "posting_date": s["gl_posting"],
        "amount_vnd": s["gl_amount"].astype("int64"),
    })
    dup = s[s["gl_dup"].astype(bool)]
    dup_gl = pd.DataFrame({
        "entry_id": dup["entry_id"] + "D", "account": "511", "invoice_no": dup["gl_invoice_no"],
        "customer_id": dup["gl_customer"],
        "posting_date": [(pd.Timestamp(p) + pd.Timedelta(days=int(sh))).strftime("%Y-%m-%d")
                         for p, sh in zip(dup["gl_posting"], dup["dup_shift"])],
        "amount_vnd": dup["gl_amount"].astype("int64"),
    })
    gl = pd.concat([gl, dup_gl], ignore_index=True)
    gl["description"] = "Bán hàng theo hóa đơn " + gl["invoice_no"]
    ledger_out = gl[SOURCE_COLUMNS["ledger_entries"]]

    cust_ids = set(inv_out["customer_id"]) | set(gl["customer_id"])
    cust = full["customers"]
    customers_out = cust[cust["customer_id"].isin(cust_ids)][SOURCE_COLUMNS["customers"]].reset_index(drop=True)
    pay = full["payments"]
    payments_out = pay[pay["customer_id"].isin(cust_ids)][SOURCE_COLUMNS["payments"]].reset_index(drop=True)

    tables = {
        "customers": customers_out, "sales_orders": so_out, "invoices": inv_out,
        "delivery_notes": dn_out, "ledger_entries": ledger_out, "payments": payments_out,
    }
    gt = _ground_truth(s)
    return {"tables": tables, "ground_truth": gt, "manifest": _manifest(s, base, gt, n, seed)}


def _ground_truth(s: pd.DataFrame) -> pd.DataFrame:
    err = s["code"].notna().to_numpy()
    return pd.DataFrame({
        "txn_id": s["txn_id"],
        "is_error": err,
        "error_code": s["code"].to_numpy(),
        "variant": s["variant"].to_numpy(),
        "assertion": [ASSERTIONS[c] if c else "" for c in s["code"]],
        "misstatement_vnd": np.where(err, s["amount_vnd"], 0).astype("int64"),
        "split": s["split"].to_numpy(),
    })[["txn_id", "is_error", "error_code", "variant", "assertion", "misstatement_vnd", "split"]]


def _manifest(s, base, gt, n, seed) -> dict:
    err = gt[gt["is_error"]]
    cells = {}
    for (code, var), sub in err.groupby(["error_code", "variant"]):
        cells[f"{code}/{var}"] = {k: int(v) for k, v in sub["split"].value_counts().sort_index().items()}
    sub_map = {t: f"{c}/{st}" for t, c, st in zip(s["txn_id"], s["code"], s["subtype"]) if c}
    hard_valid = gt[(~gt["is_error"]) & (gt["split"] == "yearend")]["txn_id"].tolist()
    return {
        "bench_version": BENCH_VERSION, "seed": seed, "year": int(YEAR), "n_transactions": n,
        "base": "Wide World Importers Standard, hóa đơn năm 2015 đã xác nhận giao hàng",
        "base_pool_size": int(len(base)),
        "excluded_natural_unconfirmed": "84 hóa đơn chưa xác nhận giao hàng (loại khỏi mẫu)",
        "errors": int(len(err)),
        "error_rate_actual": round(len(err) / n, 4),
        "error_cell_split_counts": cells,
        "error_subtypes": sub_map,
        "subtype_descriptions": SUBTYPE_DESCRIPTIONS,
        "split_counts": {k: int(v) for k, v in gt["split"].value_counts().sort_index().items()},
        "hard_valid_yearend_txn_ids": hard_valid,
        "not_real": [
            "bút toán 511 suy ra từ hóa đơn (WWI không có sổ cái)",
            "thanh toán không gắn hóa đơn (bảng payments chỉ để tham chiếu)",
            "độ trễ giao hàng tự nhiên luôn 1 ngày",
            "nhãn chưa được chuyên gia kiểm toán duyệt",
        ],
    }


def write_bench_v2(csv_dir: Path, out: Path) -> dict:
    from revenue_audit.matching.entity_resolution import build_transactions

    b = build(csv_dir)
    errors = check_source_tables(b["tables"])
    if errors:
        raise ValueError("Schema không hợp lệ: " + "; ".join(errors))
    out.mkdir(parents=True, exist_ok=True)
    for name, df in b["tables"].items():
        df.to_csv(out / f"{name}.csv", index=False)
    b["ground_truth"].to_csv(out / "ground_truth.csv", index=False)
    build_transactions(b["tables"]).to_csv(out / "transactions.csv", index=False)
    (out / "manifest.json").write_text(json.dumps(b["manifest"], ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    return b["manifest"]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Sinh RevenueAudit-Bench v2 từ WWI.")
    parser.add_argument("--csv", default="data/raw/wwi/csv")
    parser.add_argument("--out", default="data/bench_v2")
    args = parser.parse_args(argv)
    m = write_bench_v2(Path(args.csv), Path(args.out))
    print(json.dumps({k: m[k] for k in ("n_transactions", "errors", "split_counts",
                                        "error_cell_split_counts")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
