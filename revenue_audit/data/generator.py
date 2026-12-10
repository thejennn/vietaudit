"""Sinh bộ dữ liệu tổng hợp RevenueAudit-Bench v1 (generator v1).

Không dùng Wide World Importers: toàn bộ dữ liệu sinh bằng numpy/pandas với seed,
schema theo docs/SCHEMA.md.

Quy trình:
1. Sinh n chuỗi giao dịch hợp lệ: đơn hàng -> giao hàng (0-5 ngày, cùng kỳ) đã xác
   nhận -> hóa đơn (vài ngày sau giao) -> bút toán TK 511 và 131 cùng ngày ghi sổ
   -> đôi khi có thanh toán. Ngày phân bố có đuôi cuối kỳ (tháng 12 nhiều hơn).
2. Inject lỗi có cấu trúc (mỗi mã lỗi có pattern A cho train/val và pattern B cho test).
   Ground truth được gán NGAY LÚC inject (không suy ra từ dữ liệu).
3. Nhóm "hợp lệ khó" (is_error=False): giao dịch cuối kỳ giao đúng kỳ và cặp hóa
   đơn trả góp cùng khách hàng, cùng số tiền nhưng khác ngày, khác số hóa đơn.
4. Ghép giao dịch (transactions.csv): nối exact theo khóa chuẩn, KHÔNG fuzzy, vì chưa
   có module matching. txn_id = "TX" + số thứ tự đơn hàng (1:1 trong v1).
   Hóa đơn -> phiếu giao qua order_id; hóa đơn -> bút toán 511 qua
   (invoice_no, customer_id, amount_vnd). Khớp duy nhất: match_confidence=1.0;
   khớp nhiều ứng viên (bút toán ghi trùng): 0.5 (tính ra từ join).
   Không còn giá trị gán ngẫu nhiên (v1.1 bỏ match_confidence=0.6 mô phỏng).
   Ghép thật theo dữ liệu nằm ở revenue_audit/matching/entity_resolution.py.

Chia split (ground_truth.split):
- Pattern A (REV-*, variant A): train/val, khoảng 75/25.
- Pattern B (variant B): test; ngoại lệ duy nhất là lỗi REV-CUT-01 nằm trong cửa sổ
  yearend thì vào yearend (B1 gần như toàn bộ nằm trong cửa sổ; B2 luôn vào test).
- Hợp lệ (kể cả hợp lệ khó): yearend nếu nằm trong cửa sổ 25/12 - 05/01,
  còn lại train/val/test theo 75/10/15.
Cửa sổ yearend là holdout cut-off, tách khỏi test; mọi giao dịch có đúng một split.
Mặc định n = 4000 (mỗi ô mã x biến thể ~50 mẫu, tổng lỗi ~7.5%).

Phần ghi chú cho SCHEMA (không sửa docs/SCHEMA.md):
- Nhóm hợp lệ khó không có cột riêng trong ground_truth; danh sách txn_id được ghi
  vào manifest.json.
- Nhãn phân nhóm con (A1/A2/B1/B2...) cũng chỉ nằm trong manifest.json.

Cách dùng:
    python -m revenue_audit.data.generator --seed 42 --n 4000 --out data/bench
"""

from __future__ import annotations

import argparse
import calendar
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from revenue_audit.data.calibrate import load_calibration

GENERATOR_VERSION = "v1.1"
YEAR_START = date(2026, 1, 1)
YEAR_END = date(2026, 12, 31)
WINDOW_START = date(2026, 12, 25)
WINDOW_END = date(2027, 1, 5)
REGIONS = ["Miền Bắc", "Miền Trung", "Miền Nam", "Tây Nguyên", "Đồng bằng sông Cửu Long"]
ERROR_CODES = ("REV-CUT-01", "REV-DUP-01", "REV-EXI-01")
ASSERTIONS = {
    "REV-CUT-01": "Đúng kỳ; Phát sinh",
    "REV-DUP-01": "Chính xác; Phát sinh",
    "REV-EXI-01": "Phát sinh; Hiện hữu",
}
LAG_VALS = [0, 1, 2, 3, 4, 5]
LAG_P = [0.15, 0.25, 0.25, 0.15, 0.12, 0.08]
INV_VALS = [0, 1, 2, 3, 5]
INV_P = [0.30, 0.30, 0.20, 0.12, 0.08]
TRAIN_FRAC_A = 0.75
CAL = load_calibration()  # phân vị số tiền và tỷ lệ thuế 8% lấy từ dữ liệu thật (tổng hợp)

TABLE_COLUMNS = {
    "customers": ["customer_id", "name", "region"],
    "sales_orders": ["order_id", "customer_id", "order_date", "contract_id"],
    "invoices": ["invoice_no", "customer_id", "order_id", "invoice_date",
                 "amount_vnd", "tax_vnd", "status"],
    "delivery_notes": ["delivery_id", "order_id", "invoice_no", "delivery_date",
                       "confirmed", "confirm_date"],
    "ledger_entries": ["entry_id", "account", "invoice_no", "customer_id",
                       "posting_date", "amount_vnd", "description"],
    "payments": ["payment_id", "customer_id", "invoice_no", "pay_date", "amount_vnd"],
}
TRANSACTION_COLUMNS = ["txn_id", "invoice_no", "delivery_id", "entry_id", "customer_id",
                       "invoice_date", "delivery_date", "posting_date", "amount_vnd",
                       "match_confidence"]
GROUND_TRUTH_COLUMNS = ["txn_id", "is_error", "error_code", "variant", "assertion",
                        "misstatement_vnd", "split"]

SUBTYPE_DESCRIPTIONS = {
    "REV-CUT-01/A1": "hóa đơn cuối năm (26-31/12), giao hàng sang năm sau",
    "REV-CUT-01/A2": "hóa đơn lệch sau ngày giao trên 30 ngày",
    "REV-CUT-01/B1": "bút toán 511 ghi trước ngày giao (hóa đơn cuối năm)",
    "REV-CUT-01/B2": "hóa đơn trước ngày giao trên 30 ngày",
    "REV-DUP-01/A1": "hai hóa đơn trùng số hóa đơn",
    "REV-DUP-01/A2": "bút toán 511 ghi trùng hai lần",
    "REV-DUP-01/B1": "trùng khách hàng + số tiền + ngày, khác số hóa đơn",
    "REV-DUP-01/B2": "bút toán 511 ghi trùng hai lần",
    "REV-EXI-01/A1": "có hóa đơn nhưng không có phiếu giao",
    "REV-EXI-01/B1": "có phiếu giao nhưng chưa xác nhận (confirmed=False)",
}


def _iso(d):
    return d.isoformat() if d is not None else None


def _order_day_distribution():
    """Trọng số ngày đặt hàng: tháng 12 gấp 2.5 lần, 10 ngày cuối tháng 12 gấp thêm 2 lần."""
    days = [YEAR_START + timedelta(k) for k in range((YEAR_END - YEAR_START).days + 1)]
    w = np.empty(len(days))
    for k, d in enumerate(days):
        w[k] = (2.5 if d.month == 12 else 1.0) / calendar.monthrange(d.year, d.month)[1]
        if d.month == 12 and d.day >= 22:
            w[k] *= 2.0
    return days, w / w.sum()


def _make_customers(rng, n_customers):
    rows, contracts = [], {}
    for k in range(n_customers):
        cid = f"C{k + 1:04d}"
        rows.append({"customer_id": cid, "name": f"Khách hàng {k + 1:04d}",
                     "region": REGIONS[int(rng.integers(len(REGIONS)))]})
        n_contract = int(rng.integers(1, 4))
        contracts[cid] = [f"HD{k + 1:04d}-{j + 1}" for j in range(n_contract)]
    return pd.DataFrame(rows, columns=TABLE_COLUMNS["customers"]), contracts


def _sample_amount(rng):
    """Số tiền theo phân vị thật (calibration.json), nội suy tuyến tính giữa các phân vị."""
    return int(round(np.interp(float(rng.random()), CAL["amount_grid"], CAL["amount_quantiles_vnd"])))


def _new_chain(i, customer_id, contract_id, amount, tax_rate):
    return {
        "i": i, "customer_id": customer_id, "contract_id": contract_id,
        "amount": amount, "tax_rate": tax_rate, "tax": int(round(amount * tax_rate)),
        "order_date": None, "delivery_date": None, "delivery_missing": False,
        "invoice_date": None, "confirmed": False, "confirm_date": None,
        "invoice_no": f"INV{i + 1:06d}", "dup_ledger": False, "payments": [],
        "error_code": None, "variant": None, "subtype": None,
        "hard_group": None, "split": None,
    }


def _fill_valid(c, rng, order):
    """Giao hàng 0-5 ngày, hóa đơn sau giao vài ngày, đã xác nhận; kẹp trong năm 2026."""
    left = (YEAR_END - order).days
    lag = min(int(rng.choice(LAG_VALS, p=LAG_P)), left)
    inv_lag = min(int(rng.choice(INV_VALS, p=INV_P)), left - lag)
    conf_lag = min(int(rng.choice([0, 1], p=[0.7, 0.3])), left - lag)
    c["order_date"] = order
    c["delivery_date"] = order + timedelta(days=lag)
    c["delivery_missing"] = False
    c["invoice_date"] = c["delivery_date"] + timedelta(days=inv_lag)
    c["confirmed"] = True
    c["confirm_date"] = c["delivery_date"] + timedelta(days=conf_lag)


# ---- Injection handlers (gán lỗi tại thời điểm inject) -------------------------

def _inj_cut_a1(c, rng):
    order = date(2026, 12, int(rng.integers(18, 25)))
    inv = date(2026, 12, int(rng.integers(26, 32)))
    dlv = date(2027, 1, 1) + timedelta(days=int(rng.integers(1, 10)))
    c.update(order_date=order, invoice_date=inv, delivery_date=dlv,
             delivery_missing=False, confirmed=True, confirm_date=dlv)


def _inj_cut_a2(c, rng, base_order):
    _fill_valid(c, rng, base_order)
    c["invoice_date"] = c["delivery_date"] + timedelta(days=int(rng.integers(31, 46)))


def _inj_cut_b1(c, rng):
    inv = date(2026, 12, int(rng.integers(22, 32)))
    order = inv - timedelta(days=int(rng.integers(2, 7)))
    dlv = inv + timedelta(days=int(rng.integers(3, 13)))
    c.update(order_date=order, invoice_date=inv, delivery_date=dlv,
             delivery_missing=False, confirmed=True, confirm_date=dlv)


def _inj_cut_b2(c, rng):
    order = YEAR_START + timedelta(days=int(rng.integers(0, 240)))
    inv = order + timedelta(days=int(rng.integers(0, 4)))
    dlv = inv + timedelta(days=int(rng.integers(31, 51)))
    c.update(order_date=order, invoice_date=inv, delivery_date=dlv,
             delivery_missing=False, confirmed=True, confirm_date=dlv)


def _inj_exi_a1(c, rng):
    left = (YEAR_END - c["order_date"]).days
    c["invoice_date"] = c["order_date"] + timedelta(days=min(int(rng.integers(1, 8)), left))
    c.update(delivery_date=None, delivery_missing=True, confirmed=False, confirm_date=None)


def _inj_exi_b1(c, rng):
    c.update(confirmed=False, confirm_date=None)


def _inj_dup_a1(c, donor):
    c["invoice_no"] = donor["invoice_no"]


def _inj_dup_ledger(c):
    c["dup_ledger"] = True


def _inj_dup_b1(c, donor):
    for k in ("customer_id", "contract_id", "amount", "tax", "order_date",
              "delivery_date", "invoice_date", "confirmed", "confirm_date"):
        c[k] = donor[k]


def _inj_installment(victim, donor, rng):
    victim.update(customer_id=donor["customer_id"], contract_id=donor["contract_id"],
                  amount=donor["amount"], tax=donor["tax"])
    order = donor["order_date"] + timedelta(days=int(rng.integers(30, 61)))
    _fill_valid(victim, rng, order)
    victim["hard_group"] = "installment"
    donor["hard_group"] = "installment"


def generate(seed=42, n=4000, error_rate=0.075, installment_rate=0.03, n_customers=None):
    """Sinh toàn bộ bộ dữ liệu. Trả về dict gồm tables, transactions, ground_truth, manifest."""
    if n < 400:
        raise ValueError("n phải >= 400 để đủ mẫu cho các nhóm lỗi và hợp lệ khó")
    rng = np.random.default_rng(seed)
    n_customers = n_customers or max(50, n // 25)
    k_cell = max(1, round(error_rate * n / 6))  # số mẫu mỗi (mã lỗi x biến thể)
    n_inst = max(1, round(installment_rate * n))

    customers, contracts = _make_customers(rng, n_customers)
    cust_ids = customers["customer_id"].tolist()
    cust_p = 1.0 / np.arange(1, n_customers + 1) ** 0.8
    cust_p /= cust_p.sum()
    days, day_p = _order_day_distribution()

    chains = []
    for i in range(n):
        cid = cust_ids[int(rng.choice(n_customers, p=cust_p))]
        contract = contracts[cid][int(rng.integers(len(contracts[cid])))]
        amount = _sample_amount(rng)
        rate = 0.08 if rng.random() < CAL["vat_8_share"] else 0.10
        c = _new_chain(i, cid, contract, amount, rate)
        _fill_valid(c, rng, days[int(rng.choice(len(days), p=day_p))])
        chains.append(c)

    # Phân vai: chọn chỉ số theo hoán vị ngẫu nhiên, không trùng nhau.
    pool = [int(x) for x in rng.permutation(n)]
    used = set()

    def pick(k, pred=None):
        out = []
        for j in pool:
            if j in used or (pred is not None and not pred(chains[j])):
                continue
            used.add(j)
            out.append(j)
            if len(out) == k:
                return out
        raise RuntimeError("không đủ chuỗi để phân vai, hãy tăng n")

    cut_a1 = (k_cell + 1) // 2
    cut_a2 = k_cell - cut_a1
    # B1 (hóa đơn cuối năm) gần như luôn nằm trong cửa sổ yearend -> ít hơn để B2 (trong test) đủ >= 30.
    cut_b1 = round(0.4 * k_cell)
    cut_b2 = k_cell - cut_b1
    dup_a1 = round(0.7 * k_cell)
    dup_a2 = k_cell - dup_a1
    dup_b1 = round(0.7 * k_cell)
    dup_b2 = k_cell - dup_b1

    def tag(j, code, variant, sub):
        chains[j].update(error_code=code, variant=variant, subtype=f"{code}/{sub}")

    for j in pick(cut_a1):
        _inj_cut_a1(chains[j], rng); tag(j, "REV-CUT-01", "A", "A1")
    for j in pick(cut_a2):
        _inj_cut_a2(chains[j], rng, chains[j]["order_date"]); tag(j, "REV-CUT-01", "A", "A2")
    for j in pick(cut_b1):
        _inj_cut_b1(chains[j], rng); tag(j, "REV-CUT-01", "B", "B1")
    for j in pick(cut_b2):
        _inj_cut_b2(chains[j], rng); tag(j, "REV-CUT-01", "B", "B2")

    dup_a1_victims = pick(dup_a1)
    dup_a2_victims = pick(dup_a2)
    dup_b1_victims = pick(dup_b1)
    dup_b2_victims = pick(dup_b2)
    dup_a1_donors = pick(dup_a1)
    dup_b1_donors = pick(dup_b1)
    for v, d in zip(dup_a1_victims, dup_a1_donors):
        _inj_dup_a1(chains[v], chains[d]); tag(v, "REV-DUP-01", "A", "A1")
    for v in dup_a2_victims:
        _inj_dup_ledger(chains[v]); tag(v, "REV-DUP-01", "A", "A2")
    for v, d in zip(dup_b1_victims, dup_b1_donors):
        _inj_dup_b1(chains[v], chains[d]); tag(v, "REV-DUP-01", "B", "B1")
    for v in dup_b2_victims:
        _inj_dup_ledger(chains[v]); tag(v, "REV-DUP-01", "B", "B2")

    for j in pick(k_cell):
        _inj_exi_a1(chains[j], rng); tag(j, "REV-EXI-01", "A", "A1")
    for j in pick(k_cell):
        _inj_exi_b1(chains[j], rng); tag(j, "REV-EXI-01", "B", "B1")

    inst_donors = pick(n_inst, pred=lambda c: c["order_date"] <= date(2026, 9, 30))
    inst_victims = pick(n_inst)
    for v, d in zip(inst_victims, inst_donors):
        _inj_installment(chains[v], chains[d], rng)

    for c in chains:
        if c["error_code"] is None and c["hard_group"] is None and c["invoice_date"] >= WINDOW_START:
            c["hard_group"] = "yearend_ontime"

    # Thanh toán (một phần hóa đơn), tính sau khi đã inject để dùng số hóa đơn cuối cùng.
    for c in chains:
        total = c["amount"] + c["tax"]
        if rng.random() < 0.6:
            if rng.random() < 0.7:
                c["payments"] = [(c["invoice_date"] + timedelta(days=int(rng.integers(5, 91))), total)]
            else:
                first = int(round(total * float(rng.uniform(0.3, 0.7))))
                d1 = c["invoice_date"] + timedelta(days=int(rng.integers(5, 60)))
                d2 = d1 + timedelta(days=int(rng.integers(5, 60)))
                c["payments"] = [(d1, first), (d2, total - first)]

    tables = _build_source_tables(chains, customers)
    transactions = _build_transactions(tables, rng)
    ground_truth = _build_ground_truth(chains, rng)

    error_subtypes = {f"TX{c['i'] + 1:06d}": c["subtype"] for c in chains if c["error_code"]}
    hard = {
        "installment": [f"TX{c['i'] + 1:06d}" for c in chains if c["hard_group"] == "installment"],
        "yearend_ontime": [f"TX{c['i'] + 1:06d}" for c in chains if c["hard_group"] == "yearend_ontime"],
    }
    n_err = int(ground_truth["is_error"].sum())
    manifest = {
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "year": 2026,
        "n_transactions": n,
        "n_customers": n_customers,
        "error_rate_target": error_rate,
        "error_rate_actual": round(n_err / n, 4),
        "per_cell_target": k_cell,
        "rows": {name: len(df) for name, df in tables.items()},
        "rows_transactions": len(transactions),
        "rows_ground_truth": len(ground_truth),
        "split_counts": {k: int(v) for k, v in ground_truth["split"].value_counts().sort_index().items()},
        "error_cell_split_counts": _cell_split_counts(ground_truth),
        "error_subtypes": error_subtypes,
        "subtype_descriptions": SUBTYPE_DESCRIPTIONS,
        "hard_valid_txn_ids": hard,
        "source_note": "Dữ liệu tổng hợp numpy/pandas, không dùng Wide World Importers.",
        "calibration": {
            "source": CAL["source"],
            "n_named_invoices": CAL["n_named_invoices"],
            "vat_8_share": CAL["vat_8_share"],
            "amount_quantiles_p10_p50_p90": [CAL["amount_quantiles_vnd"][i] for i in (10, 50, 90)],
        },
        "not_calibrated": ["độ trễ giao hàng - hóa đơn", "tỷ lệ lỗi injection", "cấu trúc phiếu giao"],
        "removed_v1_1": ["match_confidence=0.6 gán ngẫu nhiên (đã bỏ; confidence chỉ theo số ứng viên khớp)"],
    }
    return {"tables": tables, "transactions": transactions,
            "ground_truth": ground_truth, "manifest": manifest}


def _build_source_tables(chains, customers):
    orders, invoices, deliveries, ledger, payments = [], [], [], [], []
    seq_entry = 0
    seq_pay = 0
    for c in chains:
        i = c["i"] + 1
        order_id = f"SO{i:06d}"
        orders.append([order_id, c["customer_id"], _iso(c["order_date"]), c["contract_id"]])
        invoices.append([c["invoice_no"], c["customer_id"], order_id, _iso(c["invoice_date"]),
                         c["amount"], c["tax"], "issued"])
        deliveries.append([f"DN{i:06d}", order_id,
                           None if c["delivery_missing"] else c["invoice_no"],
                           _iso(c["delivery_date"]), bool(c["confirmed"]), _iso(c["confirm_date"])])
        rev = {"entry_id": None, "account": "511", "invoice_no": c["invoice_no"],
               "customer_id": c["customer_id"], "posting_date": _iso(c["invoice_date"]),
               "amount_vnd": c["amount"], "description": f"Doanh thu bán hàng {c['invoice_no']}"}
        recv = dict(rev, account="131", amount_vnd=c["amount"] + c["tax"],
                    description=f"Phải thu khách hàng {c['invoice_no']}")
        rows = [rev, recv] + ([dict(rev)] if c["dup_ledger"] else [])
        for r in rows:
            seq_entry += 1
            r["entry_id"] = f"LE{seq_entry:07d}"
            ledger.append([r[k] for k in TABLE_COLUMNS["ledger_entries"]])
        for pay_date, amt in c["payments"]:
            seq_pay += 1
            payments.append([f"PM{seq_pay:07d}", c["customer_id"], c["invoice_no"], _iso(pay_date), amt])

    return {
        "customers": customers,
        "sales_orders": pd.DataFrame(orders, columns=TABLE_COLUMNS["sales_orders"]),
        "invoices": pd.DataFrame(invoices, columns=TABLE_COLUMNS["invoices"]),
        "delivery_notes": pd.DataFrame(deliveries, columns=TABLE_COLUMNS["delivery_notes"]),
        "ledger_entries": pd.DataFrame(ledger, columns=TABLE_COLUMNS["ledger_entries"]),
        "payments": pd.DataFrame(payments, columns=TABLE_COLUMNS["payments"]),
    }


def _build_transactions(tables, rng):
    """Ghép invoice -> delivery (order_id) và invoice -> ledger 511 (invoice_no, customer, amount).

    Nối exact, không fuzzy. Xem docstring module.
    """
    inv = tables["invoices"].copy()
    inv["txn_id"] = "TX" + inv["order_id"].str[2:]
    dn = tables["delivery_notes"][["order_id", "delivery_id", "delivery_date"]]
    t = inv.merge(dn, on="order_id", how="left", validate="one_to_one")
    t.loc[t["delivery_date"].isna(), "delivery_id"] = None

    led = tables["ledger_entries"]
    l511 = led.loc[led["account"] == "511",
                   ["entry_id", "invoice_no", "customer_id", "amount_vnd", "posting_date"]]
    m = t[["txn_id", "invoice_no", "customer_id", "amount_vnd"]].merge(
        l511, on=["invoice_no", "customer_id", "amount_vnd"], how="left")
    m = m.sort_values(["txn_id", "entry_id"], na_position="last")
    cnt = m.groupby("txn_id")["entry_id"].count()
    first = m.drop_duplicates("txn_id", keep="first").set_index("txn_id")

    t = t.set_index("txn_id")
    if (cnt.reindex(t.index) == 0).any():
        raise RuntimeError("có hóa đơn không khớp bút toán 511")
    t["entry_id"] = first["entry_id"].reindex(t.index)
    t["posting_date"] = first["posting_date"].reindex(t.index)
    # Confidence chỉ phụ thuộc số ứng viên khớp đúng khóa (không gán ngẫu nhiên).
    t["match_confidence"] = np.where(cnt.reindex(t.index).to_numpy() == 1, 1.0, 0.5)
    out = t.reset_index()[TRANSACTION_COLUMNS]
    return out.sort_values("txn_id").reset_index(drop=True)


def _in_window(c):
    if c["invoice_date"] >= WINDOW_START:
        return True
    d = c["delivery_date"]
    return d is not None and WINDOW_START <= d <= WINDOW_END


def _cell_split_counts(gt):
    """Đếm lỗi theo ô 'mã/biến thể' x split, dùng cho manifest."""
    err = gt[gt["is_error"]]
    out = {}
    for (code, variant, split), cnt in err.groupby(["error_code", "variant", "split"]).size().items():
        out.setdefault(f"{code}/{variant}", {})[split] = int(cnt)
    return out


def _build_ground_truth(chains, rng):
    a_err = [c for c in chains if c["error_code"] and c["variant"] == "A"]
    order = rng.permutation(len(a_err))
    n_train = round(TRAIN_FRAC_A * len(a_err))
    for pos, k in enumerate(order):
        a_err[int(k)]["split"] = "train" if pos < n_train else "val"

    for c in chains:
        if c["error_code"] and c["variant"] == "B":
            # Pattern B chỉ vào test; ngoại lệ duy nhất là lỗi cut-off nằm trong cửa sổ yearend.
            is_cutoff_in_window = c["error_code"] == "REV-CUT-01" and _in_window(c)
            c["split"] = "yearend" if is_cutoff_in_window else "test"
        elif c["error_code"] is None:
            if _in_window(c):
                c["split"] = "yearend"
            else:
                u = rng.random()
                c["split"] = "train" if u < 0.75 else ("val" if u < 0.85 else "test")

    rows = []
    for c in chains:
        is_err = c["error_code"] is not None
        rows.append({
            "txn_id": f"TX{c['i'] + 1:06d}",
            "is_error": bool(is_err),
            "error_code": c["error_code"],
            "variant": c["variant"],
            "assertion": ASSERTIONS[c["error_code"]] if is_err else None,
            "misstatement_vnd": c["amount"] if is_err else 0,
            "split": c["split"],
        })
    return pd.DataFrame(rows, columns=GROUND_TRUTH_COLUMNS).sort_values("txn_id").reset_index(drop=True)


def write_bench(bundle, out_dir):
    """Ghi CSV bảng nguồn, transactions, ground_truth và manifest.json vào out_dir."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in bundle["tables"].items():
        df.to_csv(out / f"{name}.csv", index=False)
    bundle["transactions"].to_csv(out / "transactions.csv", index=False)
    bundle["ground_truth"].to_csv(out / "ground_truth.csv", index=False)
    (out / "manifest.json").write_text(
        json.dumps(bundle["manifest"], ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sinh RevenueAudit-Bench v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n", type=int, default=4000, help="số giao dịch")
    parser.add_argument("--out", default="data/bench")
    parser.add_argument("--error-rate", type=float, default=0.075)
    args = parser.parse_args(argv)
    bundle = generate(seed=args.seed, n=args.n, error_rate=args.error_rate)
    out = write_bench(bundle, args.out)
    m = bundle["manifest"]
    print(f"Đã ghi {out} (generator {m['generator_version']}, seed {m['seed']})")
    for name, rows in m["rows"].items():
        print(f"  {name}: {rows}")
    print(f"  transactions: {m['rows_transactions']}, ground_truth: {m['rows_ground_truth']}")
    print(f"  tỉ lệ lỗi thực tế: {m['error_rate_actual']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
