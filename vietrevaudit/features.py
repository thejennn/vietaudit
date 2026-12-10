"""Đặc trưng cấp hóa đơn cho tác vụ T3 (phát hiện sai sót), nhóm theo phương thức chứng cứ.

Không đọc ground truth. Mọi phép thống kê chéo (giá trung vị theo mặt hàng-tháng, mức thuế phổ biến
theo mặt hàng, ...) tính trong từng công ty, không cần nhãn.

Nhóm:
  LEDGER  sổ cái
  EINV    hóa đơn điện tử có cấu trúc (đầu + dòng hàng)
  DOCS    phiếu giao/phiếu nhập trả
  POST    dữ liệu kỳ sau (điều chỉnh, trả hàng) - tương ứng thủ tục "sự kiện sau ngày khóa sổ"
  MASTER  danh mục khách hàng và thanh toán
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import valid_mst

GROUPS = {
    "LEDGER": ["n_rev_entries", "has_711", "ledger_rev_ratio", "ledger_dev_rel", "posting_lag", "posting_spread",
               "ledger_has_ref", "n_entries"],
    "EINV": ["log_amount", "is_credit", "is_retail", "n_lines", "line_incons", "tax_incons", "vat_rate_dev",
             "unit_price_dev", "kw_disposal", "kw_advance", "month", "day", "year_end", "same_cust_amt_7d",
             "same_lines_10d", "max_vat_rate", "min_vat_rate"],
    "DOCS": ["has_delivery", "dlv_confirmed", "dlv_lag", "confirm_lag", "dlv_cross_year", "confirm_cross_year",
             "receiver_mismatch", "qty_mismatch"],
    "POST": ["credit_frac", "days_to_credit", "has_return", "credit_next_year", "n_credits"],
    "MASTER": ["cust_age_days", "mst_invalid", "related_party", "cust_paid_ratio", "cust_log_n", "name_sim_max",
               "amt_vs_cust_median", "inv_paid_ratio"],
}
ALL = [f for g in GROUPS.values() for f in g]


def _d(s):
    return pd.to_datetime(s, errors="coerce")


def load(path: Path) -> dict[str, pd.DataFrame]:
    p = Path(path)
    t = {k: pd.read_csv(p / f"{k}.csv", dtype={"invoice_no": str, "invoice_ref": str, "buyer_tax_code": str,
                                               "tax_code": str})
         for k in ("invoices", "lines", "deliveries", "ledger", "payments", "customers", "ground_truth")}
    return t


def build(t: dict[str, pd.DataFrame]) -> pd.DataFrame:
    inv = t["invoices"].copy()
    inv["d"] = _d(inv["invoice_date"])
    inv["retail"] = inv["retail"].astype(str).str.lower().eq("true")
    f = pd.DataFrame({"invoice_id": inv["invoice_id"], "company": inv["company"]})
    amt = inv["amount_vnd"].astype(float)
    absamt = amt.abs().clip(lower=1)

    # ---------------- LEDGER
    led = t["ledger"].copy()
    rev = led[led["account"].astype(str).isin(["511", "711"])]
    g = rev.groupby("invoice_id")
    f["n_rev_entries"] = inv["invoice_id"].map(g.size()).fillna(0)
    f["has_711"] = inv["invoice_id"].map(rev[rev["account"].astype(str) == "711"].groupby("invoice_id").size()).fillna(0).gt(0).astype(float)
    rev_sum = inv["invoice_id"].map(g["amount_vnd"].sum()).fillna(0)
    f["ledger_rev_ratio"] = np.where(amt > 0, rev_sum / absamt, 0)
    one = inv["invoice_id"].map(g["amount_vnd"].first()).fillna(0)
    f["ledger_dev_rel"] = np.where(amt > 0, (one - amt).abs() / absamt, 0)
    pdate = _d(rev["posting_date"])
    rev = rev.assign(pd_=pdate)
    gp = rev.groupby("invoice_id")["pd_"]
    f["posting_lag"] = (inv["invoice_id"].map(gp.min()) - inv["d"]).dt.days.fillna(0)
    f["posting_spread"] = (inv["invoice_id"].map(gp.max()) - inv["invoice_id"].map(gp.min())).dt.days.fillna(0)
    f["ledger_has_ref"] = inv["invoice_id"].map(rev.assign(r=rev["invoice_ref"].notna()).groupby("invoice_id")["r"].mean()).fillna(0)
    f["n_entries"] = inv["invoice_id"].map(led.groupby("invoice_id").size()).fillna(0)

    # ---------------- EINV
    ln = t["lines"].copy()
    ln["d"] = ln["invoice_id"].map(dict(zip(inv["invoice_id"], inv["d"])))
    ln["company"] = ln["invoice_id"].map(dict(zip(inv["invoice_id"], inv["company"])))
    ln["calc"] = ln["qty"].astype(float) * ln["unit_price"].astype(float)
    ln["incons"] = (ln["calc"] - ln["line_amount"]).abs() / ln["line_amount"].abs().clip(lower=1)
    pos = ln["line_amount"] > 0
    ln["tax_exp"] = ln["line_amount"] * ln["vat_rate"].fillna(0) / 100
    gl = ln.groupby("invoice_id")
    f["n_lines"] = inv["invoice_id"].map(gl.size()).fillna(0)
    f["line_incons"] = inv["invoice_id"].map(ln[pos].groupby("invoice_id")["incons"].max()).fillna(0).clip(upper=5)
    tax_exp = inv["invoice_id"].map(gl["tax_exp"].sum()).fillna(0)
    f["tax_incons"] = np.where(amt > 0, (inv["tax_vnd"] - tax_exp).abs() / absamt, 0)
    lp = ln[pos].copy()
    mode_rate = lp.groupby(["company", "product"])["vat_rate"].agg(lambda s: s.mode().iloc[0])
    lp["rate_mode"] = [mode_rate.get((c, p), r) for c, p, r in zip(lp["company"], lp["product"], lp["vat_rate"])]
    lp["rate_dev"] = (lp["vat_rate"] != lp["rate_mode"]).astype(float)
    # Ngành nhiên liệu dùng cả 8% và 10% cho cùng mặt hàng: độ lệch so với mode chỉ có ý nghĩa nếu mức khác cả hai.
    seen = lp.groupby(["company", "product"])["vat_rate"].agg(lambda s: set(s.value_counts()[s.value_counts() >= 0.1 * len(s)].index))
    lp["rate_dev"] = [float(r not in seen.get((c, p), {r})) for c, p, r in zip(lp["company"], lp["product"], lp["vat_rate"])]
    f["vat_rate_dev"] = inv["invoice_id"].map(lp.groupby("invoice_id")["rate_dev"].max()).fillna(0)
    lp["ym"] = lp["d"].dt.to_period("M")
    med = lp.groupby(["company", "product", "ym"])["unit_price"].transform("median")
    lp["pdev"] = np.log(lp["unit_price"].astype(float).clip(lower=1) / med.clip(lower=1))
    f["unit_price_dev"] = inv["invoice_id"].map(lp.groupby("invoice_id")["pdev"].agg(lambda s: s.iloc[np.argmax(np.abs(s.to_numpy()))])).fillna(0)
    prod_text = gl["product"].agg(lambda s: " ".join(map(str, s))).str.lower()
    pt = inv["invoice_id"].map(prod_text).fillna("")
    f["kw_disposal"] = pt.str.contains("thanh lý|phế liệu").astype(float)
    f["kw_advance"] = pt.str.contains("ứng trước|tạm ứng").astype(float)
    f["max_vat_rate"] = inv["invoice_id"].map(gl["vat_rate"].max()).fillna(0)
    f["min_vat_rate"] = inv["invoice_id"].map(gl["vat_rate"].min()).fillna(0)
    f["log_amount"] = np.log10(absamt)
    f["is_credit"] = (amt < 0).astype(float)
    f["is_retail"] = inv["retail"].astype(float)
    f["month"] = inv["d"].dt.month
    f["day"] = inv["d"].dt.day
    f["year_end"] = ((inv["d"].dt.month == 12) & (inv["d"].dt.day >= 15)).astype(float)
    # trùng: cùng khách + cùng số tiền trong ±7 ngày; cùng tập dòng hàng trong ±10 ngày
    f["same_cust_amt_7d"] = _near_dupes(inv, ["company", "customer_id", "amount_vnd"], 7)
    sig = gl.apply(lambda x: "|".join(sorted(f"{p}:{q}:{u}" for p, q, u in zip(x["product"], x["qty"], x["unit_price"]))))
    inv["_sig"] = inv["invoice_id"].map(sig)
    f["same_lines_10d"] = _near_dupes(inv, ["company", "customer_id", "_sig"], 10)

    # ---------------- DOCS
    dl = t["deliveries"].copy()
    out = dl[dl["kind"] == "out"].drop_duplicates("invoice_id").set_index("invoice_id")
    ret = dl[dl["kind"] == "return"]
    has = inv["invoice_id"].isin(out.index)
    f["has_delivery"] = has.astype(float)
    conf = inv["invoice_id"].map(out["confirmed"].astype(str).str.lower().eq("true"))
    f["dlv_confirmed"] = conf.fillna(False).astype(float)
    dd = _d(inv["invoice_id"].map(out["delivery_date"]))
    cd = _d(inv["invoice_id"].map(out["confirm_date"]))
    f["dlv_lag"] = (dd - inv["d"]).dt.days.fillna(0)
    f["confirm_lag"] = (cd - inv["d"]).dt.days.fillna(0)
    f["dlv_cross_year"] = (has & (dd.dt.year > inv["d"].dt.year)).astype(float)
    f["confirm_cross_year"] = (has & (cd.dt.year > inv["d"].dt.year)).astype(float)
    f["receiver_mismatch"] = (has & (inv["invoice_id"].map(out["receiver"]) != inv["buyer_name"])).astype(float)
    qty_tot = inv["invoice_id"].map(gl["qty"].sum()).fillna(0)
    q = inv["invoice_id"].map(out["qty_total"]).astype(float)
    f["qty_mismatch"] = np.where(has, (q - qty_tot).abs() / qty_tot.clip(lower=1), 0)

    # ---------------- POST (kỳ sau)
    cr = inv[inv["adjusts_invoice_id"].notna()].copy()
    cr["orig_d"] = cr["adjusts_invoice_id"].map(dict(zip(inv["invoice_id"], inv["d"])))
    gc = cr.groupby("adjusts_invoice_id")
    f["credit_frac"] = np.where(amt > 0, inv["invoice_id"].map(gc["amount_vnd"].sum()).fillna(0).abs() / absamt, 0)
    f["n_credits"] = inv["invoice_id"].map(gc.size()).fillna(0)
    f["days_to_credit"] = (inv["invoice_id"].map(gc["d"].min()) - inv["d"]).dt.days.fillna(-1)
    f["credit_next_year"] = (inv["invoice_id"].map(gc["d"].max()).dt.year > inv["d"].dt.year).fillna(False).astype(float)
    ret_for = set(ret["invoice_id"])
    has_ret = cr.assign(r=cr["invoice_id"].isin(ret_for)).groupby("adjusts_invoice_id")["r"].any()
    f["has_return"] = inv["invoice_id"].map(has_ret).fillna(False).astype(float)

    # ---------------- MASTER + thanh toán
    cu = t["customers"].set_index("customer_id")
    created = _d(inv["customer_id"].map(cu["created_date"]))
    f["cust_age_days"] = (inv["d"] - created).dt.days.fillna(9999)
    f["mst_invalid"] = [float(not inv_r and not valid_mst(str(m).zfill(10))) if isinstance(m, str) else 0.0
                        for m, inv_r in zip(inv["buyer_tax_code"], inv["retail"])]
    f["related_party"] = inv["customer_id"].map(cu["is_related_party"].astype(str).str.lower().eq("true")).fillna(False).astype(float)
    pay = t["payments"]
    paid = pay.groupby("customer_id")["amount_vnd"].sum()
    billed = inv[inv["amount_vnd"] > 0].groupby("customer_id")["total_vnd"].sum()
    f["cust_paid_ratio"] = inv["customer_id"].map(paid / billed).fillna(0).clip(upper=3)
    f["cust_log_n"] = np.log2(inv["customer_id"].map(inv["customer_id"].value_counts()).fillna(1))
    f["name_sim_max"] = inv["customer_id"].map(_name_sim(t["customers"])).fillna(0)
    cm = inv[amt > 0].groupby("customer_id")["amount_vnd"].median()
    f["amt_vs_cust_median"] = np.log10(absamt / inv["customer_id"].map(cm).fillna(absamt).clip(lower=1))
    by_ref = pay.dropna(subset=["invoice_ref"]).groupby(["company", "invoice_ref"])["amount_vnd"].sum()
    f["inv_paid_ratio"] = [by_ref.get((c, n), np.nan) / tt if tt > 0 else 0
                           for c, n, tt in zip(inv["company"], inv["invoice_no"], inv["total_vnd"])]
    f["inv_paid_ratio"] = f["inv_paid_ratio"].fillna(-1).clip(upper=3)
    return f


def _near_dupes(inv: pd.DataFrame, keys: list[str], days: int) -> np.ndarray:
    out = np.zeros(len(inv))
    sub = inv[inv["customer_id"].notna() & (inv["amount_vnd"] > 0)]
    for _, grp in sub.groupby(keys):
        if len(grp) < 2:
            continue
        d = grp["d"].to_numpy()
        for idx, di in zip(grp.index, d):
            out[idx] = ((np.abs((d - di) / np.timedelta64(1, "D")) <= days).sum() - 1)
    return out


def _name_sim(customers: pd.DataFrame) -> pd.Series:
    from rapidfuzz import fuzz, process
    res = {}
    for _, g in customers.groupby("company"):
        names = g["name"].tolist()
        ids = g["customer_id"].tolist()
        for k, (i, n) in enumerate(zip(ids, names)):
            others = names[:k] + names[k + 1:]
            best = process.extractOne(n, others, scorer=fuzz.ratio) if others else None
            res[i] = best[1] / 100 if best else 0.0
    return pd.Series(res)
