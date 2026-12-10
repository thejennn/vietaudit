"""VietRevAudit v3: bộ sinh dữ liệu kiểm toán doanh thu đa công ty, đa năm, đa phương thức.

Mỗi công ty-năm sinh ra: danh mục khách hàng (có MST hợp lệ), hóa đơn điện tử (đầu + dòng hàng),
phiếu giao/phiếu nhập trả, sổ cái (511/521/711/3331/131/111), thanh toán. Sau đó tiêm 12 loại sai
sót (errors.py) với 3 mức khó. Ground truth ghi tại lúc tiêm, tách file.

Chia tập (OOD theo thời gian và theo công ty):
  train          công ty in-distribution, năm thứ nhất (85%)
  val            công ty in-distribution, năm thứ nhất (15%)
  test_temporal  công ty in-distribution, năm thứ hai
  test_company   công ty chưa thấy (một cùng ngành, một ngành mới), cả hai năm

    python -m vietrevaudit.generate --scale S --out data/vietrevaudit_v3_S
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .catalog import (BRAND_SYLL, FORMS, INDUSTRIES, PLACES, PRODUCTS, REGIONS, SECTOR_WORDS, SELLERS,
                      mst_check_digit)

VERSION = "3.0"
PROFILE = Path(__file__).with_name("profiles") / "c01_fuel.json"
YEARS = (2024, 2025)

# (mã công ty, ngành, hệ số quy mô, vai trò)
COMPANIES = [
    ("C01", "fuel", 1.8, "in"),  # ở quy mô S xấp xỉ khối lượng công ty thật
    ("C02", "distribution", 1.0, "in"),
    ("C03", "manufacturing", 0.6, "in"),
    ("C04", "construction", 0.5, "in"),
    ("C05", "distribution", 0.8, "ood_company"),   # công ty mới, ngành đã thấy
    ("C06", "pharma", 0.8, "ood_industry"),        # ngành chưa thấy
]
SCALES = {"S": 3000, "M": 30000, "L": 300000}  # số hóa đơn/năm của công ty hệ số 1.0


def load_profile(path: Path = PROFILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Book:
    """Toàn bộ bảng của một công ty (cả hai năm). Các bảng là list[dict] khi sinh, DataFrame khi tiêm."""
    company: str
    industry: str
    customers: list = field(default_factory=list)
    invoices: list = field(default_factory=list)
    lines: list = field(default_factory=list)
    deliveries: list = field(default_factory=list)
    ledger: list = field(default_factory=list)
    payments: list = field(default_factory=list)
    counters: dict = field(default_factory=dict)

    def next_id(self, kind: str) -> str:
        self.counters[kind] = self.counters.get(kind, 0) + 1
        prefix = {"inv": "HD", "dlv": "PX", "gl": "GL", "pay": "PT", "cus": "KH", "ln": "LN"}[kind]
        return f"{self.company}-{prefix}{self.counters[kind]:07d}"


# ---------------------------------------------------------------- khách hàng

def make_mst(rng) -> str:
    while True:
        first9 = "0" + "".join(str(int(x)) for x in rng.integers(0, 10, 8))
        cd = mst_check_digit(first9)
        if cd is not None:
            return first9 + str(cd)


def make_name(rng, industry: str, used: set) -> tuple[str, str]:
    for _ in range(100):
        place = PLACES[rng.integers(len(PLACES))]
        brand = " ".join(BRAND_SYLL[i] for i in rng.choice(len(BRAND_SYLL), 2, replace=False))
        sector = SECTOR_WORDS[industry][rng.integers(len(SECTOR_WORDS[industry]))]
        form = FORMS[rng.choice(len(FORMS), p=[.45, .3, .15, .06, .04])]
        name = f"{form} {sector} {brand}" + (f" {place}" if rng.random() < 0.5 else "")
        if name not in used:
            used.add(name)
            return name, place
    raise RuntimeError("không sinh được tên khách hàng mới")


def fit_sigma(prof: dict, n: int) -> float:
    """Chọn sigma của trọng số log-chuẩn để tỷ trọng doanh thu top 5/10/20% khớp hồ sơ thật."""
    target = prof["customer_concentration"]
    grid = np.arange(1.0, 4.01, 0.1)
    best, best_err = 2.0, 1e9
    for sg in grid:
        errs = []
        for rep in range(20):
            w = np.sort(np.random.default_rng(rep).lognormal(0, sg, n))[::-1]
            cs = np.cumsum(w) / w.sum()
            errs.append(sum(abs(cs[max(0, int(np.ceil(n * p / 100)) - 1)] - target[f"top{p}pct_revenue_share"])
                            for p in (5, 10, 20)))
        if np.mean(errs) < best_err:
            best, best_err = float(sg), float(np.mean(errs))
    return best


def make_customers(book: Book, n: int, rng, terms, sigma: float) -> None:
    used = set()
    # Trọng số doanh thu theo log-chuẩn, sigma hiệu chỉnh theo độ tập trung của hồ sơ thật.
    weights = rng.lognormal(0, sigma, n)
    for k in range(n):
        name, place = make_name(rng, book.industry, used)
        book.customers.append(dict(
            customer_id=book.next_id("cus"), name=name, tax_code=make_mst(rng),
            region=REGIONS[place], province=place,
            created_date=str(date(YEARS[0] - 1, 1, 1) + timedelta(days=int(rng.integers(0, 700)))),
            payment_terms_days=int(rng.choice(np.arange(terms[0], terms[1] + 1, 15))),
            is_related_party=bool(rng.random() < 0.03), weight=float(weights[k]),
            channel="b2b"))


# ---------------------------------------------------------------- hóa đơn

def sample_amount(rng, prof: dict, cfg: dict, retail: bool) -> float:
    hist = np.asarray(prof["amount_hist_retail" if retail else "amount_hist_named"])
    bins = np.asarray(prof["log10_amount_bins"])
    b = rng.choice(len(hist), p=hist / hist.sum())
    x = rng.uniform(bins[b], bins[b + 1])
    center = 6.5
    x = center + (x - center) * cfg["amount_scale"] + cfg["amount_shift"]
    return float(10 ** np.clip(x, 4.0, 11.0))


def sample_dates(rng, n: int, year: int, prof: dict, cfg: dict) -> list[date]:
    mw = np.asarray(cfg["month_weights"] or prof["month_share"], float)
    mw = mw / mw.sum()
    ww = np.asarray(prof["weekday_share"], float)
    out = []
    months = rng.choice(12, size=n, p=mw) + 1
    for m in months:
        start = date(year, m, 1)
        end = date(year + (m == 12), m % 12 + 1, 1)
        days = [start + timedelta(d) for d in range((end - start).days)]
        p = np.array([ww[d.weekday()] for d in days])
        # Lễ Tết và ngày nghỉ: giảm mạnh (mùng 1-5 Tết xấp xỉ đầu-giữa tháng 2).
        out.append(days[rng.choice(len(days), p=p / p.sum())])
    return sorted(out)


def make_lines(rng, industry: str, target: float, month_idx: int, cfg: dict, prof: dict, year: int,
               retail: bool = False) -> list[dict]:
    """Dòng hàng sao cho tổng xấp xỉ `target`. Ngành nhiên liệu bán theo lít lẻ (3 chữ số thập phân) và
    tổng thanh toán thường tròn (khách đổ 500.000đ), như trong hồ sơ thật."""
    prods = PRODUCTS[industry]
    k = int(rng.integers(1, cfg["max_lines"] + 1))
    affordable = [j for j, p in enumerate(prods) if p[2] <= target / k] or [int(np.argmin([p[2] for p in prods]))]
    idx = rng.choice(affordable, size=min(k, len(affordable)), replace=False)
    share = rng.dirichlet(np.ones(len(idx)))
    rshare = cfg["reduced_share"]
    if rshare == "profile":
        rshare = prof["vat_rate_share"].get("8", 0.0)
    inv_rate = (8 if rng.random() < rshare else 10) if rshare is not None else None
    p_round = cfg["round_total"]
    if p_round == "profile":
        p_round = 0.0 if retail else prof["total_round_100k_share_named"]
    out = []
    for j, s in zip(idx, share):
        name, unit, base, vat, reducible = prods[j]
        drift = 1 + 0.04 * np.sin(month_idx / 2.0) + rng.normal(0, 0.01)  # giá biến động theo kỳ
        price = int(round(base * drift, -1 if base < 100_000 else -2))
        rate = inv_rate if (inv_rate is not None and vat == 10) else None
        line_target = target * s
        if len(idx) == 1 and rng.random() < p_round:
            r = rate or (8 if (vat == 10 and reducible and year in (2024, 2025)) else vat)
            total = max(100_000, round(line_target * (1 + r / 100), -5))
            line_target = total / (1 + r / 100)
        if unit == "Lít":
            qty = max(0.001, round(line_target / price, 3))
            amount = int(round(line_target)) if len(idx) == 1 else int(round(qty * price))
        else:
            qty = max(1, int(round(line_target / price)))
            amount = qty * price
        ln = dict(product=name, unit=unit, qty=qty, unit_price=price, line_amount=amount,
                  base_vat=vat, reducible=reducible)
        if rate is not None:
            ln["vat_rate"] = rate
        out.append(ln)
    return out


def vat_rate_for(line: dict, year: int) -> int:
    # Giảm 2% thuế GTGT áp dụng cho các năm 2024-2025 với hàng thuộc diện được giảm.
    return 8 if (line["base_vat"] == 10 and line["reducible"] and year in (2024, 2025)) else line["base_vat"]


def gen_book(company: str, industry: str, size: float, base_n: int, prof: dict, seed: int) -> Book:
    rng = np.random.default_rng(seed)
    cfg = INDUSTRIES[industry]
    book = Book(company, industry)
    book.counters["profile"] = prof
    n_year = max(200, int(base_n * size))
    per_cust = prof["n_invoices_approx"] * (1 - prof["retail_share"]) / prof["n_named_customers_approx"]
    n_cust = max(30, int(n_year / per_cust))
    make_customers(book, n_cust, rng, cfg["terms"], fit_sigma(prof, n_cust))
    retail_share = prof["retail_share"] if cfg["retail_share"] is None else cfg["retail_share"]
    credit_share = cfg["credit_share"] if cfg["credit_share"] is not None else prof["credit_note_share"]
    w = np.array([c["weight"] for c in book.customers])
    w = w / w.sum()
    series_map = {}
    for year in YEARS:
        yy = str(year)[2:]
        series_b2b, series_ret = f"1C{yy}T{company[-2:]}", f"1C{yy}M{company[-2:]}"
        series_map[year] = (series_b2b, series_ret)
        seq = {series_b2b: 0, series_ret: 0}
        for d in sample_dates(rng, n_year, year, prof, cfg):
            retail = rng.random() < retail_share
            cust = None if retail else book.customers[rng.choice(len(book.customers), p=w)]
            target = sample_amount(rng, prof, cfg, retail)
            series = series_ret if retail else series_b2b
            seq[series] += 1
            add_invoice(book, rng, year, d, cust, target, series, f"{seq[series]:08d}", cfg)
        # hóa đơn điều chỉnh/trả hàng tự nhiên (hợp lệ, là "ca khó")
        base = [i for i in book.invoices if i["year"] == year and i["amount_vnd"] > 0 and not i["retail"]]
        n_all = sum(1 for i in book.invoices if i["year"] == year)
        n_cn = min(len(base), int(n_all * credit_share / (1 - credit_share)))  # tỷ lệ trên toàn bộ hóa đơn
        for orig in rng.choice(len(base), size=n_cn, replace=False):
            o = base[orig]
            seq[series_b2b] += 1
            if industry == "fuel":  # số tiền điều chỉnh lấy theo phân phối thật của hóa đơn âm
                hist = np.asarray(prof["amount_hist_credit"])
                bins = np.asarray(prof["log10_amount_bins"])
                b = rng.choice(len(hist), p=hist / hist.sum())
                frac = min(1.0, 10 ** rng.uniform(bins[b], bins[b + 1]) / max(o["amount_vnd"], 1))
            else:
                frac = float(rng.choice([1.0, rng.uniform(0.05, 0.5)]))
            add_credit_note(book, rng, o, series_b2b, f"{seq[series_b2b]:08d}", frac=frac,
                            days=int(rng.integers(1, 40)), reason="Hàng bán bị trả lại/điều chỉnh giảm giá")
        book.counters[f"seq_{year}"] = dict(seq)
    book.counters["series"] = series_map
    return book


def add_invoice(book: Book, rng, year: int, d: date, cust: dict | None, target: float, series: str,
                number: str, cfg: dict, lines: list | None = None, origin: str = "normal",
                deliver: bool = True, pay: bool = True, account: str = "511") -> dict:
    inv_id = book.next_id("inv")
    lines = lines or make_lines(rng, book.industry, target, d.month + 12 * (year - YEARS[0]), cfg,
                                book.counters["profile"], year, retail=cust is None)
    amount, tax = 0, 0
    for ln in lines:
        rate = ln.get("vat_rate") or vat_rate_for(ln, year)
        ln_tax = int(round(ln["line_amount"] * rate / 100))
        book.lines.append(dict(line_id=book.next_id("ln"), invoice_id=inv_id, product=ln["product"],
                               unit=ln["unit"], qty=ln["qty"], unit_price=ln["unit_price"],
                               line_amount=ln["line_amount"], vat_rate=rate, vat_amount=ln_tax))
        amount += ln["line_amount"]
        tax += ln_tax
    retail = cust is None
    inv = dict(invoice_id=inv_id, company=book.company, year=year, invoice_series=series, invoice_no=number,
               invoice_date=str(d), customer_id=None if retail else cust["customer_id"],
               buyer_name="Người mua không lấy hóa đơn" if retail else cust["name"],
               buyer_tax_code=None if retail else cust["tax_code"],
               amount_vnd=amount, tax_vnd=tax, total_vnd=amount + tax, status="issued",
               adjusts_invoice_id=None, retail=retail, origin=origin)
    book.invoices.append(inv)
    # phiếu giao (bán lẻ thì không có - đặc điểm tự nhiên, không phải lỗi)
    if not retail and deliver:
        lag = int(rng.integers(cfg["lag"][0], cfg["lag"][1] + 1))
        dd = d - timedelta(days=lag) if rng.random() < 0.7 else d
        conf = dd + timedelta(days=int(rng.integers(0, 3)))
        book.deliveries.append(dict(delivery_id=book.next_id("dlv"), company=book.company,
                                    invoice_id=inv_id, kind="out", delivery_date=str(dd),
                                    confirmed=True, confirm_date=str(conf),
                                    qty_total=sum(l["qty"] for l in lines), receiver=cust["name"]))
    post_ledger(book, rng, inv, d, account=account)
    if not retail and pay:
        add_payment(book, rng, inv, cust, cfg)
    return inv


def post_ledger(book: Book, rng, inv: dict, d: date, account: str = "511", shift: int | None = None,
                desc_ref: bool | None = None) -> list[str]:
    if shift is None:
        shift = int(rng.random() < 0.08)
    pd_ = str(d + timedelta(days=shift))
    ref = (rng.random() < 0.85) if desc_ref is None else desc_ref
    no = inv["invoice_no"]
    if inv["retail"]:
        desc = f"Doanh thu bán lẻ ngày {d.strftime('%d/%m/%Y')}"
    elif ref:
        desc = rng.choice([f"Doanh thu bán hàng theo HĐ số {no}", f"Bán hàng cho khách theo hóa đơn {no}",
                           f"Xuất bán HĐ {inv['invoice_series']}-{no}"])
    else:
        desc = "Doanh thu bán hàng"
    counter = "111" if inv["retail"] else "131"
    ids = []
    for acc, amt in ((account, inv["amount_vnd"]), ("3331", inv["tax_vnd"])):
        gid = book.next_id("gl")
        ids.append(gid)
        book.ledger.append(dict(entry_id=gid, company=book.company, posting_date=pd_, account=acc,
                                counter_account=counter, amount_vnd=int(amt), invoice_id=inv["invoice_id"],
                                invoice_ref=no if (ref and not inv["retail"]) else None,
                                customer_id=inv["customer_id"], description=str(desc)))
    return ids


def add_payment(book: Book, rng, inv: dict, cust: dict, cfg: dict) -> None:
    if rng.random() < cfg["unpaid"]:
        return
    d = date.fromisoformat(inv["invoice_date"])
    delay = max(0, int(cust["payment_terms_days"] + rng.normal(0, 8)))
    parts = [1.0] if rng.random() > 0.1 else [0.5, 0.5]
    for k, frac in enumerate(parts):
        pdte = d + timedelta(days=delay + 20 * k)
        if pdte.year > YEARS[-1] + 1 or (pdte.year == YEARS[-1] + 1 and pdte.month > 3):
            continue
        book.payments.append(dict(payment_id=book.next_id("pay"), company=book.company,
                                  customer_id=cust["customer_id"], pay_date=str(pdte),
                                  amount_vnd=int(round(inv["total_vnd"] * frac)),
                                  method=str(rng.choice(["1121", "1121", "1121", "1111"])),
                                  invoice_ref=inv["invoice_no"] if rng.random() < 0.6 else None,
                                  _inv=inv["invoice_id"]))


def add_credit_note(book: Book, rng, orig: dict, series: str, number: str, frac: float, days: int,
                    reason: str, origin: str = "normal", with_return: bool | None = None) -> dict:
    inv_id = book.next_id("inv")
    d = date.fromisoformat(orig["invoice_date"]) + timedelta(days=days)
    amount = -int(round(orig["amount_vnd"] * frac))
    tax = -int(round(orig["tax_vnd"] * frac))
    cn = dict(invoice_id=inv_id, company=book.company, year=d.year, invoice_series=series, invoice_no=number,
              invoice_date=str(d), customer_id=orig["customer_id"], buyer_name=orig["buyer_name"],
              buyer_tax_code=orig["buyer_tax_code"], amount_vnd=amount, tax_vnd=tax, total_vnd=amount + tax,
              status="issued", adjusts_invoice_id=orig["invoice_id"], retail=False, origin=origin)
    book.invoices.append(cn)
    book.lines.append(dict(line_id=book.next_id("ln"), invoice_id=inv_id, product=reason, unit="",
                           qty=1, unit_price=amount, line_amount=amount, vat_rate=None, vat_amount=tax))
    for acc, amt in (("521", -amount), ("3331", -tax)):
        book.ledger.append(dict(entry_id=book.next_id("gl"), company=book.company, posting_date=str(d),
                                account=acc, counter_account="131", amount_vnd=int(amt), invoice_id=inv_id,
                                invoice_ref=number, customer_id=orig["customer_id"],
                                description=f"Điều chỉnh giảm theo HĐ {number} cho HĐ {orig['invoice_no']}"))
    if with_return if with_return is not None else frac == 1.0:
        book.deliveries.append(dict(delivery_id=book.next_id("dlv"), company=book.company, invoice_id=inv_id,
                                    kind="return", delivery_date=str(d), confirmed=True, confirm_date=str(d),
                                    qty_total=None, receiver=SELLERS[book.industry]))
    return cn


# ---------------------------------------------------------------- xuất

def to_frames(books: list[Book]) -> dict[str, pd.DataFrame]:
    def cat(attr):
        rows = [dict(r, company=b.company) for b in books for r in getattr(b, attr)]
        return pd.DataFrame(rows)  # cột "_" (liên kết nội bộ) bị bỏ trong finalize
    out = {k: cat(k) for k in ("customers", "invoices", "lines", "deliveries", "ledger", "payments")}
    out["customers"] = out["customers"].drop(columns=["weight"])
    for b in books:
        b.counters.pop("profile", None)
    out["companies"] = pd.DataFrame([dict(company=b.company, industry=b.industry, seller=SELLERS[b.industry])
                                     for b in books])
    return out


def finalize(fr: dict[str, pd.DataFrame], seed: int) -> dict[str, pd.DataFrame]:
    """Xóa dấu vết thứ tự sinh: đánh lại số hóa đơn tăng dần theo ngày trong từng ký hiệu (đúng quy định
    hóa đơn điện tử), đổi mọi ID sang mã theo thứ tự ngày hoặc ngẫu nhiên, bỏ cột `origin`."""
    import re
    rng = np.random.default_rng(seed + 7)
    inv = fr["invoices"].copy()
    inv["_r"] = rng.random(len(inv))
    inv = inv.sort_values(["company", "invoice_date", "_r"]).reset_index(drop=True)
    inv["invoice_no_new"] = (inv.groupby(["company", "invoice_series"]).cumcount() + 1).map(lambda k: f"{k:08d}")
    id_map = {old: f"{c}-INV{k + 1:07d}" for k, (old, c) in enumerate(inv[["invoice_id", "company"]].itertuples(index=False))}
    # số hóa đơn cũ có thể trùng giữa các ký hiệu, nên nối theo invoice_id khi có thể
    inv_no_by_id = dict(zip(inv["invoice_id"], inv["invoice_no_new"]))
    old_no_by_id = dict(zip(inv["invoice_id"], inv["invoice_no"]))
    inv["invoice_no"] = inv["invoice_no_new"]
    inv["adjusts_invoice_id"] = inv["adjusts_invoice_id"].map(id_map)
    inv["invoice_id"] = inv["invoice_id"].map(id_map)
    inv = inv.drop(columns=["invoice_no_new", "_r", "origin"])

    def fix_text(text, old_inv_id):
        if not isinstance(text, str):
            return text
        o, n = old_no_by_id.get(old_inv_id), inv_no_by_id.get(old_inv_id)
        return text.replace(o, n) if o and n else text

    led = fr["ledger"].copy()
    led["invoice_ref"] = [inv_no_by_id.get(i) if isinstance(r, str) else None
                          for i, r in zip(led["invoice_id"], led["invoice_ref"])]
    # mô tả điều chỉnh nhắc tới số hóa đơn gốc: thay theo bảng hóa đơn gốc
    adj_old = dict(zip(fr["invoices"]["invoice_id"], fr["invoices"]["adjusts_invoice_id"]))
    def fix_desc(d, iid):
        d = fix_text(d, iid)
        orig = adj_old.get(iid)
        return fix_text(d, orig) if isinstance(orig, str) else d
    led["description"] = [fix_desc(d, i) for d, i in zip(led["description"], led["invoice_id"])]
    led["_r"] = rng.random(len(led))
    led = led.sort_values(["company", "posting_date", "_r"]).reset_index(drop=True)
    led["entry_id"] = led["company"] + "-GL" + (led.groupby("company").cumcount() + 1).map(lambda k: f"{k:07d}")
    led["invoice_id"] = led["invoice_id"].map(id_map)
    fr["ledger"] = led.drop(columns=["_r"])

    pay = fr["payments"].copy()
    pay["invoice_ref"] = [inv_no_by_id.get(i) if isinstance(r, str) else None
                          for i, r in zip(pay["_inv"], pay["invoice_ref"])]
    pay = pay.drop(columns=["_inv"])
    pay["_r"] = rng.random(len(pay))
    pay = pay.sort_values(["company", "pay_date", "_r"]).reset_index(drop=True)
    pay["payment_id"] = pay["company"] + "-PT" + (pay.groupby("company").cumcount() + 1).map(lambda k: f"{k:07d}")
    fr["payments"] = pay.drop(columns=["_r"])

    dl = fr["deliveries"].copy()
    dl["_r"] = rng.random(len(dl))
    dl = dl.sort_values(["company", "delivery_date", "_r"]).reset_index(drop=True)
    dl["delivery_id"] = dl["company"] + "-PX" + (dl.groupby("company").cumcount() + 1).map(lambda k: f"{k:07d}")
    dl["invoice_id"] = dl["invoice_id"].map(id_map)
    fr["deliveries"] = dl.drop(columns=["_r"])

    ln = fr["lines"].copy()
    ln["invoice_id"] = ln["invoice_id"].map(id_map)
    ln = ln.sort_values(["invoice_id", "line_id"]).reset_index(drop=True)
    ln["line_no"] = ln.groupby("invoice_id").cumcount() + 1
    fr["lines"] = ln.drop(columns=["line_id"])

    cu = fr["customers"].sample(frac=1, random_state=seed).reset_index(drop=True)
    cmap = {old: f"{c}-KH{k + 1:05d}" for k, (old, c) in enumerate(cu[["customer_id", "company"]].itertuples(index=False))}
    cu["customer_id"] = cu["customer_id"].map(cmap)
    fr["customers"] = cu.sort_values("customer_id").reset_index(drop=True)
    for t, df in (("invoices", inv), ("ledger", fr["ledger"]), ("payments", fr["payments"])):
        df["customer_id"] = df["customer_id"].map(lambda x: cmap.get(x) if isinstance(x, str) else None)
    fr["invoices"] = inv
    if len(fr.get("doc_tamper", [])):
        fr["doc_tamper"] = fr["doc_tamper"].assign(invoice_id=fr["doc_tamper"]["invoice_id"].map(id_map))
    fr["_id_map"] = id_map
    return fr


def assign_split(inv: pd.DataFrame, roles: dict, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    role = inv["company"].map(roles)
    year = pd.to_datetime(inv["invoice_date"]).dt.year
    split = np.where(role != "in", "test_company",
                     np.where(year <= YEARS[0], "train", "test_temporal"))
    val = (split == "train") & (rng.random(len(inv)) < 0.15)
    split = np.where(val, "val", split)
    return pd.Series(split, index=inv.index)


def build(scale: str = "S", seed: int = 2026, error_rate: float = 0.03, out: Path | None = None) -> dict:
    from .errors import inject_all

    prof = load_profile()
    books = []
    gts = []
    for k, (cid, ind, size, _role) in enumerate(COMPANIES):
        s = int(hashlib.sha256(f"{seed}-{cid}".encode()).hexdigest()[:8], 16)
        book = gen_book(cid, ind, size, SCALES[scale], prof, s)
        gts.extend(inject_all(book, np.random.default_rng(s + 1), error_rate))
        books.append(book)
    frames = to_frames(books)
    frames["doc_tamper"] = pd.DataFrame([t for b in books for t in b.counters.get("doc_tamper", [])],
                                        columns=["invoice_id", "level", "field", "true", "shown"])
    frames = finalize(frames, seed)
    id_map = frames.pop("_id_map")
    gt = pd.DataFrame(gts)
    gt["invoice_id"] = gt["invoice_id"].map(id_map)
    gt["note"] = gt["note"].astype(str).str.replace(r"\S+-HD\d+", lambda m: id_map.get(m.group(0), m.group(0)), regex=True)
    inv = frames["invoices"]
    roles = {c: r for c, _, _, r in COMPANIES}
    inv["split"] = assign_split(inv, roles, seed)
    # ground truth đầy đủ cho mọi hóa đơn
    full = inv[["invoice_id", "company", "split"]].merge(gt, on="invoice_id", how="left")
    full["is_error"] = full["code"].notna()
    frames["ground_truth"] = full
    frames["invoices"] = inv
    manifest = dict(name="VietRevAudit", version=VERSION, scale=scale, seed=seed, error_rate=error_rate,
                    years=list(YEARS), companies=[dict(company=c, industry=i, size=s, role=r)
                                                  for c, i, s, r in COMPANIES],
                    profile="c01_fuel.json (thống kê tổng hợp có nhiễu Laplace)",
                    counts={k: int(len(v)) for k, v in frames.items()},
                    n_errors=int(full["is_error"].sum()),
                    errors_by_code=full[full.is_error].groupby("code").size().to_dict())
    if out:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        for k, v in frames.items():
            v.to_csv(out / f"{k}.csv", index=False, encoding="utf-8")
        (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return dict(frames=frames, manifest=manifest, books=books)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="S", choices=list(SCALES))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--error-rate", type=float, default=0.03)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    out = a.out or f"data/vietrevaudit_v3_{a.scale}"
    r = build(a.scale, a.seed, a.error_rate, Path(out))
    print(json.dumps(r["manifest"]["counts"], indent=1))
    print("errors:", r["manifest"]["n_errors"], r["manifest"]["errors_by_code"])


if __name__ == "__main__":
    main()
