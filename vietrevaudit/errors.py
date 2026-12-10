"""Phân loại sai sót VietRevAudit (12 loại x 3 mức khó) và hàm tiêm vào một Book.

Mỗi sai sót gắn với một cơ sở dẫn liệu (VSA 315 đoạn A190: Phát sinh, Đầy đủ, Chính xác, Đúng kỳ,
Phân loại, Trình bày) và với phương thức chứng cứ cần để phát hiện (ledger = sổ cái, docs = chứng từ
giao hàng, einv = hóa đơn điện tử có cấu trúc, image = ảnh chứng từ, master = danh mục khách hàng,
multi-period = dữ liệu kỳ sau). Mức khó:
  L1 lộ rõ, một phép so khớp đơn giản là thấy;
  L2 bị che một phần (sát ngưỡng, lệch nhỏ, thiếu tham chiếu);
  L3 có ngụy trang: chứng từ khớp nhau, chỉ lộ qua so sánh chéo kỳ/khách/giá.

Ngoài ra tiêm "ca khó hợp lệ" (hard negatives) có hình dạng giống sai sót nhưng đúng.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from .catalog import ASSET_DISPOSALS, INDUSTRIES, valid_mst
from .generate import Book, add_credit_note, add_invoice, make_mst, post_ledger

TAXONOMY = {
    "CUT-01": ("Ghi nhận doanh thu trước khi giao hàng (giao sang kỳ sau)", "Đúng kỳ", "einv+docs"),
    "CUT-02": ("Ghi khống cuối năm rồi hủy/điều chỉnh đầu năm sau", "Đúng kỳ; Phát sinh", "einv+ledger+multi-period"),
    "EXI-01": ("Hóa đơn không có giao hàng thực tế", "Phát sinh", "einv+docs"),
    "EXI-02": ("Khách hàng ma", "Phát sinh", "master+payments"),
    "DUP-01": ("Ghi nhận trùng", "Phát sinh", "einv+ledger"),
    "ACC-01": ("Sổ cái lệch hóa đơn", "Chính xác", "einv+ledger"),
    "ACC-02": ("Sai số lượng/đơn giá trên dòng hàng", "Chính xác", "einv"),
    "ACC-03": ("Sai thuế suất/tiền thuế GTGT", "Chính xác", "einv"),
    "CLS-01": ("Phân loại sai tài khoản doanh thu", "Phân loại", "einv+ledger"),
    "REL-01": ("Bán cho bên liên quan với giá bất thường", "Trình bày; Chính xác", "einv+master"),
    "DOC-01": ("Chứng từ bị chỉnh sửa so với hóa đơn điện tử", "Phát sinh; Chính xác", "image+einv"),
    "ROT-01": ("Nhồi hàng cuối kỳ rồi nhận trả lại", "Đúng kỳ; Phát sinh", "einv+docs+multi-period"),
}
LEVELS = ("L1", "L2", "L3")


class Ctx:
    """Chỉ mục trên Book để tìm nhanh bản ghi theo hóa đơn."""

    def __init__(self, book: Book, rng):
        self.b, self.rng = book, rng
        self.cfg = INDUSTRIES[book.industry]
        self.used: set[str] = set()
        self.ledger = {}
        for r in book.ledger:
            self.ledger.setdefault(r["invoice_id"], []).append(r)
        self.dlv = {r["invoice_id"]: r for r in book.deliveries if r["kind"] == "out"}
        self.lines = {}
        for r in book.lines:
            self.lines.setdefault(r["invoice_id"], []).append(r)
        self.pays = {}
        for r in book.payments:
            self.pays.setdefault(r["_inv"], []).append(r)
        adjusted = {i["adjusts_invoice_id"] for i in book.invoices if i["adjusts_invoice_id"]}
        self.cust = {c["customer_id"]: c for c in book.customers}
        self.pool = [i for i in book.invoices if not i["retail"] and i["amount_vnd"] > 0
                     and i["origin"] == "normal" and i["invoice_id"] not in adjusted]
        self.series = book.counters["series"]
        self.seq = {y: book.counters[f"seq_{y}"] for y in self.series}

    def pick(self, cond=lambda i: True):
        cand = [i for i in self.pool if i["invoice_id"] not in self.used and cond(i)]
        if not cand:
            return None
        inv = cand[self.rng.integers(len(cand))]
        self.used.add(inv["invoice_id"])
        return inv

    def new_number(self, year: int) -> tuple[str, str]:
        s = self.series[year][0]
        self.seq[year][s] += 1
        return s, f"{self.seq[year][s]:08d}"

    def drop_payments(self, inv_id: str) -> None:
        for p in self.pays.pop(inv_id, []):
            self.b.payments.remove(p)

    def rescale(self, inv: dict, factor_by_line=None) -> int:
        """Tính lại tổng hóa đơn, sổ cái và thanh toán sau khi sửa dòng hàng. Trả về chênh lệch tiền hàng."""
        old = inv["amount_vnd"]
        amount = sum(l["line_amount"] for l in self.lines[inv["invoice_id"]])
        tax = sum(l["vat_amount"] for l in self.lines[inv["invoice_id"]])
        inv.update(amount_vnd=amount, tax_vnd=tax, total_vnd=amount + tax)
        for g in self.ledger.get(inv["invoice_id"], []):
            g["amount_vnd"] = tax if g["account"] == "3331" else amount
        for p in self.pays.get(inv["invoice_id"], []):
            p["amount_vnd"] = int(round((amount + tax) / max(1, len(self.pays[inv["invoice_id"]]))))
        return amount - old


def _d(s: str) -> date:
    return date.fromisoformat(s)


def _dec(i, lo=15):
    d = _d(i["invoice_date"])
    return d.month == 12 and d.day >= lo


def _gt(inv, code, level, mis, note=""):
    desc, assertion, evidence = TAXONOMY[code]
    return dict(invoice_id=inv["invoice_id"], code=code, level=level, assertion=assertion,
                evidence=evidence, misstatement_vnd=int(abs(mis)), note=note, hard_negative=False,
                hn_type=None)


# ---------------------------------------------------------------- từng loại

def cut01(c: Ctx, level):
    inv = c.pick(lambda i: _dec(i, 15) and i["invoice_id"] in c.dlv)
    if not inv:
        return None
    dl = c.dlv[inv["invoice_id"]]
    y = _d(inv["invoice_date"]).year
    if level == "L1":
        dd = date(y + 1, 1, int(c.rng.integers(10, 21)))
        dl.update(delivery_date=str(dd), confirm_date=str(dd))
    elif level == "L2":
        dd = date(y + 1, 1, int(c.rng.integers(1, 4)))
        dl.update(delivery_date=str(dd), confirm_date=str(dd + timedelta(days=int(c.rng.integers(0, 2)))))
    else:  # phiếu giao ghi lùi ngày về tháng 12, xác nhận nhận hàng tháng 1
        dl.update(delivery_date=inv["invoice_date"],
                  confirm_date=str(date(y + 1, 1, int(c.rng.integers(3, 11)))))
    return _gt(inv, "CUT-01", level, inv["amount_vnd"])


def _fake_sale(c: Ctx, year: int, day_lo: int, mult: float, deliver: bool, cust=None, origin="injected"):
    cust = cust or c.b.customers[c.rng.integers(len(c.b.customers))]
    typical = [i["amount_vnd"] for i in c.pool if i["customer_id"] == cust["customer_id"]] or [5e7]
    target = float(np.median(typical)) * mult
    d = date(year, 12, int(c.rng.integers(day_lo, 32)))
    s, no = c.new_number(year)
    inv = add_invoice(c.b, c.rng, year, d, cust, target, s, no, c.cfg, origin=origin, deliver=deliver, pay=False)
    c.used.add(inv["invoice_id"])
    return inv


def cut02(c: Ctx, level):
    year = int(c.rng.choice(list(c.series)))
    if level == "L1":
        inv = _fake_sale(c, year, 26, 2.0, deliver=False)
        add_credit_note(c.b, c.rng, inv, c.series[year][0], c.new_number(year)[1], 1.0,
                        int(c.rng.integers(3, 10)), "Hủy hóa đơn do sai sót", "injected", with_return=False)
    elif level == "L2":
        inv = _fake_sale(c, year, 26, 2.0, deliver=True)
        add_credit_note(c.b, c.rng, inv, c.series[year][0], c.new_number(year)[1], 1.0,
                        int(c.rng.integers(12, 35)), "Hàng bán bị trả lại", "injected", with_return=True)
    else:
        inv = _fake_sale(c, year, 20, 1.5, deliver=True)
        total = c.rng.uniform(0.85, 0.95)
        f1 = total * c.rng.uniform(0.4, 0.6)
        add_credit_note(c.b, c.rng, inv, c.series[year][0], c.new_number(year)[1], f1,
                        int(c.rng.integers(15, 30)), "Giảm giá hàng bán", "injected", with_return=False)
        add_credit_note(c.b, c.rng, inv, c.series[year][0], c.new_number(year)[1], total - f1,
                        int(c.rng.integers(35, 60)), "Chiết khấu thương mại", "injected", with_return=False)
    return _gt(inv, "CUT-02", level, inv["amount_vnd"])


def exi01(c: Ctx, level):
    inv = c.pick(lambda i: i["invoice_id"] in c.dlv)
    if not inv:
        return None
    dl = c.dlv[inv["invoice_id"]]
    if level == "L1":
        c.b.deliveries.remove(dl)
        c.drop_payments(inv["invoice_id"])
    elif level == "L2":
        dl.update(confirmed=False, confirm_date=None)
        c.drop_payments(inv["invoice_id"])
    else:  # có phiếu giao "đẹp" nhưng người nhận là bên khác và số lượng không khớp; có thanh toán vòng
        other = c.b.customers[c.rng.integers(len(c.b.customers))]
        dl.update(receiver=other["name"], qty_total=int(dl["qty_total"] * c.rng.uniform(0.2, 0.6)) or 1)
    return _gt(inv, "EXI-01", level, inv["amount_vnd"])


def exi02(c: Ctx, level):
    year = int(c.rng.choice(list(c.series)))
    base = c.b.customers[c.rng.integers(len(c.b.customers))]
    if level == "L1":
        mst = make_mst(c.rng)
        mst = mst[:9] + str((int(mst[9]) + 1) % 10)  # sai chữ số kiểm tra
        assert not valid_mst(mst)
        name = "CÔNG TY TNHH " + " ".join(base["name"].split()[-2:]) + " MỚI"
    elif level == "L2":
        mst = make_mst(c.rng)
        words = base["name"].split()
        name = " ".join(words[:-1] + [words[-1][:-1] + ("A" if words[-1][-1] != "A" else "E")])
    else:
        mst = make_mst(c.rng)
        name = "CÔNG TY CỔ PHẦN " + " ".join(base["name"].split()[-2:]) + " HOLDINGS"
    d0 = date(year, int(c.rng.integers(2, 13)), 1) + timedelta(days=int(c.rng.integers(0, 25)))
    cust = dict(customer_id=c.b.next_id("cus"), name=name, tax_code=mst, region=base["region"],
                province=base["province"], created_date=str(d0 - timedelta(days=int(c.rng.integers(3, 30)))),
                payment_terms_days=30, is_related_party=False, weight=0.0, channel="b2b")
    c.b.customers.append(cust)
    q90 = float(np.quantile([i["amount_vnd"] for i in c.pool], 0.9))
    out = []
    for k in range(int(c.rng.integers(1, 4))):
        d = min(d0 + timedelta(days=int(10 * k)), date(year, 12, 31))
        s, no = c.new_number(year)
        inv = add_invoice(c.b, c.rng, year, d, cust, q90 * c.rng.uniform(0.8, 2.0), s, no, c.cfg,
                          origin="injected", pay=False)
        c.used.add(inv["invoice_id"])
        if level == "L3":  # thanh toán nhỏ để tạo vẻ hợp lệ
            c.b.payments.append(dict(payment_id=c.b.next_id("pay"), company=c.b.company,
                                     customer_id=cust["customer_id"], pay_date=str(d + timedelta(days=20)),
                                     amount_vnd=int(inv["total_vnd"] * 0.1), method="1111",
                                     invoice_ref=None, _inv=inv["invoice_id"]))
        out.append(_gt(inv, "EXI-02", level, inv["amount_vnd"]))
    return out


def dup01(c: Ctx, level):
    inv = c.pick()
    if not inv:
        return None
    if level in ("L1", "L2"):
        d = _d(inv["invoice_date"])
        post_ledger(c.b, c.rng, inv, d, shift=0 if level == "L1" else int(c.rng.integers(2, 6)),
                    desc_ref=(level == "L1"))
        return _gt(inv, "DUP-01", level, inv["amount_vnd"])
    y = _d(inv["invoice_date"]).year
    d = min(_d(inv["invoice_date"]) + timedelta(days=int(c.rng.integers(1, 8))), date(y, 12, 31))
    lines = [dict(product=l["product"], unit=l["unit"], qty=l["qty"], unit_price=l["unit_price"],
                  line_amount=l["line_amount"], vat_rate=l["vat_rate"]) for l in c.lines[inv["invoice_id"]]]
    s, no = c.new_number(y)
    dup = add_invoice(c.b, c.rng, y, d, c.cust[inv["customer_id"]], 0, s, no, c.cfg, lines=lines,
                      origin="injected", deliver=False, pay=False)
    c.used.add(dup["invoice_id"])
    return _gt(dup, "DUP-01", level, dup["amount_vnd"], note=f"trùng với {inv['invoice_id']}")


def acc01(c: Ctx, level):
    inv = c.pick(lambda i: i["amount_vnd"] >= 100_000)
    if not inv:
        return None
    g = next(x for x in c.ledger[inv["invoice_id"]] if x["account"] == "511")
    a = g["amount_vnd"]
    if level == "L1":
        new = a * 10
    elif level == "L2":
        s = str(a)
        pos = [k for k in range(len(s) - 1) if s[k] != s[k + 1]] or [0]
        k = pos[c.rng.integers(len(pos))]
        new = int(s[:k] + s[k + 1] + s[k] + s[k + 2:])
    else:
        new = int(round(a * (1 + c.rng.uniform(0.003, 0.01))))
    g["amount_vnd"] = new
    return _gt(inv, "ACC-01", level, new - a)


def acc02(c: Ctx, level):
    inv = c.pick()
    if not inv:
        return None
    ln = c.lines[inv["invoice_id"]][0]
    if level == "L1":
        ln["line_amount"] = int(round(ln["line_amount"] * c.rng.uniform(1.2, 1.5), -3))
    elif level == "L2":
        ln["line_amount"] = int(round((ln["qty"] + int(c.rng.integers(1, 4))) * ln["unit_price"]))
    else:  # dòng hàng tự nhất quán nhưng đơn giá cao bất thường so với giá cùng kỳ
        ln["unit_price"] = int(round(ln["unit_price"] * c.rng.uniform(1.25, 1.4), -1))
        ln["line_amount"] = int(round(ln["qty"] * ln["unit_price"]))
    ln["vat_amount"] = int(round(ln["line_amount"] * ln["vat_rate"] / 100))
    return _gt(inv, "ACC-02", level, c.rescale(inv))


def acc03(c: Ctx, level):
    from .catalog import PRODUCTS
    info = {p[0]: p for p in PRODUCTS[c.b.industry]}
    if level == "L2":  # hàng không thuộc diện giảm nhưng xuất 8%
        cond = lambda i: any(not info[l["product"]][4] and info[l["product"]][3] == 10
                             for l in c.lines[i["invoice_id"]] if l["product"] in info)
    elif level == "L3":
        cond = lambda i: any(l["vat_rate"] in (8, 10) for l in c.lines[i["invoice_id"]])
    else:
        cond = lambda i: True
    inv = c.pick(cond)
    if not inv:
        return None
    old_tax = inv["tax_vnd"]
    for ln in c.lines[inv["invoice_id"]]:
        if level == "L1":
            ln["vat_amount"] = int(round(ln["vat_amount"] * c.rng.choice([0.5, 1.5])))
            break
        if level == "L2" and ln["product"] in info and not info[ln["product"]][4]:
            ln["vat_rate"] = 8
        elif level == "L3" and ln["vat_rate"] in (8, 10):
            ln["vat_rate"] = 5
        else:
            continue
        ln["vat_amount"] = int(round(ln["line_amount"] * ln["vat_rate"] / 100))
    c.rescale(inv)
    return _gt(inv, "ACC-03", level, inv["tax_vnd"] - old_tax)


def cls01(c: Ctx, level):
    if level == "L1":  # doanh thu bán hàng hạch toán vào 711
        inv = c.pick()
        if not inv:
            return None
        for g in c.ledger[inv["invoice_id"]]:
            if g["account"] == "511":
                g["account"] = "711"
        return _gt(inv, "CLS-01", level, inv["amount_vnd"])
    year = int(c.rng.choice(list(c.series)))
    cust = c.b.customers[c.rng.integers(len(c.b.customers))]
    d = date(year, int(c.rng.integers(1, 13)), int(c.rng.integers(1, 28)))
    s, no = c.new_number(year)
    if level == "L2":  # thanh lý tài sản hạch toán vào 511 thay vì 711
        price = int(c.rng.integers(80, 900)) * 1_000_000
        lines = [dict(product=ASSET_DISPOSALS[c.rng.integers(len(ASSET_DISPOSALS))], unit="Cái", qty=1,
                      unit_price=price, line_amount=price, vat_rate=10)]
        inv = add_invoice(c.b, c.rng, year, d, cust, 0, s, no, c.cfg, lines=lines, origin="injected",
                          deliver=False)
    else:  # hóa đơn tạm ứng theo hợp đồng ghi nhận ngay vào 511 khi chưa giao hàng
        amt = int(round(float(np.median([i["amount_vnd"] for i in c.pool])) * 3, -6)) or 10_000_000
        lines = [dict(product="Thu tiền ứng trước theo hợp đồng nguyên tắc", unit="", qty=1,
                      unit_price=amt, line_amount=amt, vat_rate=10)]
        inv = add_invoice(c.b, c.rng, year, d, cust, 0, s, no, c.cfg, lines=lines, origin="injected",
                          deliver=False)
    c.used.add(inv["invoice_id"])
    return _gt(inv, "CLS-01", level, inv["amount_vnd"])


def rel01(c: Ctx, level):
    rel = [x for x in c.b.customers if x["is_related_party"]]
    if not rel:
        rel = [c.b.customers[c.rng.integers(len(c.b.customers))]]
        rel[0]["is_related_party"] = True
    ids = {x["customer_id"] for x in rel}
    inv = c.pick(lambda i: i["customer_id"] in ids)
    if not inv:
        target = rel[c.rng.integers(len(rel))]
        inv = c.pick()
        if not inv:
            return None
        inv.update(customer_id=target["customer_id"], buyer_name=target["name"], buyer_tax_code=target["tax_code"])
        for g in c.ledger[inv["invoice_id"]]:
            g["customer_id"] = target["customer_id"]
        for p in c.pays.get(inv["invoice_id"], []):
            p["customer_id"] = target["customer_id"]
        dl = c.dlv.get(inv["invoice_id"])
        if dl:
            dl["receiver"] = target["name"]
    disc = {"L1": (0.5, 0.6), "L2": (0.25, 0.35), "L3": (0.1, 0.15)}[level]
    f = 1 - c.rng.uniform(*disc)
    for ln in c.lines[inv["invoice_id"]]:
        ln["unit_price"] = int(round(ln["unit_price"] * f, -1))
        ln["line_amount"] = int(round(ln["qty"] * ln["unit_price"]))
        ln["vat_amount"] = int(round(ln["line_amount"] * ln["vat_rate"] / 100))
    return _gt(inv, "REL-01", level, c.rescale(inv))


def doc01(c: Ctx, level):
    inv = c.pick()
    if not inv:
        return None
    if level == "L1":
        shown = int(round(inv["amount_vnd"] * c.rng.uniform(1.3, 2.0), -3))
        t = dict(field="amount_vnd", true=inv["amount_vnd"], shown=shown)
    elif level == "L2":
        d = _d(inv["invoice_date"]) - timedelta(days=int(c.rng.integers(5, 40)))
        t = dict(field="invoice_date", true=inv["invoice_date"], shown=str(d))
    else:
        name = inv["buyer_name"]
        k = int(c.rng.integers(len(name) // 2, len(name) - 1))
        shown = name[:k] + ("N" if name[k] != "N" else "M") + name[k + 1:]
        t = dict(field="buyer_name", true=name, shown=shown)
    c.b.counters.setdefault("doc_tamper", []).append(dict(invoice_id=inv["invoice_id"], level=level, **t))
    mis = (t["shown"] - t["true"]) if t["field"] == "amount_vnd" else 0
    return _gt(inv, "DOC-01", level, mis)


def rot01(c: Ctx, level):
    year = int(c.rng.choice(list(c.series)))
    inv = _fake_sale(c, year, 20, float(c.rng.uniform(3, 5)), deliver=True)
    s = c.series[year][0]
    if level == "L1":
        add_credit_note(c.b, c.rng, inv, s, c.new_number(year)[1], 1.0, int(c.rng.integers(8, 20)),
                        "Hàng bán bị trả lại", "injected", with_return=True)
    elif level == "L2":
        add_credit_note(c.b, c.rng, inv, s, c.new_number(year)[1], float(c.rng.uniform(0.6, 0.9)),
                        int(c.rng.integers(40, 80)), "Hàng bán bị trả lại", "injected", with_return=True)
    else:
        add_credit_note(c.b, c.rng, inv, s, c.new_number(year)[1], float(c.rng.uniform(0.3, 0.5)),
                        int(c.rng.integers(40, 70)), "Chiết khấu thương mại theo doanh số", "injected",
                        with_return=False)
        cust = c.cust.get(inv["customer_id"])
        c.b.payments.append(dict(payment_id=c.b.next_id("pay"), company=c.b.company,
                                 customer_id=inv["customer_id"],
                                 pay_date=str(_d(inv["invoice_date"]) + timedelta(days=75)),
                                 amount_vnd=int(inv["total_vnd"] * 0.4), method="1121",
                                 invoice_ref=None, _inv=inv["invoice_id"]))
    return _gt(inv, "ROT-01", level, inv["amount_vnd"])


INJECTORS = {"CUT-01": cut01, "CUT-02": cut02, "EXI-01": exi01, "EXI-02": exi02, "DUP-01": dup01,
             "ACC-01": acc01, "ACC-02": acc02, "ACC-03": acc03, "CLS-01": cls01, "REL-01": rel01,
             "DOC-01": doc01, "ROT-01": rot01}


# ---------------------------------------------------------------- ca khó hợp lệ

def hard_negatives(c: Ctx, n: int) -> list[dict]:
    out = []
    kinds = ["late_dec_delivered", "small_price_adjustment", "asset_disposal_711", "related_fair_price",
             "large_new_customer_paid", "repeat_order_same_amount"]
    for k in range(n):
        kind = kinds[k % len(kinds)]
        inv = None
        if kind == "late_dec_delivered":
            inv = c.pick(lambda i: _dec(i, 28) and i["invoice_id"] in c.dlv)
        elif kind == "small_price_adjustment":
            inv = c.pick(lambda i: _dec(i, 10))
            if inv:
                y = _d(inv["invoice_date"]).year
                add_credit_note(c.b, c.rng, inv, c.series[y][0], c.new_number(y)[1],
                                float(c.rng.uniform(0.01, 0.05)), int(c.rng.integers(10, 40)),
                                "Điều chỉnh giảm giá theo biên bản", with_return=False)
        elif kind == "asset_disposal_711":
            year = int(c.rng.choice(list(c.series)))
            cust = c.b.customers[c.rng.integers(len(c.b.customers))]
            s, no = c.new_number(year)
            price = int(c.rng.integers(80, 900)) * 1_000_000
            lines = [dict(product=ASSET_DISPOSALS[c.rng.integers(len(ASSET_DISPOSALS))], unit="Cái", qty=1,
                          unit_price=price, line_amount=price, vat_rate=10)]
            inv = add_invoice(c.b, c.rng, year, date(year, int(c.rng.integers(1, 13)), 15), cust, 0, s, no,
                              c.cfg, lines=lines, origin="hard_negative", deliver=False, account="711")
        elif kind == "related_fair_price":
            rel = {x["customer_id"] for x in c.b.customers if x["is_related_party"]}
            inv = c.pick(lambda i: i["customer_id"] in rel)
        elif kind == "large_new_customer_paid":
            year = int(c.rng.choice(list(c.series)))
            base = c.b.customers[c.rng.integers(len(c.b.customers))]
            d0 = date(year, int(c.rng.integers(2, 12)), 10)
            cust = dict(base, customer_id=c.b.next_id("cus"), tax_code=make_mst(c.rng),
                        name="CÔNG TY TNHH " + " ".join(base["name"].split()[-2:]) + " PHÁT TRIỂN",
                        created_date=str(d0 - timedelta(days=10)), is_related_party=False)
            c.b.customers.append(cust)
            q90 = float(np.quantile([i["amount_vnd"] for i in c.pool], 0.9))
            s, no = c.new_number(year)
            inv = add_invoice(c.b, c.rng, year, d0, cust, q90 * 1.5, s, no, c.cfg, origin="hard_negative")
        elif kind == "repeat_order_same_amount":
            src = c.pick()
            if src:
                y = _d(src["invoice_date"]).year
                d = min(_d(src["invoice_date"]) + timedelta(days=int(c.rng.integers(25, 35))), date(y, 12, 31))
                lines = [dict(product=l["product"], unit=l["unit"], qty=l["qty"], unit_price=l["unit_price"],
                              line_amount=l["line_amount"], vat_rate=l["vat_rate"]) for l in c.lines[src["invoice_id"]]]
                s, no = c.new_number(y)
                inv = add_invoice(c.b, c.rng, y, d, c.cust[src["customer_id"]], 0, s, no, c.cfg, lines=lines,
                                  origin="hard_negative")
        if inv:
            c.used.add(inv["invoice_id"])
            out.append(dict(invoice_id=inv["invoice_id"], code=None, level=None, assertion=None, evidence=None,
                            misstatement_vnd=0, note=kind, hard_negative=True, hn_type=kind))
    return out


def inject_all(book: Book, rng, error_rate: float) -> list[dict]:
    c = Ctx(book, rng)
    n_err = max(len(INJECTORS) * len(LEVELS), int(round(error_rate * len(c.pool))))
    per = n_err // (len(INJECTORS) * len(LEVELS))
    gts = []
    for code, fn in INJECTORS.items():
        for level in LEVELS:
            for _ in range(max(1, per)):
                r = fn(c, level)
                if r is None:
                    continue
                gts.extend(r if isinstance(r, list) else [r])
    gts.extend(hard_negatives(c, max(6, n_err // 2)))
    return gts
