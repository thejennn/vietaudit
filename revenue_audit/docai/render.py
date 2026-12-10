"""Sinh hóa đơn và phiếu giao hàng tiếng Việt (PDF) kèm ground truth từng trường.

Pipeline: dữ liệu ngẫu nhiên -> PDF (reportlab, font Arial có dấu) -> rasterize
(pymupdf, 250 dpi) -> augment nhiễu kiểu scan -> ảnh. Ground truth ghi giá trị chuẩn hóa
(normalize.py) và bbox trên trang PDF gốc (đơn vị point, gốc trên-trái, trước khi augment;
sau xoay chỉ là gần đúng).

Có hai bộ:
- Bộ khả thi ban đầu (`generate`): một bố cục (A), 3 mức nhiễu, lưu sẵn ảnh PNG.
- Bộ benchmark (`generate_bench`): nhiều bố cục cho mỗi loại chứng từ, 5 mức nhiễu, thuế suất
  8% và 10%, danh mục khách hàng lớn hơn và có khách hàng ngoài danh mục. Bộ này chỉ lưu PDF
  và nhãn; ảnh nhiễu dựng lại từ seed bằng `load_variant` (một ảnh nhiễu PNG nặng ~10 MB).

Chạy từ thư mục gốc dự án:
    python -m revenue_audit.docai.render --out data/docai_samples --n 50
    python -m revenue_audit.docai.render --bench --out data/docai_bench_v2 --n 40 --dev 10
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pymupdf as fitz
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

from .normalize import normalize_code, normalize_date, normalize_text

FONT_DIR = Path(os.environ.get("DOCAI_FONT_DIR", "C:/Windows/Fonts"))
# Họ phông -> (file chữ thường, file chữ đậm) trong FONT_DIR. Các họ này đều có đủ dấu tiếng Việt.
FONT_FILES = {
    "arial": ("arial.ttf", "arialbd.ttf"),
    "times": ("times.ttf", "timesbd.ttf"),
    "tahoma": ("tahoma.ttf", "tahomabd.ttf"),
    "calibri": ("calibri.ttf", "calibrib.ttf"),
    "segoeui": ("segoeui.ttf", "segoeuib.ttf"),
}
DEFAULT_FONT = "arial"
FONT_REG = str(FONT_DIR / FONT_FILES[DEFAULT_FONT][0])
FONT_BOLD = str(FONT_DIR / FONT_FILES[DEFAULT_FONT][1])
DPI = 250

# rot: độ xoay tối đa (±°); blur: bán kính Gaussian; noise: sigma nhiễu hạt (thang 0-255);
# contrast: hệ số tương phản (1 = giữ nguyên); scale: thu nhỏ ảnh (0.5 = 125 dpi);
# jpeg: chất lượng nén JPEG; stamp: đóng dấu đỏ đè lên nội dung; shade: độ sáng thấp nhất của
# dải ánh sáng không đều (1 = đều).
NOISE_LEVELS = {
    "clean": dict(rot=0.0, blur=0.0, noise=0.0, contrast=1.0),
    "medium": dict(rot=1.0, blur=0.6, noise=6.0, contrast=0.85),
    "heavy": dict(rot=2.0, blur=1.2, noise=14.0, contrast=0.70),
    "lowres": dict(rot=0.5, blur=0.0, noise=0.0, contrast=1.0, scale=0.5, jpeg=40),
    "stamp": dict(rot=1.0, blur=0.6, noise=6.0, contrast=0.85, stamp=True, shade=0.6),
}
BENCH_LEVELS = ("clean", "medium", "heavy", "lowres", "stamp")
BENCH_SEED = 20261114

SELLER = "CÔNG TY TNHH THƯƠNG MẠI DỊCH VỤ QUANTUM"
CUSTOMERS = [
    "Công ty Cổ phần Đầu tư Minh Phát", "Công ty TNHH Thương mại Hòa Bình",
    "Công ty TNHH Sản xuất Thành Đạt", "Công ty Cổ phần Vận tải Hải Long",
    "Công ty TNHH Dược phẩm Bình An", "Doanh nghiệp tư nhân Kim Ngân",
    "Công ty TNHH Xây dựng Đại Phát", "Công ty Cổ phần Thực phẩm Sao Mai",
    "Công ty TNHH Điện tử Việt Hưng", "Công ty CP Nông sản Tây Nguyên",
]
# Tên bịa. Một số tên cố ý gần giống tên ở trên (Hòa Bình / Hòa Bình Xanh, Minh Phát / Minh Phúc)
# để việc đối chiếu danh mục không dễ hơn thực tế.
CUSTOMERS_EXTRA = [
    "Công ty TNHH Thương mại Hòa Bình Xanh", "Công ty Cổ phần Đầu tư Minh Phúc",
    "Công ty TNHH Xây dựng Đại Phúc", "Công ty TNHH Dược phẩm Bình An Khang",
    "Công ty Cổ phần Thép Kỹ thuật Việt Đông", "Công ty TNHH Một thành viên Cơ khí Tân Tiến",
    "Công ty Cổ phần Nhựa Kỹ thuật Tân Lập", "Hợp tác xã Nông nghiệp Phú Lộc",
    "Công ty TNHH Vận tải Biển Đông Á", "Chi nhánh Công ty Cổ phần Sữa Đồng Cỏ Xanh",
    "Công ty TNHH Giấy và Bao bì Phương Nam", "Công ty Cổ phần Dệt may Phương Đông Mới",
    "Hộ kinh doanh Nguyễn Thị Thu Hằng", "Công ty TNHH Kỹ thuật Điện lạnh Bách Việt",
    "Công ty Cổ phần Thủy sản Cửu Long Xanh", "Công ty TNHH Thiết bị Y tế Hoàng Gia Phát",
    "Trường Cao đẳng Kinh tế Kỹ thuật Miền Nam", "Công ty TNHH Nội thất Gỗ Việt Tín",
    "Công ty Cổ phần Xuất nhập khẩu Rau quả Lâm Đồng", "Công ty TNHH Giải pháp Số Sao Việt",
]
CUSTOMER_MASTER = CUSTOMERS + CUSTOMERS_EXTRA
# Khách hàng chưa có trong danh mục; ba tên đầu chỉ khác một tên trong danh mục ở từ cuối.
CUSTOMERS_OFF_MASTER = [
    "Công ty TNHH Thương mại Hòa Bình Phát", "Công ty Cổ phần Đầu tư Minh Phát Hưng",
    "Công ty TNHH Xây dựng Đại Phát Lộc", "Công ty TNHH Giao nhận Trường Sơn Bắc",
    "Cửa hàng Vật liệu Xây dựng Ba Miền", "Công ty Cổ phần Công nghệ Ánh Dương Mới",
]
OFF_MASTER_RATE = 0.12
VAT_RATES = (0.08, 0.10)

ITEMS = [
    "Máy lọc nước công nghiệp", "Thiết bị điện tử văn phòng", "Nguyên vật liệu đóng gói",
    "Dịch vụ tư vấn quản lý", "Linh kiện cơ khí", "Hàng hóa theo hợp đồng số 12/HĐ",
]
UNITS = ["Cái", "Bộ", "Thùng", "Kg", "Gói"]
PEOPLE = ["Nguyễn Văn An", "Trần Thị Bích Ngọc", "Lê Hoàng Nam", "Phạm Minh Châu", "Võ Thanh Tùng"]
ADDRESSES = [
    "45 Lê Lợi, Phường Bến Nghé, Quận 1, TP. Hồ Chí Minh",
    "Lô C4, Khu công nghiệp Sóng Thần, Thành phố Dĩ An, Bình Dương",
    "218 Trần Phú, Quận Hải Châu, Thành phố Đà Nẵng",
    "Số 9 Phạm Văn Đồng, Quận Cầu Giấy, Thành phố Hà Nội",
    "72 Nguyễn Trãi, Quận Ninh Kiều, Thành phố Cần Thơ",
]


@dataclass
class InvoiceRecord:
    invoice_no: str
    customer_name: str
    invoice_date: date
    amount_vnd: int   # tiền hàng trước thuế
    tax_vnd: int      # thuế GTGT = amount_vnd × vat_rate
    money_fmt: int    # chỉ số định dạng tiền hiển thị (0-3)
    date_fmt: int     # chỉ số định dạng ngày hiển thị (0-3, xem format_date)
    vat_rate: float = 0.10
    layout: str = "A"
    font: str = DEFAULT_FONT


@dataclass
class DeliveryRecord:
    delivery_id: str
    customer_name: str
    delivery_date: date
    order_ref: str
    money_fmt: int
    date_fmt: int
    layout: str = "A"
    font: str = DEFAULT_FONT


DATE_FORMATS = ["%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"]
LONG_DATE = 3  # "Ngày 05 tháng 03 năm 2026", như trên hóa đơn điện tử


def format_money(amount: int, fmt: int) -> str:
    s = f"{amount:,}"  # 550,000,000
    if fmt == 0:
        return s.replace(",", ".") + " VNĐ"   # 550.000.000 VNĐ
    if fmt == 1:
        return s                              # 550,000,000
    if fmt == 2:
        return s.replace(",", ".") + " đ"     # 550.000.000 đ
    return str(amount)                        # 550000000


def format_date(d: date, fmt: int) -> str:
    if fmt == LONG_DATE:
        return f"Ngày {d:%d} tháng {d:%m} năm {d:%Y}"
    return d.strftime(DATE_FORMATS[fmt])


def _dots(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _pct(rate: float) -> int:
    return round(rate * 100)


def available_fonts() -> list[str]:
    """Các họ phông trong FONT_FILES có đủ file trên máy."""
    return [name for name, files in FONT_FILES.items()
            if all((FONT_DIR / f).exists() for f in files)]


def _font_names(family: str) -> tuple[str, str]:
    """Tên phông đã đăng ký với reportlab cho một họ phông (thường, đậm)."""
    stem = family.capitalize() + "VN"
    return stem, stem + "-Bold"


def _register_fonts(family: str = DEFAULT_FONT) -> None:
    if family not in FONT_FILES:
        raise ValueError(f"Họ phông không có trong FONT_FILES: {family!r}")
    regular, bold = _font_names(family)
    if regular not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(regular, str(FONT_DIR / FONT_FILES[family][0])))
        pdfmetrics.registerFont(TTFont(bold, str(FONT_DIR / FONT_FILES[family][1])))


class _Page:
    """Vẽ text và ghi bbox của các trường cần ground truth (gốc trên-trái, point)."""

    def __init__(self, c: canvas.Canvas, family: str = DEFAULT_FONT):
        self.c = c
        self.h = A4[1]
        self.font, self.font_bold = _font_names(family)
        self.bboxes: dict[str, list[float]] = {}

    def text(self, x, y, s, size=11, bold=False, field: str | None = None):
        font = self.font_bold if bold else self.font
        self.c.setFont(font, size)
        self.c.drawString(x, y, s)
        if field:
            w = pdfmetrics.stringWidth(s, font, size)
            top = self.h - y - size * 0.75
            bottom = self.h - y + size * 0.2
            self.bboxes[field] = [round(x, 1), round(top, 1), round(x + w, 1), round(bottom, 1)]

    def _width(self, s, size, bold):
        return pdfmetrics.stringWidth(s, self.font_bold if bold else self.font, size)

    def right(self, x_right, y, s, size=11, bold=False, field: str | None = None):
        self.text(x_right - self._width(s, size, bold), y, s, size, bold, field)

    def center(self, y, s, size=11, bold=False, field: str | None = None):
        self.text((A4[0] - self._width(s, size, bold)) / 2, y, s, size, bold, field)

    def rule(self, y, margin):
        self.c.line(margin, y, A4[0] - margin, y)


def _line_items(key: str, total: int) -> list[tuple[str, str, int, int, int]]:
    """Tách tổng tiền hàng thành 1-3 dòng (tên, đơn vị, số lượng, đơn giá, thành tiền)."""
    rng = random.Random(key)
    k = rng.randint(1, 3)
    if total < 3000 * k:  # tổng quá nhỏ để tách thành các dòng bội của 1.000
        k = 1
    parts, left = [], total
    for _ in range(k - 1):
        part = rng.randrange(1000, max(2000, left // 2), 1000)
        parts.append(part)
        left -= part
    parts.append(left)
    rows = []
    for part in parts:
        qty = rng.choice((1, 2, 4, 5, 8, 10))  # tiền là bội của 1000 nên chia hết
        rows.append((rng.choice(ITEMS), rng.choice(UNITS), qty, part // qty, part))
    return rows


def _invoice_a(pg: _Page, rec: InvoiceRecord) -> None:
    """Bố cục A: số hóa đơn và ngày ở góc phải, tên khách hàng nằm ở dòng dưới nhãn."""
    c = pg.c
    W, H = A4
    L = 60
    pg.text(L, H - 60, SELLER, 12, bold=True)
    pg.text(L, H - 76, "Mã số thuế: 0312345678", 10)
    pg.text(L, H - 90, "Địa chỉ: 12 Nguyễn Huệ, Quận 1, TP. Hồ Chí Minh", 10)
    pg.text(W - 230, H - 60, "HÓA ĐƠN GIÁ TRỊ GIA TĂNG", 13, bold=True)
    pg.text(W - 230, H - 78, f"Số hóa đơn: {rec.invoice_no}", 11, bold=True, field="invoice_no")
    pg.text(W - 230, H - 94, f"Ngày lập: {format_date(rec.invoice_date, rec.date_fmt)}", 11,
            field="invoice_date")
    pg.text(L, H - 150, "Họ tên người mua / Tên khách hàng:", 10)
    pg.text(L, H - 166, rec.customer_name, 12, bold=True, field="customer_name")
    c.line(L, H - 180, W - L, H - 180)
    pg.text(L, H - 200, "STT", 10, bold=True)
    pg.text(L + 40, H - 200, "Tên hàng hóa, dịch vụ", 10, bold=True)
    pg.text(W - 200, H - 200, "Thành tiền (VNĐ)", 10, bold=True)
    c.line(L, H - 208, W - L, H - 208)
    item = random.Random(rec.invoice_no).choice(ITEMS)
    pg.text(L, H - 226, "1", 10)
    pg.text(L + 40, H - 226, item, 10)
    pg.text(W - 200, H - 226, format_money(rec.amount_vnd, rec.money_fmt), 10)
    c.line(L, H - 300, W - L, H - 300)
    pg.text(W - 260, H - 320, "Cộng tiền hàng:", 10)
    pg.text(W - 150, H - 320, format_money(rec.amount_vnd, rec.money_fmt), 10, field="amount_vnd")
    pg.text(W - 260, H - 336, f"Thuế GTGT ({_pct(rec.vat_rate)}%):", 10)
    pg.text(W - 150, H - 336, format_money(rec.tax_vnd, rec.money_fmt), 10, field="tax_vnd")
    pg.text(W - 260, H - 352, "Tổng cộng thanh toán:", 10, bold=True)
    pg.text(W - 150, H - 352, format_money(rec.amount_vnd + rec.tax_vnd, rec.money_fmt), 10,
            bold=True)
    pg.text(L, H - 420, "Người mua hàng", 10, bold=True)
    pg.text(W - 200, H - 420, "Người bán hàng", 10, bold=True)


def _invoice_b(pg: _Page, rec: InvoiceRecord) -> None:
    """Bố cục B: hóa đơn bán hàng, tiêu đề giữa trang, nhãn và giá trị cùng dòng, có bảng hàng."""
    W, H = A4
    L = 50
    rng = random.Random("B" + rec.invoice_no)
    pg.text(L, H - 55, SELLER, 12, bold=True)
    pg.text(L, H - 70, "MST: 0312345678 - Điện thoại: 028 3822 1234", 9)
    pg.text(L, H - 83, "12 Nguyễn Huệ, Quận 1, TP. Hồ Chí Minh", 9)
    pg.center(H - 118, "HÓA ĐƠN BÁN HÀNG", 16, bold=True)
    pg.text(L, H - 148, f"Mã hóa đơn: {rec.invoice_no}", 11, field="invoice_no")
    pg.text(W / 2 + 30, H - 148, f"Ngày hóa đơn: {format_date(rec.invoice_date, rec.date_fmt)}",
            11, field="invoice_date")
    pg.text(L, H - 170, f"Đơn vị mua hàng: {rec.customer_name}", 11, field="customer_name")
    pg.text(L, H - 187, f"Địa chỉ: {rng.choice(ADDRESSES)}", 10)
    pg.text(L, H - 203, "Hình thức thanh toán: Chuyển khoản", 10)
    pg.rule(H - 214, L)
    y = H - 230
    pg.text(L, y, "STT", 10, bold=True)
    pg.text(L + 35, y, "Tên hàng hóa", 10, bold=True)
    pg.text(L + 255, y, "SL", 10, bold=True)
    pg.right(W - L - 110, y, "Đơn giá", 10, bold=True)
    pg.right(W - L, y, "Thành tiền", 10, bold=True)
    pg.rule(y - 8, L)
    for i, (name, _, qty, price, total) in enumerate(_line_items(rec.invoice_no, rec.amount_vnd)):
        y -= 24 if i == 0 else 18
        pg.text(L, y, str(i + 1), 10)
        pg.text(L + 35, y, name, 10)
        pg.text(L + 255, y, str(qty), 10)
        pg.right(W - L - 110, y, _dots(price), 10)
        pg.right(W - L, y, _dots(total), 10)
    y -= 14
    pg.rule(y, L)
    pg.text(L + 230, y - 20, "Tiền hàng trước thuế:", 10)
    pg.right(W - L, y - 20, format_money(rec.amount_vnd, rec.money_fmt), 10, field="amount_vnd")
    pg.text(L + 230, y - 37, f"Tiền thuế GTGT ({_pct(rec.vat_rate)}%):", 10)
    pg.right(W - L, y - 37, format_money(rec.tax_vnd, rec.money_fmt), 10, field="tax_vnd")
    pg.text(L + 230, y - 54, "Tổng thanh toán:", 10, bold=True)
    pg.right(W - L, y - 54, format_money(rec.amount_vnd + rec.tax_vnd, rec.money_fmt), 10,
             bold=True)
    pg.text(L + 30, y - 110, "Người mua hàng", 10, bold=True)
    pg.text(W - L - 130, y - 110, "Người bán hàng", 10, bold=True)


def _invoice_c(pg: _Page, rec: InvoiceRecord) -> None:
    """Bố cục C: theo mẫu bản thể hiện hóa đơn điện tử (ký hiệu, "Số:", ngày viết bằng chữ)."""
    W, H = A4
    L = 45
    rng = random.Random("C" + rec.invoice_no)
    pg.center(H - 50, "HÓA ĐƠN GIÁ TRỊ GIA TĂNG", 15, bold=True)
    pg.center(H - 66, "(Bản thể hiện của hóa đơn điện tử)", 9)
    pg.center(H - 82, format_date(rec.invoice_date, LONG_DATE), 10, field="invoice_date")
    pg.text(W - 140, H - 50, "Ký hiệu: 1C26TQT", 10)
    pg.text(W - 140, H - 66, f"Số: {rec.invoice_no}", 11, bold=True, field="invoice_no")
    pg.rule(H - 92, L)
    pg.text(L, H - 108, f"Đơn vị bán hàng: {SELLER}", 10)
    pg.text(L, H - 123, "Mã số thuế: 0312345678", 10)
    pg.text(L, H - 138, "Địa chỉ: 12 Nguyễn Huệ, Quận 1, TP. Hồ Chí Minh", 10)
    pg.text(L, H - 153, "Số tài khoản: 0071000123456 tại Ngân hàng TMCP Sài Gòn Mới", 10)
    pg.rule(H - 162, L)
    pg.text(L, H - 178, f"Họ tên người mua hàng: {rng.choice(PEOPLE)}", 10)
    pg.text(L, H - 193, f"Tên đơn vị: {rec.customer_name}", 10, field="customer_name")
    pg.text(L, H - 208, f"Mã số thuế: 03{rng.randrange(10_000_000, 99_999_999)}", 10)
    pg.text(L, H - 223, f"Địa chỉ: {rng.choice(ADDRESSES)}", 10)
    pg.text(L, H - 238, "Hình thức thanh toán: Chuyển khoản", 10)
    pg.text(W / 2 + 40, H - 238, "Đồng tiền thanh toán: VND", 10)
    pg.rule(H - 248, L)
    y = H - 263
    pg.text(L, y, "STT", 9, bold=True)
    pg.text(L + 30, y, "Tên hàng hóa, dịch vụ", 9, bold=True)
    pg.text(L + 215, y, "Đơn vị tính", 9, bold=True)
    pg.text(L + 280, y, "Số lượng", 9, bold=True)
    pg.right(W - L - 100, y, "Đơn giá", 9, bold=True)
    pg.right(W - L, y, "Thành tiền", 9, bold=True)
    pg.rule(y - 7, L)
    for i, (name, unit, qty, price, total) in enumerate(_line_items(rec.invoice_no, rec.amount_vnd)):
        y -= 22 if i == 0 else 17
        pg.text(L, y, str(i + 1), 10)
        pg.text(L + 30, y, name, 10)
        pg.text(L + 215, y, unit, 10)
        pg.text(L + 280, y, str(qty), 10)
        pg.right(W - L - 100, y, _dots(price), 10)
        pg.right(W - L, y, _dots(total), 10)
    y -= 12
    pg.rule(y, L)
    pg.text(L + 250, y - 18, "Cộng tiền hàng:", 10)
    pg.right(W - L, y - 18, format_money(rec.amount_vnd, rec.money_fmt), 10, field="amount_vnd")
    pg.text(L, y - 35, f"Thuế suất GTGT: {_pct(rec.vat_rate)}%", 10)
    pg.text(L + 250, y - 35, "Tiền thuế GTGT:", 10)
    pg.right(W - L, y - 35, format_money(rec.tax_vnd, rec.money_fmt), 10, field="tax_vnd")
    pg.text(L + 250, y - 52, "Tổng cộng tiền thanh toán:", 10, bold=True)
    pg.right(W - L, y - 52, format_money(rec.amount_vnd + rec.tax_vnd, rec.money_fmt), 10,
             bold=True)
    pg.rule(y - 62, L)
    pg.text(L + 60, y - 82, "Người mua hàng", 10, bold=True)
    pg.text(L + 52, y - 95, "(Ký, ghi rõ họ tên)", 9)
    pg.text(W - L - 170, y - 82, "Người bán hàng", 10, bold=True)
    pg.text(W - L - 195, y - 95, "(Ký, đóng dấu, ghi rõ họ tên)", 9)


def _delivery_a(pg: _Page, rec: DeliveryRecord) -> None:
    """Bố cục A: số phiếu và ngày ở góc phải, tên khách hàng nằm ở dòng dưới nhãn."""
    c = pg.c
    W, H = A4
    L = 60
    pg.text(L, H - 60, SELLER, 12, bold=True)
    pg.text(L, H - 76, "Địa chỉ kho: Lô B2, KCN Tân Bình, TP. Hồ Chí Minh", 10)
    pg.text(W - 240, H - 60, "PHIẾU GIAO HÀNG", 14, bold=True)
    pg.text(W - 240, H - 78, f"Số phiếu: {rec.delivery_id}", 11, bold=True, field="delivery_id")
    pg.text(W - 240, H - 94, f"Ngày giao: {format_date(rec.delivery_date, rec.date_fmt)}", 11,
            field="delivery_date")
    pg.text(L, H - 150, "Khách hàng nhận:", 10)
    pg.text(L, H - 166, rec.customer_name, 12, bold=True, field="customer_name")
    pg.text(L, H - 190, "Đơn hàng tham chiếu:", 10)
    pg.text(L + 130, H - 190, rec.order_ref, 10, bold=True, field="order_ref")
    c.line(L, H - 205, W - L, H - 205)
    pg.text(L, H - 224, "STT      Mô tả hàng hóa                    Ghi chú", 10, bold=True)
    c.line(L, H - 232, W - L, H - 232)
    rng = random.Random(rec.delivery_id)
    for i in range(rng.randint(2, 4)):
        pg.text(L, H - 252 - i * 18, f"{i + 1}        {rng.choice(ITEMS)}", 10)
    pg.text(L, H - 420, "Người giao hàng", 10, bold=True)
    pg.text(W - 200, H - 420, "Người nhận hàng", 10, bold=True)


def _delivery_b(pg: _Page, rec: DeliveryRecord) -> None:
    """Bố cục B: biên bản giao nhận, tiêu đề giữa trang, mọi nhãn và giá trị cùng dòng."""
    W, H = A4
    L = 50
    rng = random.Random("B" + rec.delivery_id)
    pg.text(L, H - 55, SELLER, 12, bold=True)
    pg.text(L, H - 70, "Kho hàng: Lô B2, KCN Tân Bình, TP. Hồ Chí Minh", 9)
    pg.center(H - 110, "BIÊN BẢN GIAO NHẬN HÀNG HÓA", 15, bold=True)
    pg.text(L, H - 140, f"Số biên bản: {rec.delivery_id}", 11, field="delivery_id")
    pg.text(W / 2 + 30, H - 140, f"Ngày giao hàng: {format_date(rec.delivery_date, rec.date_fmt)}",
            11, field="delivery_date")
    pg.text(L, H - 165, f"Bên giao: {SELLER}", 10)
    pg.text(L, H - 182, f"Bên nhận: {rec.customer_name}", 11, field="customer_name")
    pg.text(L, H - 199, f"Địa chỉ giao hàng: {rng.choice(ADDRESSES)}", 10)
    pg.text(L, H - 216, f"Theo đơn đặt hàng số: {rec.order_ref}", 10, field="order_ref")
    pg.rule(H - 227, L)
    y = H - 243
    pg.text(L, y, "STT", 10, bold=True)
    pg.text(L + 35, y, "Tên hàng", 10, bold=True)
    pg.text(L + 270, y, "ĐVT", 10, bold=True)
    pg.text(L + 330, y, "Số lượng", 10, bold=True)
    pg.text(L + 410, y, "Ghi chú", 10, bold=True)
    pg.rule(y - 8, L)
    for i in range(rng.randint(2, 4)):
        y -= 24 if i == 0 else 18
        pg.text(L, y, str(i + 1), 10)
        pg.text(L + 35, y, rng.choice(ITEMS), 10)
        pg.text(L + 270, y, rng.choice(UNITS), 10)
        pg.text(L + 330, y, str(rng.randint(1, 60)), 10)
    y -= 14
    pg.rule(y, L)
    pg.text(L, y - 20, "Hai bên xác nhận hàng hóa đã được giao đủ số lượng, đúng quy cách.", 10)
    pg.text(L + 30, y - 70, "Đại diện bên giao", 10, bold=True)
    pg.text(W - L - 140, y - 70, "Đại diện bên nhận", 10, bold=True)


def _delivery_c(pg: _Page, rec: DeliveryRecord) -> None:
    """Bố cục C: phiếu giao hàng có khối số phiếu/ngày bên phải tiêu đề, mã phiếu có dấu "/"."""
    W, H = A4
    L = 45
    rng = random.Random("C" + rec.delivery_id)
    pg.text(L, H - 50, SELLER, 11, bold=True)
    pg.text(L, H - 64, "Lô B2, KCN Tân Bình, TP. Hồ Chí Minh", 9)
    pg.right(W - L, H - 50, "Mẫu số: 02-GH", 9)
    pg.text(L, H - 104, "PHIẾU GIAO HÀNG", 17, bold=True)
    pg.text(L, H - 120, "Liên 2: Giao khách hàng", 9)
    pg.text(W - 215, H - 104, f"Số phiếu: {rec.delivery_id}", 11, bold=True, field="delivery_id")
    pg.text(W - 215, H - 120, f"Ngày giao: {format_date(rec.delivery_date, rec.date_fmt)}", 11,
            field="delivery_date")
    pg.rule(H - 132, L)
    pg.text(L, H - 150, f"Khách hàng nhận: {rec.customer_name}", 11, field="customer_name")
    pg.text(L, H - 167, f"Địa chỉ nhận: {rng.choice(ADDRESSES)}", 10)
    pg.text(L, H - 184, f"Người nhận: {rng.choice(PEOPLE)}", 10)
    pg.text(L, H - 201, f"Đơn hàng tham chiếu: {rec.order_ref}", 10, field="order_ref")
    pg.text(W / 2 + 60, H - 201, "Kho xuất: Kho Tân Bình", 10)
    pg.rule(H - 212, L)
    y = H - 228
    pg.text(L, y, "STT", 10, bold=True)
    pg.text(L + 35, y, "Mã hàng", 10, bold=True)
    pg.text(L + 120, y, "Mô tả hàng hóa", 10, bold=True)
    pg.right(W - L, y, "Số lượng", 10, bold=True)
    pg.rule(y - 8, L)
    for i in range(rng.randint(2, 5)):
        y -= 24 if i == 0 else 18
        pg.text(L, y, str(i + 1), 10)
        pg.text(L + 35, y, f"VT{rng.randrange(100, 999)}", 10)
        pg.text(L + 120, y, rng.choice(ITEMS), 10)
        pg.right(W - L, y, str(rng.randint(1, 60)), 10)
    y -= 14
    pg.rule(y, L)
    pg.text(L + 10, y - 40, "Người lập phiếu", 10, bold=True)
    pg.center(y - 40, "Thủ kho", 10, bold=True)
    pg.right(W - L - 10, y - 40, "Người nhận hàng", 10, bold=True)


INVOICE_LAYOUTS = {"A": _invoice_a, "B": _invoice_b, "C": _invoice_c}
DELIVERY_LAYOUTS = {"A": _delivery_a, "B": _delivery_b, "C": _delivery_c}


def _render(layout_fn, rec, path: Path) -> dict:
    _register_fonts(rec.font)
    c = canvas.Canvas(str(path), pagesize=A4)
    pg = _Page(c, rec.font)
    layout_fn(pg, rec)
    c.showPage()
    c.save()
    return pg.bboxes


def render_invoice_pdf(rec: InvoiceRecord, path: Path) -> dict:
    return _render(INVOICE_LAYOUTS[rec.layout], rec, path)


def render_delivery_pdf(rec: DeliveryRecord, path: Path) -> dict:
    return _render(DELIVERY_LAYOUTS[rec.layout], rec, path)


def _field(value, raw: str, bbox) -> dict:
    return {"value": value, "raw": raw, "bbox": bbox}


def build_invoice(rng: random.Random, idx: int) -> InvoiceRecord:
    amount = rng.randrange(5_000_000, 2_000_000_000, 1000)
    return InvoiceRecord(
        invoice_no=f"HD-2026-{idx:05d}",
        customer_name=rng.choice(CUSTOMERS),
        invoice_date=date(2026, 1, 1) + timedelta(days=rng.randrange(0, 300)),
        amount_vnd=amount,
        tax_vnd=amount // 10,
        money_fmt=rng.randrange(4),
        date_fmt=rng.randrange(2),
    )


def build_delivery(rng: random.Random, idx: int) -> DeliveryRecord:
    return DeliveryRecord(
        delivery_id=f"PGH-{idx:05d}",
        customer_name=rng.choice(CUSTOMERS),
        delivery_date=date(2026, 1, 1) + timedelta(days=rng.randrange(0, 300)),
        order_ref=f"DH-2026-{rng.randrange(1000, 9999)}",
        money_fmt=rng.randrange(4),
        date_fmt=rng.randrange(2),
    )


def _pick_customer(rng: random.Random) -> str:
    if rng.random() < OFF_MASTER_RATE:
        return rng.choice(CUSTOMERS_OFF_MASTER)
    return rng.choice(CUSTOMER_MASTER)


# Định dạng ngày theo bố cục của bộ benchmark (bố cục C của hóa đơn luôn viết ngày bằng chữ).
_BENCH_DATE_FMTS = {"A": (0, 1), "B": (0, 2), "C": (0, 2)}


BENCH_FISCAL_YEAR = 2026


def fiscal_period(year: int) -> tuple[date, date]:
    """Kỳ kiểm toán của bộ benchmark: năm dương lịch `year`."""
    return date(year, 1, 1), date(year, 12, 31)


def build_bench_invoice(rng: random.Random, idx: int, layout: str,
                        year: int = BENCH_FISCAL_YEAR, font: str = DEFAULT_FONT) -> InvoiceRecord:
    amount = rng.randrange(5_000_000, 2_000_000_000, 1000)
    rate = rng.choice(VAT_RATES)
    return InvoiceRecord(
        invoice_no=f"{idx:08d}" if layout == "C" else f"HD-{year}-{idx:05d}",
        customer_name=_pick_customer(rng),
        invoice_date=date(year, 1, 1) + timedelta(days=rng.randrange(0, 300)),
        amount_vnd=amount,
        tax_vnd=amount * _pct(rate) // 100,
        money_fmt=rng.randrange(4),
        date_fmt=LONG_DATE if layout == "C" else rng.choice(_BENCH_DATE_FMTS[layout]),
        vat_rate=rate,
        layout=layout,
        font=font,
    )


def build_bench_delivery(rng: random.Random, idx: int, layout: str,
                         year: int = BENCH_FISCAL_YEAR, font: str = DEFAULT_FONT) -> DeliveryRecord:
    delivery_id = {"B": f"BBGN-{year}-{idx:04d}", "C": f"GH/{year}/{idx:05d}"}.get(
        layout, f"PGH-{idx:05d}")
    return DeliveryRecord(
        delivery_id=delivery_id,
        customer_name=_pick_customer(rng),
        delivery_date=date(year, 1, 1) + timedelta(days=rng.randrange(0, 300)),
        order_ref=f"DH-{year}-{rng.randrange(1000, 9999)}",
        money_fmt=rng.randrange(4),
        date_fmt=rng.choice(_BENCH_DATE_FMTS[layout]),
        layout=layout,
        font=font,
    )


def _out_of_period_date(rng: random.Random, year: int) -> date:
    """Ngày thật sự nằm ngoài kỳ: 31 ngày đầu năm sau hoặc 31 ngày cuối năm trước (chứng từ
    quanh thời điểm chia cắt niên độ)."""
    if rng.random() < 0.5:
        return date(year + 1, 1, 1) + timedelta(days=rng.randrange(0, 31))
    return date(year - 1, 12, 1) + timedelta(days=rng.randrange(0, 31))


def invoice_ground_truth(rec: InvoiceRecord, bboxes: dict) -> dict:
    return {
        "invoice_no": _field(normalize_code(rec.invoice_no), rec.invoice_no,
                             bboxes.get("invoice_no")),
        "invoice_date": _field(rec.invoice_date.isoformat(),
                               format_date(rec.invoice_date, rec.date_fmt),
                               bboxes.get("invoice_date")),
        "customer_name": _field(normalize_text(rec.customer_name), rec.customer_name,
                                bboxes.get("customer_name")),
        "amount_vnd": _field(rec.amount_vnd, format_money(rec.amount_vnd, rec.money_fmt),
                             bboxes.get("amount_vnd")),
        "tax_vnd": _field(rec.tax_vnd, format_money(rec.tax_vnd, rec.money_fmt),
                          bboxes.get("tax_vnd")),
    }


def delivery_ground_truth(rec: DeliveryRecord, bboxes: dict) -> dict:
    return {
        "delivery_id": _field(normalize_code(rec.delivery_id), rec.delivery_id,
                              bboxes.get("delivery_id")),
        "delivery_date": _field(rec.delivery_date.isoformat(),
                                format_date(rec.delivery_date, rec.date_fmt),
                                bboxes.get("delivery_date")),
        "customer_name": _field(normalize_text(rec.customer_name), rec.customer_name,
                                bboxes.get("customer_name")),
        "order_ref": _field(normalize_code(rec.order_ref), rec.order_ref,
                            bboxes.get("order_ref")),
    }


def rasterize_pdf(pdf_path: Path, dpi: int = DPI) -> Image.Image:
    with fitz.open(str(pdf_path)) as doc:
        pix = doc[0].get_pixmap(dpi=dpi, alpha=False)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")


def _add_stamp(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Con dấu tròn màu đỏ, bán trong suốt, đặt ngẫu nhiên ở vùng số tiền và chữ ký."""
    w, h = img.size
    r = int(0.085 * w)  # đường kính khoảng 3,6 cm trên trang A4
    cx = int(rng.uniform(0.45, 0.85) * w)
    cy = int(rng.uniform(0.30, 0.60) * h)
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    red = (200, 30, 40, 150)
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=red, width=max(3, r // 22))
    r2 = int(r * 0.68)
    d.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], outline=red, width=max(2, r // 44))
    font = ImageFont.truetype(FONT_BOLD, max(12, r // 5))
    for dy, s in ((-0.25, "QUANTUM"), (0.05, "M.S.D.N"), (0.33, "0312345678")):
        tw = d.textlength(s, font=font)
        d.text((cx - tw / 2, cy + dy * r - font.size / 2), s, font=font, fill=red)
    return Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB")


def _shade(img: Image.Image, low: float, rng: np.random.Generator) -> Image.Image:
    """Ánh sáng không đều: độ sáng giảm tuyến tính từ 1 xuống `low` theo một hướng ngẫu nhiên."""
    arr = np.asarray(img).astype(np.float32)
    h, w = arr.shape[:2]
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    proj = (np.linspace(-0.5, 0.5, w, dtype=np.float32)[None, :] * np.cos(theta)
            + np.linspace(-0.5, 0.5, h, dtype=np.float32)[:, None] * np.sin(theta))
    t = (proj - proj.min()) / (proj.max() - proj.min())
    gain = low + (1.0 - low) * t
    return Image.fromarray(np.clip(arr * gain[..., None], 0, 255).astype(np.uint8))


def augment(img: Image.Image, level: str, seed: int) -> Image.Image:
    """Nhiễu kiểu scan theo NOISE_LEVELS[level]. 'clean' trả về ảnh gốc."""
    p = NOISE_LEVELS[level]
    rng = np.random.default_rng(seed)
    if p.get("stamp"):
        img = _add_stamp(img, np.random.default_rng(seed + 1))
    if p["rot"]:
        angle = float(rng.uniform(-p["rot"], p["rot"]))
        img = img.rotate(angle, resample=Image.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    if p["blur"]:
        img = img.filter(ImageFilter.GaussianBlur(radius=p["blur"]))
    if p["contrast"] != 1.0:
        img = ImageEnhance.Contrast(img).enhance(p["contrast"])
    if p.get("shade"):
        img = _shade(img, p["shade"], np.random.default_rng(seed + 2))
    if p["noise"]:
        arr = np.asarray(img).astype(np.float32)
        arr += rng.normal(0.0, p["noise"], size=arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if p.get("scale"):
        w, h = img.size
        img = img.resize((round(w * p["scale"]), round(h * p["scale"])), Image.LANCZOS)
    if p.get("jpeg"):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=p["jpeg"])
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


def _stable_seed(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode("utf-8")).hexdigest()[:8], 16)


def load_variant(samples: Path, gt: dict, level: str) -> Image.Image:
    """Ảnh của một chứng từ ở một mức nhiễu: đọc file PNG nếu đã lưu, không thì dựng lại từ PDF."""
    name = (gt.get("variants") or {}).get(level)
    if name and (samples / name).exists():
        return Image.open(samples / name).convert("RGB")
    base = rasterize_pdf(samples / gt["pdf"])
    return augment(base, level, seed=_stable_seed(gt["seed"], gt["doc_id"], level))


def generate(out_dir: Path, n_per_type: int = 50, seed: int = 20260401,
             levels: tuple[str, ...] = ("clean", "medium", "heavy")) -> dict:
    """Sinh n_per_type hóa đơn và n_per_type phiếu giao, mỗi tài liệu ở mọi mức nhiễu.

    Ra: out_dir/{doc_id}.pdf (bản vector gốc), out_dir/{doc_id}_{level}.png,
    out_dir/{doc_id}.json (ground truth). Dùng seed cố định để tái lập.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    stats = {"docs": 0, "images": 0}
    for kind in ("invoice", "delivery"):
        for i in range(1, n_per_type + 1):
            prefix = "INV" if kind == "invoice" else "DLV"
            doc_id = f"{prefix}-{i:03d}"
            pdf = out_dir / f"{doc_id}.pdf"
            if kind == "invoice":
                rec = build_invoice(rng, i)
                bboxes = render_invoice_pdf(rec, pdf)
                fields = invoice_ground_truth(rec, bboxes)
            else:
                rec = build_delivery(rng, i)
                bboxes = render_delivery_pdf(rec, pdf)
                fields = delivery_ground_truth(rec, bboxes)
            base = rasterize_pdf(pdf)
            variants = {}
            for lvl in levels:
                img = augment(base, lvl, seed=_stable_seed(seed, doc_id, lvl))
                name = f"{doc_id}_{lvl}.png"
                img.save(out_dir / name, dpi=(DPI, DPI))
                variants[lvl] = name
                stats["images"] += 1
            gt = {
                "doc_id": doc_id,
                "doc_type": kind,
                "pdf": pdf.name,
                "variants": variants,
                "fields": fields,
            }
            (out_dir / f"{doc_id}.json").write_text(
                json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
            stats["docs"] += 1
    return stats


def generate_bench(out_dir: Path, n_per_layout: int = 40, n_dev: int = 10, seed: int = BENCH_SEED,
                   layouts: tuple[str, ...] = ("A", "B", "C"),
                   levels: tuple[str, ...] = BENCH_LEVELS, save_images: bool = False,
                   fonts: tuple[str, ...] = (DEFAULT_FONT,),
                   fiscal_year: int = BENCH_FISCAL_YEAR,
                   out_of_period_rate: float = 0.0, id_offset: int = 0) -> dict:
    """Bộ benchmark: n_per_layout hóa đơn và n_per_layout phiếu giao cho mỗi bố cục và mỗi phông.

    n_dev chứng từ đầu của mỗi bố cục thuộc phần "dev" (dùng khi chỉnh bộ trích trường), còn lại
    là "test" (chỉ dùng để báo cáo). Mỗi chứng từ có bộ sinh ngẫu nhiên riêng theo doc_id, nên
    thêm bố cục mới không làm đổi chứng từ đã có. Ra: {doc_id}.pdf, {doc_id}.json và
    customers.txt (danh mục khách hàng, mỗi dòng một tên). Ảnh nhiễu chỉ lưu khi save_images.

    `fonts`: các họ phông (xem FONT_FILES); chứng từ của phông khác phông mặc định có doc_id kèm
    tên phông. `out_of_period_rate`: tỉ lệ chứng từ có ngày thật sự nằm ngoài kỳ kiểm toán
    `fiscal_year` (để việc gắn cờ ngày ngoài kỳ có cái giá đo được). `id_offset` cộng vào số thứ
    tự dùng để đặt số chứng từ, để hai bộ không trùng mã. Với tham số mặc định, bộ sinh ra giống
    hệt bộ benchmark v2.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"docs": 0, "images": 0}
    period = fiscal_period(fiscal_year)
    for kind in ("invoice", "delivery"):
        prefix = "INV" if kind == "invoice" else "DLV"
        date_attr = "invoice_date" if kind == "invoice" else "delivery_date"
        for fi, font in enumerate(fonts):
            for li, layout in enumerate(layouts):
                for i in range(1, n_per_layout + 1):
                    doc_id = f"{prefix}-{layout}{i:03d}"
                    if font != DEFAULT_FONT:
                        doc_id += f"-{font}"
                    idx = id_offset + li * 1000 + fi * 100 + i
                    rng = random.Random(_stable_seed(seed, doc_id))
                    pdf = out_dir / f"{doc_id}.pdf"
                    build = build_bench_invoice if kind == "invoice" else build_bench_delivery
                    rec = build(rng, idx, layout, fiscal_year, font)
                    if out_of_period_rate and rng.random() < out_of_period_rate:
                        setattr(rec, date_attr, _out_of_period_date(rng, fiscal_year))
                    if kind == "invoice":
                        fields = invoice_ground_truth(rec, render_invoice_pdf(rec, pdf))
                    else:
                        fields = delivery_ground_truth(rec, render_delivery_pdf(rec, pdf))
                    variants = {}
                    if save_images:
                        base = rasterize_pdf(pdf)
                        for lvl in levels:
                            img = augment(base, lvl, seed=_stable_seed(seed, doc_id, lvl))
                            name = f"{doc_id}_{lvl}.png"
                            img.save(out_dir / name, dpi=(DPI, DPI))
                            variants[lvl] = name
                            stats["images"] += 1
                    gt = {
                        "doc_id": doc_id,
                        "doc_type": kind,
                        "layout": layout,
                        "font": font,
                        "split": "dev" if i <= n_dev else "test",
                        "pdf": pdf.name,
                        "seed": seed,
                        "levels": list(levels),
                        "variants": variants,
                        "customer_in_master": rec.customer_name in CUSTOMER_MASTER,
                        "vat_rate": getattr(rec, "vat_rate", None),
                        "period": [d.isoformat() for d in period],
                        "in_period": period[0] <= getattr(rec, date_attr) <= period[1],
                        "fields": fields,
                    }
                    (out_dir / f"{doc_id}.json").write_text(
                        json.dumps(gt, ensure_ascii=False, indent=2), encoding="utf-8")
                    stats["docs"] += 1
    (out_dir / "customers.txt").write_text("\n".join(CUSTOMER_MASTER) + "\n", encoding="utf-8")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/docai_samples")
    ap.add_argument("--n", type=int, default=50,
                    help="số hóa đơn và số phiếu giao (với --bench: cho mỗi bố cục)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--bench", action="store_true", help="sinh bộ benchmark nhiều bố cục")
    ap.add_argument("--dev", type=int, default=10, help="--bench: số chứng từ dev mỗi bố cục")
    ap.add_argument("--layouts", default="ABC", help="--bench: các bố cục, ví dụ ABC")
    ap.add_argument("--save-images", action="store_true", help="--bench: lưu cả ảnh nhiễu PNG")
    ap.add_argument("--fonts", default=DEFAULT_FONT,
                    help=f"--bench: các họ phông, cách nhau bằng dấu phẩy ({', '.join(FONT_FILES)})")
    ap.add_argument("--fiscal-year", type=int, default=BENCH_FISCAL_YEAR,
                    help="--bench: năm của kỳ kiểm toán")
    ap.add_argument("--out-of-period", type=float, default=0.0,
                    help="--bench: tỉ lệ chứng từ có ngày nằm ngoài kỳ kiểm toán")
    ap.add_argument("--id-offset", type=int, default=0,
                    help="--bench: cộng vào số thứ tự đặt số chứng từ (để các bộ không trùng mã)")
    args = ap.parse_args()
    if args.bench:
        print(generate_bench(Path(args.out), args.n, args.dev, args.seed or BENCH_SEED,
                             tuple(args.layouts), save_images=args.save_images,
                             fonts=tuple(args.fonts.split(",")), fiscal_year=args.fiscal_year,
                             out_of_period_rate=args.out_of_period, id_offset=args.id_offset))
    else:
        print(generate(Path(args.out), args.n, args.seed or 20260401))


if __name__ == "__main__":
    main()
