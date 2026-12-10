"""Chuẩn hóa giá trị trường để so sánh OCR với ground truth.

Dạng chuẩn: số tiền là int VNĐ (550000000), ngày là ISO yyyy-mm-dd,
mã số là chuỗi in hoa không khoảng trắng.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date

_CURRENCY_RE = re.compile(r"(vnđ|vnd|đồng|dong|₫|đ)\b", re.IGNORECASE)
_AMOUNT_BODY_RE = re.compile(r"^\d{1,3}([.,\s]\d{3})+$|^\d+$")
_DATE_DMY_RE = re.compile(r"^\s*(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{4})\s*$")
_DATE_ISO_RE = re.compile(r"^\s*(\d{4})-(\d{2})-(\d{2})\s*$")


def normalize_amount(value) -> int | None:
    """Trả về số tiền nguyên VNĐ, hoặc None nếu không parse được.

    Chấp nhận: "550.000.000 VNĐ", "550,000,000", "550 000 000 đ", "550000000", 550000000.
    Từ chối: phần thập phân ("55.00"), chữ cái còn sót, rỗng.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(round(value)) if value >= 0 and value == value else None
    s = unicodedata.normalize("NFC", str(value)).strip()
    s = _CURRENCY_RE.sub("", s).strip()
    s = s.replace("\u00a0", " ")
    if not s or not _AMOUNT_BODY_RE.match(s):
        return None
    digits = re.sub(r"[.,\s]", "", s)
    return int(digits)


def normalize_date(value) -> str | None:
    """Trả về 'yyyy-mm-dd' hợp lệ, hoặc None.

    Chấp nhận dd/mm/yyyy, dd-mm-yyyy, dd.mm.yyyy và yyyy-mm-dd. Ngày không tồn tại
    (ví dụ 31/02/2026) trả về None.
    """
    if value is None:
        return None
    if isinstance(value, date):
        return value.isoformat()
    s = unicodedata.normalize("NFC", str(value))
    m = _DATE_DMY_RE.match(s)
    if m:
        d, mo, y = (int(g) for g in m.groups())
    else:
        m = _DATE_ISO_RE.match(s)
        if not m:
            return None
        y, mo, d = (int(g) for g in m.groups())
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return None


def normalize_code(value) -> str | None:
    """Mã số (invoice_no, delivery_id, order_ref): in hoa, bỏ khoảng trắng."""
    if value is None:
        return None
    s = unicodedata.normalize("NFC", str(value))
    s = re.sub(r"\s+", "", s).upper()
    return s or None


def normalize_text(value) -> str | None:
    """Tên khách hàng: NFC, gộp khoảng trắng, không phân biệt hoa thường."""
    if value is None:
        return None
    s = unicodedata.normalize("NFC", str(value))
    s = re.sub(r"\s+", " ", s).strip().casefold()
    return s or None


NORMALIZERS = {
    "invoice_no": normalize_code,
    "delivery_id": normalize_code,
    "order_ref": normalize_code,
    "invoice_date": normalize_date,
    "delivery_date": normalize_date,
    "amount_vnd": normalize_amount,
    "tax_vnd": normalize_amount,
    "customer_name": normalize_text,
}
