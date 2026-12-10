"""Mức trọng yếu: đọc giấy làm việc A710 và tách khoản mục trọng yếu khỏi tổng thể chọn mẫu.

Giấy làm việc A710 (xác định mức trọng yếu) là file Excel do kiểm toán viên lập. Parser tìm
giá trị theo NHÃN dòng chứ không theo địa chỉ ô, nên dùng được cho file A710 của khách hàng
khác miễn là giữ các nhãn tiếng Việt chuẩn của mẫu. Mỗi dòng có dạng:

    <nhãn> | <ký hiệu công thức, tùy chọn> | <Kế hoạch> | <Thực hiện> | <bản tiếng Anh ...>

Giá trị lấy là cột "Thực hiện" (số thứ hai của dãy số liền sau nhãn); dòng chỉ có một số thì
lấy số đó.

Cách dùng trong chọn mẫu (xem `partition_population`): giao dịch có |giá trị| >= mức trọng yếu
thực hiện là khoản mục trọng yếu, kiểm tra 100% và không đưa vào bộ tối ưu chọn mẫu.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd

# Nhãn dòng trên mẫu A710, viết ở dạng đã gập (không dấu, chữ thường). Dòng được nhận khi ô
# nhãn BẮT ĐẦU bằng một trong các chuỗi này, để các dòng "Tỷ lệ sử dụng để ước tính mức trọng
# yếu thực hiện" không bị nhận nhầm.
LABELS = {
    "overall": ("muc trong yeu tong the",),
    "performance": ("muc trong yeu thuc hien", "muc do trong yeu thuc hien"),
    "trivial": ("nguong sai sot co the bo qua", "nguong sai sot khong dang ke"),
}
FIELD_NAMES = {
    "overall": "Mức trọng yếu tổng thể",
    "performance": "Mức trọng yếu thực hiện",
    "trivial": "Ngưỡng sai sót có thể bỏ qua",
}
_CLIENT_RX = re.compile(r"^\s*tên\s*kh\s*:\s*(.+)$", re.IGNORECASE)
_PERIOD_RX = re.compile(r"ngày kết thúc\s*:\s*(\d{1,2})/(\d{1,2})/(\d{4})", re.IGNORECASE)
WORKPAPER_GLOB = "A710*.xlsx"


class MaterialityError(ValueError):
    """Không đọc được mức trọng yếu từ file, hoặc các mức không nhất quán."""


@dataclass(frozen=True)
class Materiality:
    overall: float       # mức trọng yếu tổng thể
    performance: float   # mức trọng yếu thực hiện
    trivial: float       # ngưỡng sai sót có thể bỏ qua
    client: str | None = None
    period_end: date | None = None
    source: str = "nhập tay"

    def __post_init__(self) -> None:
        if not (self.overall >= self.performance >= self.trivial > 0):
            raise MaterialityError(
                "Cần: mức trọng yếu tổng thể >= mức trọng yếu thực hiện >= ngưỡng bỏ qua > 0 "
                f"(nhận được {self.overall:,.0f} / {self.performance:,.0f} / {self.trivial:,.0f})")

    def as_rows(self) -> list[tuple[str, str]]:
        """Các dòng (mục, giá trị) để ghi vào working paper."""
        rows = [(FIELD_NAMES[k], f"{getattr(self, k):,.0f} VNĐ") for k in FIELD_NAMES]
        rows.append(("Nguồn mức trọng yếu", self.source))
        if self.client:
            rows.append(("Khách hàng trên A710", self.client))
        if self.period_end:
            rows.append(("Ngày kết thúc kỳ trên A710", self.period_end.isoformat()))
        return rows


def _fold(text) -> str:
    s = unicodedata.normalize("NFD", str(text).casefold().replace("đ", "d"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join(s.split())


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v


def _values_after(cells: list, start: int) -> list[float]:
    """Dãy số liền nhau đứng sau ô nhãn; ô chữ trước số đầu tiên (ký hiệu công thức) bị bỏ qua."""
    run: list[float] = []
    for v in cells[start + 1:]:
        if v is None:
            continue
        if _is_number(v):
            run.append(float(v))
        elif run:
            break
    return run


def parse_a710(source, sheet: str | int = 0) -> Materiality:
    """Đọc một sheet A710. `source` là đường dẫn hoặc file-like (upload)."""
    import openpyxl  # import muộn: chỉ cần khi đọc giấy làm việc

    wb = openpyxl.load_workbook(source, data_only=True, read_only=True)
    try:
        ws = wb[sheet] if isinstance(sheet, str) else wb.worksheets[sheet]
        found: dict[str, float] = {}
        client, period_end = None, None
        for row in ws.iter_rows(values_only=True):
            cells = list(row)
            for i, v in enumerate(cells):
                if not isinstance(v, str):
                    continue
                if client is None and (m := _CLIENT_RX.match(v)):
                    client = m.group(1).strip()
                if period_end is None and (m := _PERIOD_RX.search(v)):
                    d, mo, y = (int(g) for g in m.groups())
                    period_end = date(y, mo, d)
                folded = _fold(v)
                for key, prefixes in LABELS.items():
                    if key in found or not folded.startswith(prefixes):
                        continue
                    run = _values_after(cells, i)
                    if run:
                        found[key] = run[1] if len(run) > 1 else run[0]
                break  # chỉ ô chữ đầu tiên của dòng là ô nhãn
        sheet_name = ws.title
    finally:
        wb.close()
    missing = [FIELD_NAMES[k] for k in LABELS if k not in found]
    if missing:
        raise MaterialityError(f"Không tìm thấy dòng: {', '.join(missing)}")
    name = Path(source).name if isinstance(source, (str, Path)) else getattr(source, "name", "file tải lên")
    return Materiality(found["overall"], found["performance"], found["trivial"], client=client,
                       period_end=period_end, source=f"A710: {name} (sheet {sheet_name})")


def find_workpapers(*roots: Path) -> list[Path]:
    """Các file A710 có trên đĩa dưới những thư mục cho trước (tìm đệ quy, bỏ file tạm của Excel)."""
    seen: dict[Path, None] = {}
    for root in roots:
        root = Path(root)
        if root.is_dir():
            for p in sorted(root.rglob(WORKPAPER_GLOB)):
                if not p.name.startswith("~$"):
                    seen.setdefault(p.resolve(), None)
    return list(seen)


def matches_period(mat: Materiality, period_start, period_end) -> bool:
    """Ngày kết thúc kỳ trên A710 có nằm trong kỳ dữ liệu [period_start, period_end] không."""
    if mat.period_end is None:
        return False
    lo, hi = (pd.Timestamp(x) for x in (period_start, period_end))
    if pd.isna(lo) or pd.isna(hi):
        return False
    return lo.date() <= mat.period_end <= hi.date()


def partition_population(report: pd.DataFrame, performance: float | None) -> dict[str, pd.DataFrame]:
    """Tách báo cáo rủi ro thành ba phần theo giá trị giao dịch.

    - "key": |giá trị| >= mức trọng yếu thực hiện -> kiểm tra 100%, không chọn mẫu.
      (Khi không có mức trọng yếu thì phần này rỗng.)
    - "non_positive": giá trị <= 0 (hóa đơn điều chỉnh giảm, hóa đơn hủy) -> xem xét riêng;
      không đưa vào chọn mẫu vì phương pháp theo đơn vị tiền tệ cần giá trị dương.
    - "sampling": phần còn lại, là tổng thể đưa vào các phương pháp chọn mẫu.
    """
    amount = report["amount_vnd"].astype(float)
    is_key = amount.abs() >= performance if performance else pd.Series(False, index=report.index)
    non_pos = (amount <= 0) & ~is_key
    return {"key": report[is_key], "non_positive": report[non_pos],
            "sampling": report[~is_key & ~non_pos]}


def partition_summary(parts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    labels = {"key": "Khoản mục trọng yếu (kiểm tra 100%)",
              "non_positive": "Giá trị <= 0 (điều chỉnh giảm / hủy, xem xét riêng)",
              "sampling": "Tổng thể chọn mẫu"}
    total = sum(float(p["amount_vnd"].astype(float).sum()) for p in parts.values())
    rows = []
    for key, label in labels.items():
        value = float(parts[key]["amount_vnd"].astype(float).sum())
        rows.append({"Phần": label, "Số giao dịch": len(parts[key]), "Giá trị (VNĐ)": value,
                     "Tỷ trọng giá trị": value / total if total else float("nan")})
    return pd.DataFrame(rows)

