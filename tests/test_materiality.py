"""Test đọc giấy làm việc A710 (mức trọng yếu) và tách khoản mục trọng yếu khỏi tổng thể chọn mẫu."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from revenue_audit.app.materiality import (  # noqa: E402
    Materiality,
    MaterialityError,
    find_workpapers,
    matches_period,
    parse_a710,
    partition_population,
    partition_summary,
)

REAL_A710 = REPO_ROOT / "data" / "raw" / "real_2025" / "A710_materiality_2025.xlsx"
needs_real = pytest.mark.skipif(not REAL_A710.exists(), reason="chưa có giấy làm việc A710 thật")


def _write_workpaper(path: Path, rows: list[tuple[int, int, list]]) -> Path:
    """Ghi một sheet: mỗi phần tử là (dòng, cột bắt đầu, các ô liên tiếp)."""
    wb = openpyxl.Workbook()
    ws = wb.active
    for row, col, cells in rows:
        for offset, value in enumerate(cells):
            ws.cell(row=row, column=col + offset, value=value)
    wb.save(path)
    return path


@needs_real
def test_parse_real_a710_values():
    """Giấy làm việc thật của khách hàng: kiểm tra quan hệ giữa ba mức, không ghi số tiền của
    khách hàng vào mã nguồn. Trên mẫu A710 này, mức trọng yếu thực hiện bằng 75% mức tổng thể và
    ngưỡng sai sót có thể bỏ qua bằng 3% mức thực hiện (các tỷ lệ ghi ngay trên giấy làm việc)."""
    m = parse_a710(REAL_A710)
    assert m.overall > 0
    assert m.performance / m.overall == pytest.approx(0.75, rel=1e-6)
    assert m.trivial / m.performance == pytest.approx(0.03, rel=1e-6)
    assert m.period_end == date(2025, 12, 31)
    assert m.client
    assert REAL_A710.name in m.source


def test_parse_finds_values_by_label_not_by_cell(tmp_path):
    """Nhãn nằm ở dòng/cột khác mẫu thật vẫn đọc được; lấy cột "Thực hiện" (số thứ hai)."""
    path = _write_workpaper(tmp_path / "A710_khac.xlsx", [
        (1, 3, ["TÊN KH: CÔNG TY TNHH THỬ NGHIỆM"]),
        (2, 3, ["Ngày kết thúc: 30/06/2024", None, "Ending date: 31/12/2015"]),
        (7, 4, ["Tỷ lệ sử dụng để ước tính mức trọng yếu thực hiện", "(f)", 0.75, 0.75]),
        (9, 4, ["Mức trọng yếu tổng thể", "(e)=(c)*(d)", 1000.0, 1200.0, "Overall materiality", 5.0]),
        (11, 4, ["Mức trọng yếu thực hiện", "(g)=(e)*(f)", 750.0, 900.0]),
        (12, 4, ["Tỷ lệ sử dụng để ước tính ngưỡng sai sót không đáng kể", "(h)", 0.03]),
        (13, 4, ["Ngưỡng sai sót có thể bỏ qua", 27.0]),
        (20, 1, ["Mức trọng yếu thực hiện cũng áp dụng cho một nhóm giao dịch"]),
    ])
    m = parse_a710(path)
    assert (m.overall, m.performance, m.trivial) == (1200.0, 900.0, 27.0)
    assert m.client == "CÔNG TY TNHH THỬ NGHIỆM"
    assert m.period_end == date(2024, 6, 30)


def test_parse_accepts_summary_table_labels(tmp_path):
    """Bảng tóm tắt cuối mẫu A710 dùng nhãn dài hơn cho cùng ba mức."""
    path = _write_workpaper(tmp_path / "A710_tom_tat.xlsx", [
        (3, 2, ["Mức trọng yếu tổng thể", 500.0]),
        (4, 2, ["Mức độ trọng yếu thực hiện (mức trọng yếu chi tiết)", 300.0]),
        (5, 2, ["Ngưỡng sai sót không đáng kể/sai sót có thể bỏ qua", 9.0]),
    ])
    m = parse_a710(path)
    assert (m.overall, m.performance, m.trivial) == (500.0, 300.0, 9.0)
    assert m.client is None and m.period_end is None


def test_parse_reports_missing_rows(tmp_path):
    path = _write_workpaper(tmp_path / "A710_thieu.xlsx", [
        (3, 2, ["Mức trọng yếu tổng thể", 500.0]),
    ])
    with pytest.raises(MaterialityError, match="Mức trọng yếu thực hiện"):
        parse_a710(path)


@pytest.mark.parametrize("levels", [(100.0, 200.0, 5.0), (100.0, 50.0, 60.0), (100.0, 50.0, 0.0)])
def test_materiality_rejects_inconsistent_levels(levels):
    with pytest.raises(MaterialityError):
        Materiality(*levels)


def test_find_workpapers_skips_excel_lock_files(tmp_path):
    (tmp_path / "sub").mkdir()
    keep = _write_workpaper(tmp_path / "sub" / "A710_2025.xlsx", [(1, 1, ["x"])])
    (tmp_path / "sub" / "~$A710_2025.xlsx").write_bytes(b"")
    (tmp_path / "B410.xlsx").write_bytes(b"")
    assert find_workpapers(tmp_path, tmp_path / "khong_co") == [keep.resolve()]


def test_matches_period():
    m = Materiality(100.0, 75.0, 2.0, period_end=date(2025, 12, 31))
    assert matches_period(m, "2025-01-01", "2025-12-31")
    assert not matches_period(m, "2014-11-28", "2015-12-31")
    assert not matches_period(Materiality(100.0, 75.0, 2.0), "2025-01-01", "2025-12-31")
    assert not matches_period(m, pd.NaT, pd.NaT)


def _report() -> pd.DataFrame:
    return pd.DataFrame({
        "txn_id": ["T1", "T2", "T3", "T4", "T5", "T6"],
        "amount_vnd": [1000.0, 75.0, 74.0, -80.0, -5.0, 0.0],
    })


def test_partition_uses_absolute_value_and_separates_non_positive():
    parts = partition_population(_report(), performance=75.0)
    assert parts["key"]["txn_id"].tolist() == ["T1", "T2", "T4"]       # |giá trị| >= 75
    assert parts["non_positive"]["txn_id"].tolist() == ["T5", "T6"]    # <= 0 và không trọng yếu
    assert parts["sampling"]["txn_id"].tolist() == ["T3"]
    summary = partition_summary(parts)
    assert summary["Số giao dịch"].tolist() == [3, 2, 1]
    assert summary["Giá trị (VNĐ)"].sum() == pytest.approx(_report()["amount_vnd"].sum())
    assert summary["Tỷ trọng giá trị"].sum() == pytest.approx(1.0)


def test_partition_without_materiality_has_no_key_items():
    parts = partition_population(_report(), performance=None)
    assert parts["key"].empty
    assert parts["non_positive"]["txn_id"].tolist() == ["T4", "T5", "T6"]
    assert parts["sampling"]["txn_id"].tolist() == ["T1", "T2", "T3"]


def test_as_rows_carries_source_for_working_paper():
    m = Materiality(100.0, 75.0, 2.0, client="KH", period_end=date(2025, 12, 31), source="A710: f.xlsx")
    rows = dict(m.as_rows())
    assert rows["Mức trọng yếu thực hiện"] == "75 VNĐ"
    assert rows["Nguồn mức trọng yếu"] == "A710: f.xlsx"
    assert rows["Ngày kết thúc kỳ trên A710"] == "2025-12-31"
