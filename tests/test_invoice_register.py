"""Hóa đơn đầu vào: đọc ba file con, gắn cờ, nối vào working paper.

Dữ liệu trong test là tổng hợp, dựng bằng openpyxl trong thư mục tạm (không dùng số liệu thật).
"""

from __future__ import annotations

import io
from pathlib import Path

import openpyxl
import pandas as pd
import pytest
from openpyxl import load_workbook

from revenue_audit.app import pipeline
from revenue_audit.data import invoice_register as ir

TITLE_ROWS = ["", "", "DANH SÁCH HÓA ĐƠN", "Từ ngày 01/01/2026 đến ngày 30/06/2026", ""]
BASE_HEADERS = [
    "STT", "Ký hiệu mẫu số", "Ký hiệu hóa đơn", "Số hóa đơn", "Ngày lập",
    "MST người bán/MST người xuất hàng", "Tên người bán/Tên người xuất hàng",
    "MST người mua/MST người nhận hàng", "Tên người mua/Tên người nhận hàng",
    "Địa chỉ người mua", "Tổng tiền chưa thuế", "Tổng tiền thuế",
    "Tổng tiền chiết khấu thương mại", "Tổng tiền phí", "Tổng tiền thanh toán",
    "Đơn vị tiền tệ", "Tỷ giá", "Trạng thái hóa đơn", "Kết quả kiểm tra hóa đơn",
]
FEE_IDX = BASE_HEADERS.index("Tổng tiền phí")
BUYER = "0109999999"


def _row(stt, series, no, date, seller, pre, vat, total, *, disc=None, fee=None,
         status="Hóa đơn mới", buyer=BUYER, check="Đã cấp mã hóa đơn"):
    return [stt, "1", series, no, date, seller, "Người bán", buyer, "Người mua", "Địa chỉ",
            pre, vat, disc, fee, total, "VND", 1.0, status, check]


def _write(path: Path, rows: list[list], headers: list[str] = BASE_HEADERS) -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    for t in TITLE_ROWS:
        ws.append([t])
    ws.append(headers)
    for r in rows:
        ws.append(list(r))
    wb.save(path)
    return path


def _src_dir(tmp_path: Path, coded=(), nocode=(), pos=()) -> Path:
    d = tmp_path / "invoices"
    d.mkdir()
    _write(d / "coded.xlsx", list(coded))
    _write(d / "nocode.xlsx", list(nocode))
    # File máy tính tiền không có cột phí.
    pos_headers = [h for i, h in enumerate(BASE_HEADERS) if i != FEE_IDX]
    _write(d / "pos.xlsx", [[v for i, v in enumerate(r) if i != FEE_IDX] for r in pos], pos_headers)
    return d


def _flag(tmp_path, **kw):
    return ir.flag_register(ir.load_register(_src_dir(tmp_path, **kw)))


def test_repeated_header_dropped_and_branch_suffix_stripped(tmp_path):
    repeated = ["STT", "Ký hiệu mẫu số", "Ký hiệu hóa đơn", "Số hóa đơn", "Ngày lập", "MST", "Tên",
                "MST mua", "Tên mua", "Địa chỉ", "Chưa thuế", "Thuế", "CK", "Phí", "Thanh toán", "ĐVT",
                "Tỷ giá", "Trạng thái", "Kết quả"]
    rows = [_row(1, "C26AAA", "1", "15/02/2026", "0100107518-011", 1_000_000, 80_000, 1_080_000), repeated]
    df = ir.load_register(_src_dir(tmp_path, coded=rows))
    assert len(df) == 1
    assert df.loc[0, "seller_mst"] == "0100107518"
    assert df.loc[0, "seller_mst_raw"] == "0100107518-011"


def test_pos_file_without_fee_column_loads(tmp_path):
    d = _src_dir(tmp_path, pos=[_row(1, "C26MTT", "9", "10/03/2026", "0101234567", 500_000, 40_000, 540_000)])
    df = ir.load_register(d)
    pos = df[df["source"] == "pos"]
    assert len(pos) == 1
    assert pos["fee_vnd"].isna().all()


def test_nocode_over_threshold_flagged_only_for_nocode(tmp_path):
    f = _flag(tmp_path,
              coded=[_row(1, "C26AAA", "1", "15/02/2026", "0100000001", 5_000_000, 400_000, 5_400_000)],
              nocode=[_row(1, "K26TKA", "2", "15/02/2026", "0100000002", 5_000_000, 400_000, 5_400_000,
                           check="Tổng cục thuế đã nhận không mã")])
    by_src = f.set_index("source")["F_NOCODE_OVER_THRESHOLD"]
    assert bool(by_src["nocode"]) is True
    assert bool(by_src["coded"]) is False


def test_vat_rate_outside_common_rates_flagged(tmp_path):
    f = _flag(tmp_path, coded=[
        _row(1, "C26AAA", "1", "15/02/2026", "0100000001", 1_000_000, 80_000, 1_080_000),   # 8%
        _row(2, "C26AAA", "2", "15/02/2026", "0100000001", 1_000_000, 82_000, 1_082_000),   # 8,2%
    ])
    assert f.loc[f["invoice_no"] == "1", "F_VAT_RATE_UNUSUAL"].item() is False
    assert f.loc[f["invoice_no"] == "2", "F_VAT_RATE_UNUSUAL"].item() is True


def test_total_mismatch_counts_fee_and_discount(tmp_path):
    f = _flag(tmp_path, coded=[
        # 1.000.000 + 100.000 + phí 50.000 = 1.150.000: khớp
        _row(1, "C26AAA", "1", "15/02/2026", "0100000001", 1_000_000, 100_000, 1_150_000, fee=50_000),
        # Tổng ghi 1.200.000 nhưng 1.000.000 + 100.000 = 1.100.000: lệch 100.000
        _row(2, "C26AAA", "2", "15/02/2026", "0100000001", 1_000_000, 100_000, 1_200_000, fee=0),
    ])
    assert f.loc[f["invoice_no"] == "1", "F_TOTAL_MISMATCH"].item() is False
    assert f.loc[f["invoice_no"] == "2", "F_TOTAL_MISMATCH"].item() is True


def test_missing_amount_and_duplicate_invoice(tmp_path):
    f = _flag(tmp_path, coded=[
        _row(1, "C26AAA", "7", "15/02/2026", "0100000001", None, None, 3_000_000),
        _row(2, "C26AAA", "8", "16/02/2026", "0100000002", 1_000_000, 80_000, 1_080_000),
        _row(3, "C26AAA", "8", "17/02/2026", "0100000002-001", 2_000_000, 160_000, 2_160_000),
    ])
    assert f.loc[f["invoice_no"] == "7", "F_MISSING_AMOUNT"].item() is True
    dup = f[f["invoice_no"] == "8"]
    assert dup["F_DUP_INVOICE"].all()  # cùng ký hiệu, số, MST gốc (sau khi bỏ hậu tố chi nhánh)
    assert (dup["risk_level"] == "high").all()


def test_out_of_period_and_adjustment_flags(tmp_path):
    f = _flag(tmp_path, coded=[
        _row(1, "C26AAA", "1", "15/07/2026", "0100000001", 1_000_000, 80_000, 1_080_000),
        _row(2, "C26AAA", "2", "15/02/2026", "0100000001", -1_000_000, -80_000, -1_080_000,
             status="Hóa đơn điều chỉnh"),
    ])
    assert f.loc[f["invoice_no"] == "1", "F_OUT_OF_PERIOD"].item() is True
    assert f.loc[f["invoice_no"] == "2", "F_ADJUSTMENT"].item() is True


def test_buyer_mismatch_only_when_mst_given(tmp_path):
    d = _src_dir(tmp_path, coded=[_row(1, "C26AAA", "1", "15/02/2026", "0100000001", 1_000_000, 80_000, 1_080_000)])
    reg = ir.load_register(d)
    assert ir.flag_register(reg)["F_BUYER_MISMATCH"].item() is False
    assert ir.flag_register(reg, buyer_mst="0108888888")["F_BUYER_MISMATCH"].item() is True


def test_missing_file_is_an_error(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    with pytest.raises(ValueError, match="thiếu file"):
        ir.load_register(d)


def test_summary_and_risk_level(tmp_path):
    f = _flag(tmp_path, coded=[
        _row(1, "C26AAA", "1", "15/02/2026", "0100000001", 1_000_000, 80_000, 1_080_000),
        _row(2, "C26AAA", "2", "15/02/2026", "0100000001", None, None, 1_000_000),
    ])
    s = ir.summarize(f)
    assert s["n_invoices"] == 2
    assert s["flag_counts"]["F_MISSING_AMOUNT"] == 1
    assert s["risk_counts"] == {"high": 1, "none": 1}
    assert f.loc[f["invoice_no"] == "1", "risk_level"].item() == "none"


def _report() -> pd.DataFrame:
    return pd.DataFrame([{
        "txn_id": "T1", "invoice_no": "1", "customer_id": "C1", "amount_vnd": 1.0,
        "invoice_date": "2026-02-01", "delivery_date": None, "posting_date": "2026-02-01",
        "risk_score": 10.0, "reasons": "", "procedure": "", "rule_version": "r", "model_version": "m",
    }])


def test_working_paper_includes_invoice_sheets(tmp_path):
    f = _flag(tmp_path, coded=[_row(1, "C26AAA", "2", "15/02/2026", "0100000001", None, None, 1_000_000)])
    content = pipeline.working_paper(_report(), [], pipeline.init_reviews(["T1"]), None,
                                     {"Bộ": "test"}, invoice_flags=f, invoice_summary=ir.summarize(f))
    names = load_workbook(io.BytesIO(content)).sheetnames
    assert "Hoa don dau vao" in names
    assert "Tom tat hoa don" in names


def test_working_paper_without_invoices_unchanged():
    content = pipeline.working_paper(_report(), [], pipeline.init_reviews(["T1"]), None, {"Bộ": "test"})
    assert "Hoa don dau vao" not in load_workbook(io.BytesIO(content)).sheetnames


REAL_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "invoices"


@pytest.mark.skipif(not (REAL_DIR / "coded.xlsx").exists(), reason="chưa có dữ liệu hóa đơn thật (gitignored)")
def test_real_files_load_with_expected_counts():
    flagged, summary = pipeline.purchase_invoice_check(REAL_DIR)
    assert summary["n_by_source"] == {"Đã cấp mã (CQT)": 50, "Không mã (CQT)": 66, "Máy tính tiền": 34}
    assert not flagged["seller_mst"].str.contains(r"-\d{3}$", regex=True).any()
