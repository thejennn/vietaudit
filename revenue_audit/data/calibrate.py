"""Hiệu chỉnh bộ sinh RevenueAudit-Bench theo dữ liệu thật (công ty C01 2025).

Chỉ lấy số liệu TỔNG HỢP (phân vị số tiền hóa đơn, tỷ lệ thuế suất 8%) và ghi vào
revenue_audit/data/calibration.json. Bộ sinh đọc file này, không đọc dữ liệu thô,
nên không cần dữ liệu khách hàng để chạy generator.

Không hiệu chỉnh được (không có dữ liệu thật): độ trễ giao hàng - hóa đơn, tỷ lệ lỗi,
cấu trúc phiếu giao. Các giá trị này giữ nguyên và được ghi rõ trong manifest.

Cách dùng:
    python -m revenue_audit.data.calibrate --raw data/raw/real_2025
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from revenue_audit.data.real_adapter import RETAIL_NAME, build_tables, load_sales_register

CALIBRATION_FILE = Path(__file__).with_name("calibration.json")
GRID = np.linspace(0.0, 1.0, 101)


def compute_calibration(raw: Path) -> dict:
    tables = build_tables(raw)
    inv = tables["invoices"]
    named = inv[(inv["customer_id"] != RETAIL_NAME) & (inv["amount_vnd"] > 0)]
    amounts = named["amount_vnd"].to_numpy(dtype=float)
    q = np.quantile(amounts, GRID)

    reg = load_sales_register(raw)
    rate = pd.to_numeric(reg["Thuế suất"].astype(str).str.strip().str.rstrip("%"),
                         errors="coerce")
    share_8 = float((rate == 8).sum() / rate.notna().sum())

    return {
        "source": "công ty C01 2025, tổng hợp từ bảng kê hóa đơn bán ra (không chứa dòng dữ liệu)",
        "amount_grid": [round(float(x), 2) for x in GRID],
        "amount_quantiles_vnd": [int(round(x)) for x in q],
        "n_named_invoices": int(len(amounts)),
        "vat_8_share": round(share_8, 4),
    }


def load_calibration(path: Path = CALIBRATION_FILE) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Tính hiệu chỉnh từ dữ liệu thật.")
    parser.add_argument("--raw", default="data/raw/real_2025")
    parser.add_argument("--out", default=str(CALIBRATION_FILE))
    args = parser.parse_args(argv)
    cal = compute_calibration(Path(args.raw))
    Path(args.out).write_text(json.dumps(cal, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"calibration -> {args.out}")
    print(f"n_named_invoices={cal['n_named_invoices']} vat_8_share={cal['vat_8_share']}")
    print("quantiles p10/p50/p90/p99:",
          [cal["amount_quantiles_vnd"][i] for i in (10, 50, 90, 99)])


if __name__ == "__main__":
    main()
