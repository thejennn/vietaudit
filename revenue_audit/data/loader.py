"""Đọc bộ dữ liệu RevenueAudit-Bench từ CSV, kèm kiểm tra schema.

Mặc định chỉ đọc bảng nguồn. Ground truth chỉ đọc qua `load_ground_truth`, và chỉ
dùng ở bước đánh giá. Code phát hiện lỗi (matching, rules, ml, scoring) không được
gọi hàm này.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from revenue_audit.data.schema import (
    GROUND_TRUTH_COLUMNS,
    SOURCE_COLUMNS,
    check_source_tables,
)


def load_source_tables(bench_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Đọc sáu bảng nguồn từ `bench_dir/<bảng>.csv`. Lỗi schema thì raise ValueError."""
    bench_dir = Path(bench_dir)
    tables = {}
    for name, cols in SOURCE_COLUMNS.items():
        path = bench_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(path)
        tables[name] = pd.read_csv(path, dtype={c: str for c in cols if c.endswith("_no")})
    errors = check_source_tables(tables)
    if errors:
        raise ValueError("Bảng nguồn không hợp lệ: " + "; ".join(errors))
    return tables


def load_ground_truth(bench_dir: str | Path) -> pd.DataFrame:
    """Chỉ dùng khi đánh giá. Không gọi từ code phát hiện lỗi."""
    df = pd.read_csv(Path(bench_dir) / "ground_truth.csv")
    if list(df.columns) != GROUND_TRUTH_COLUMNS:
        raise ValueError(f"ground_truth: cột {list(df.columns)} khác schema")
    return df
