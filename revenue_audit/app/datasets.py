"""Dò các bộ dữ liệu có trên đĩa để app mở, không viết cứng danh sách bộ.

Một thư mục con của thư mục dữ liệu là một bộ mở được khi nó có `delivery_notes.csv`,
`ledger_entries.csv` và một bảng giao dịch đã ghép: `transactions.csv` ngay trong thư mục, hoặc
`<thư mục dữ liệu>/processed/<tên bộ>/transactions.csv` (kết quả của
revenue_audit.matching.entity_resolution). `manifest.json` (nếu có) cho tên nguồn và các hạn chế.

Module này không đọc ground truth.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from revenue_audit.app import pipeline

PROCESSED_DIR = "processed"
MANIFEST = "manifest.json"
INVOICES = "invoices.csv"
EXTRA_TABLES = ("customers", "invoices", "sales_orders")
# Khóa trong manifest có thể chứa tên nguồn, thử theo thứ tự.
_LABEL_KEYS = ("source", "base")


@dataclass(frozen=True)
class Dataset:
    key: str                      # tên thư mục của bộ
    label: str                    # tên hiển thị (từ manifest nếu có)
    sources: dict                 # tên bảng -> đường dẫn CSV
    manifest: dict = field(default_factory=dict)
    invoices: Path | None = None  # bảng hóa đơn nguồn, nếu có (để lấy ký hiệu hóa đơn)

    def caveats(self) -> dict[str, list[str]]:
        """Các danh sách ghi chú dạng chữ trong manifest (vd. known_limits, not_real)."""
        return {k: v for k, v in self.manifest.items()
                if isinstance(v, list) and v and all(isinstance(x, str) for x in v)}

    def fingerprint(self) -> tuple:
        """Đổi khi file nguồn đổi; dùng làm khóa cache."""
        paths = list(self.sources.values()) + ([self.invoices] if self.invoices else [])
        return tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in paths)


def _missing_columns(table: str, path: Path) -> set[str]:
    return pipeline.REQUIRED_COLUMNS[table] - set(pd.read_csv(path, nrows=0).columns)


def scan(data_root: Path) -> tuple[list[Dataset], dict[str, str]]:
    """Trả về (các bộ mở được, {thư mục có bảng nhưng không mở được: lý do}).

    Thư mục không có `delivery_notes.csv` và `ledger_entries.csv` không phải là bộ dữ liệu và
    không được nhắc tới.
    """
    data_root = Path(data_root)
    found, problems = [], {}
    if not data_root.is_dir():
        return found, problems
    for folder in sorted(p for p in data_root.iterdir() if p.is_dir()):
        sources = {t: folder / f"{t}.csv" for t in pipeline.REQUIRED_TABLES if t != "transactions"}
        if not all(p.exists() for p in sources.values()):
            continue
        candidates = [p for p in (folder / "transactions.csv",
                                  data_root / PROCESSED_DIR / folder.name / "transactions.csv")
                      if p.exists()]
        if not candidates:
            problems[folder.name] = "chưa có bảng transactions (chưa chạy bước ghép chứng từ)"
            continue
        txn = next((p for p in candidates if not _missing_columns("transactions", p)), None)
        gaps = {t: _missing_columns(t, p) for t, p in sources.items()}
        if txn is None:
            gaps["transactions"] = _missing_columns("transactions", candidates[0])
        gaps = {t: cols for t, cols in gaps.items() if cols}
        if gaps:
            problems[folder.name] = "; ".join(f"{t} thiếu cột {sorted(c)}" for t, c in gaps.items())
            continue
        manifest_path = folder / MANIFEST
        manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                    if manifest_path.exists() else {})
        name = next((str(manifest[k]) for k in _LABEL_KEYS if manifest.get(k)), None)
        invoices = folder / INVOICES
        found.append(Dataset(
            key=folder.name,
            label=f"{folder.name}: {name}" if name else folder.name,
            sources={"transactions": txn, **sources},
            manifest=manifest,
            invoices=invoices if invoices.exists() else None,
        ))
    return found, problems


def discover(data_root: Path) -> list[Dataset]:
    """Mọi bộ mở được dưới `data_root`, sắp theo tên thư mục."""
    return scan(data_root)[0]


def load_extras(dataset: Dataset) -> dict[str, pd.DataFrame]:
    """Bảng nguồn tuỳ chọn nằm cùng thư mục của bộ (danh mục khách hàng, hóa đơn, đơn hàng).

    Trang chứng từ dùng chúng để đối chiếu tên khách hàng và để dựng chứng từ từ dữ liệu của bộ.
    Bảng nào không có file thì không có trong kết quả.
    """
    folder = Path(dataset.sources["delivery_notes"]).parent
    return {name: pd.read_csv(folder / f"{name}.csv", dtype=str)
            for name in EXTRA_TABLES if (folder / f"{name}.csv").exists()}


def load(dataset: Dataset) -> dict[str, pd.DataFrame]:
    """Đọc ba bảng của một bộ; gắn ký hiệu hóa đơn vào transactions nếu bảng hóa đơn nguồn có."""
    tables = pipeline.read_tables(dataset.sources)
    if dataset.invoices is not None:
        header = pd.read_csv(dataset.invoices, nrows=0).columns
        if "invoice_series" in header:
            tables = pipeline.attach_invoice_series(
                tables, pd.read_csv(dataset.invoices, dtype=str))
    return tables
