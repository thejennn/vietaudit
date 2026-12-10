"""Chuyển dữ liệu thật của khách hàng (công ty C01, năm 2025) sang schema revenue_audit.

Nguồn (data/raw/real_2025/, không commit):
- BANG_KE_HOA_DON... (bảng kê hóa đơn bán ra)    -> invoices, customers, sales_orders
- SO_CHI_TIET_CAC_TAI_KHOAN.xlsx (sổ chi tiết)   -> ledger_entries (TK 511, bên Có)
- CHI_TIET_CONG_NO_PHAI_THU.xlsx (công nợ 131)   -> payments (Có 131 đối ứng tiền mặt/ngân hàng)

Adapter chỉ chuẩn hóa định dạng và gắn khóa. KHÔNG nối TK 511 với hóa đơn ở đây:
việc ghép là của revenue_audit/matching/entity_resolution.py, để kết quả ghép
đo được trên dữ liệu thật.

Hạn chế đã biết (ghi vào manifest.json):
- Không có đơn hàng và phiếu giao. Mỗi hóa đơn là một đơn hàng riêng (order_id tổng hợp),
  delivery_date để null cho mọi dòng. Vì vậy các rule dựa trên phiếu giao (REV-EXI, REV-CUT)
  KHÔNG chạy được trên dữ liệu này.
- Sổ 511 không ghi số hóa đơn cho dòng bán lẻ (desc "Bán lẻ ..."). Các dòng này để invoice_no null.
- invoice_no là số hóa đơn, không kèm ký hiệu. Ký hiệu lưu ở invoice_series. Số hóa đơn
  có thể trùng giữa các ký hiệu (đây là đặc tính thật, không phải lỗi dữ liệu).
- Không có ground truth. Mọi kiểm tra chỉ là đối chiếu tổng và tỷ lệ ghép.

Cách dùng:
    python -m revenue_audit.data.real_adapter --raw data/raw/real_2025 --out data/real
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from revenue_audit.data.schema import SOURCE_COLUMNS, check_source_tables

SALES_FILE = "BANG_KE_HOA_DON__CHUNG_TU_HANG_HOA__DICH_VU_BAN_RA_(MAU_QUAN_TRI).xlsx"
GL_FILE = "SO_CHI_TIET_CAC_TAI_KHOAN.xlsx"
AR_FILE = "CHI_TIET_CONG_NO_PHAI_THU.xlsx"

RETAIL_NAME = "BÁN LẺ"
_INV_NO_RE = re.compile(r"hóa đơn\s+(\S+)\s*$")
_BUYER_RE = re.compile(r"^Bán hàng\s+(.+?)\s+theo hóa đơn")


def norm_name(s) -> str | None:
    """Chuẩn hóa tên khách hàng để so khớp: bỏ khoảng trắng thừa, chữ hoa."""
    if s is None or (isinstance(s, float) and np.isnan(s)) or str(s).strip() == "":
        return None
    # U+FFFD (ký tự lỗi mã hóa trong file nguồn) bị bỏ; "TNH" viết thiếu H được sửa thành TNHH.
    t = unicodedata.normalize("NFC", str(s)).replace("�", "").upper()
    t = re.sub(r"\bTNH\b", "TNHH", t)
    return re.sub(r"\s+", " ", t).strip()


def _iso(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.strftime("%Y-%m-%d")


def _clean_text(s: pd.Series) -> pd.Series:
    """Chuỗi từ Excel: bỏ đuôi .0 khi số bị đọc thành float, giữ nguyên số 0 đầu."""
    s = s.astype("object").where(s.notna(), None)
    return s.map(lambda v: None if v is None else re.sub(r"\.0$", "", str(v).strip()))


def load_sales_register(raw: Path) -> pd.DataFrame:
    df = pd.read_excel(raw / SALES_FILE, header=2,
                       dtype={"Số hóa đơn": str, "Ký hiệu HĐ": str})
    keep = pd.to_datetime(df["Ngày hóa đơn"], errors="coerce").notna()
    return df[keep].reset_index(drop=True)


def load_gl_511(raw: Path) -> pd.DataFrame:
    """Dòng bên Có của TK 511 tổng hợp (không tính TK 5111, 5113 chi tiết).

    Sổ chi tiết ghi mỗi bán hàng hai lần: một dòng ở TK 511 và một dòng ở TK 5111/5113
    cùng chứng từ, cùng số tiền. Tổng TK 511 + 5111 + 5113 là gấp đôi doanh thu thật.
    Tổng TK 511 tổng hợp bằng đúng tổng 5111 + 5113 (đã kiểm tra), nên chỉ giữ 511.

    Giữ cả bút toán đảo ngược (Có âm). Dòng kết chuyển sang TK 911 (chỉ có Nợ) bị loại.
    """
    gl = pd.read_excel(raw / GL_FILE, header=None, skiprows=3).iloc[:, :12]
    gl.columns = ["post", "doc_date", "doc_no", "desc", "acc", "offset", "dr", "cr",
                  "bdr", "bcr", "cc", "cn"]
    gl = gl[pd.to_datetime(gl["post"], errors="coerce").notna()].copy()
    gl["acc"] = _clean_text(gl["acc"]).fillna("")
    gl["cr"] = pd.to_numeric(gl["cr"], errors="coerce").fillna(0)
    return gl[(gl["acc"] == "511") & (gl["cr"] != 0)].reset_index(drop=True)


def load_ar_131(raw: Path) -> pd.DataFrame:
    ar = pd.read_excel(raw / AR_FILE, header=None).iloc[4:]
    ar.columns = ["cust", "name", "post", "doc_date", "doc_no", "inv", "desc", "acc",
                  "offset", "dr", "cr", "bdr", "bcr"]
    ar = ar[pd.to_datetime(ar["post"], errors="coerce").notna()].copy()
    ar["acc"] = _clean_text(ar["acc"])
    ar["offset"] = _clean_text(ar["offset"])
    ar["cr"] = pd.to_numeric(ar["cr"], errors="coerce").fillna(0)
    ar["inv"] = _clean_text(ar["inv"])
    return ar.reset_index(drop=True)


def build_tables(raw: Path) -> dict[str, pd.DataFrame]:
    reg = load_sales_register(raw)
    gl = load_gl_511(raw)
    ar = load_ar_131(raw)
    n = len(reg)

    order_ids = [f"SO{i + 1:06d}" for i in range(n)]
    customer_ids = reg["Tên người mua"].map(norm_name).fillna(RETAIL_NAME)
    net = pd.to_numeric(reg["Doanh số bán chưa có thuế GTGT"], errors="coerce").fillna(0).round().astype("int64")
    vat = pd.to_numeric(reg["Thuế GTGT"], errors="coerce").fillna(0).round().astype("int64")
    inv_date = _iso(reg["Ngày hóa đơn"])

    invoices = pd.DataFrame({
        "invoice_no": _clean_text(reg["Số hóa đơn"]).values,
        "customer_id": customer_ids.values,
        "order_id": order_ids,
        "invoice_date": inv_date.values,
        "amount_vnd": net.values,
        "tax_vnd": vat.values,
        "status": np.where(net.values == 0, "cancelled", "issued"),
        "invoice_series": reg["Ký hiệu HĐ"].astype(str).str.strip().values,
    })

    customers = pd.DataFrame({"customer_id": customer_ids.values}).drop_duplicates()
    customers = customers.assign(name=customers["customer_id"], region=None)
    customers = customers[SOURCE_COLUMNS["customers"]].reset_index(drop=True)

    sales_orders = pd.DataFrame({
        "order_id": order_ids, "customer_id": customer_ids.values,
        "order_date": inv_date.values, "contract_id": None,
    })[SOURCE_COLUMNS["sales_orders"]]

    delivery_notes = pd.DataFrame({
        "delivery_id": [f"DN{i + 1:06d}" for i in range(n)],
        "order_id": order_ids,
        "invoice_no": None,
        "delivery_date": None,
        "confirmed": False,
        "confirm_date": None,
    })[SOURCE_COLUMNS["delivery_notes"]]

    return {
        "customers": customers,
        "sales_orders": sales_orders,
        "invoices": invoices,
        "delivery_notes": delivery_notes,
        "ledger_entries": _ledger_from_gl(gl),
        "payments": _payments_from_ar(ar),
    }


def _ledger_from_gl(gl: pd.DataFrame) -> pd.DataFrame:
    desc = gl["desc"].astype(str)
    inv_no = desc.str.extract(_INV_NO_RE)[0]
    buyer = desc.str.extract(_BUYER_RE)[0].map(norm_name)
    is_retail = desc.str.contains("Bán lẻ")
    customer = buyer.where(buyer.notna() | ~is_retail, RETAIL_NAME)
    return pd.DataFrame({
        "entry_id": [f"GL{i + 1:07d}" for i in range(len(gl))],
        "account": "511",
        "invoice_no": inv_no.where(inv_no.notna(), None).values,
        "customer_id": customer.values,
        "posting_date": _iso(gl["post"]).values,
        "amount_vnd": gl["cr"].round().astype("int64").values,
        "description": desc.values,
    })[SOURCE_COLUMNS["ledger_entries"]]


def _payments_from_ar(ar: pd.DataFrame) -> pd.DataFrame:
    pay = ar[(ar["acc"] == "131") & ar["offset"].isin(["1111", "1121"]) & (ar["cr"] > 0)]
    return pd.DataFrame({
        "payment_id": [f"PM{i + 1:07d}" for i in range(len(pay))],
        "customer_id": pay["name"].map(norm_name).fillna(RETAIL_NAME).values,
        "invoice_no": pay["inv"].values,
        "pay_date": _iso(pay["post"]).values,
        "amount_vnd": pay["cr"].round().astype("int64").values,
    })[SOURCE_COLUMNS["payments"]]


def write_real_bench(raw: Path, out: Path) -> dict:
    tables = build_tables(raw)
    errors = check_source_tables(tables)
    if errors:
        raise ValueError("Schema không hợp lệ: " + "; ".join(errors))
    out.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(out / f"{name}.csv", index=False)
    manifest = {
        "source": "công ty C01 2025 (dữ liệu khách hàng, dùng trong cuộc thi)",
        "adapter_version": "v1",
        "rows": {k: len(v) for k, v in tables.items()},
        "invoice_net_total_vnd": int(tables["invoices"]["amount_vnd"].sum()),
        "gl_511_credit_total_vnd": int(tables["ledger_entries"]["amount_vnd"].sum()),
        "gl_511_without_invoice_no": int(tables["ledger_entries"]["invoice_no"].isna().sum()),
        "known_limits": [
            "Không có đơn hàng và phiếu giao; delivery_date null cho mọi dòng",
            "Dòng bán lẻ trên sổ 511 không có số hóa đơn",
            "invoice_no là số hóa đơn, ký hiệu ở invoice_series",
            "Không có ground truth",
        ],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2),
                                       encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Chuyển dữ liệu công ty C01 2025 sang schema.")
    parser.add_argument("--raw", default="data/raw/real_2025")
    parser.add_argument("--out", default="data/real")
    args = parser.parse_args(argv)
    m = write_real_bench(Path(args.raw), Path(args.out))
    print(json.dumps(m, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
