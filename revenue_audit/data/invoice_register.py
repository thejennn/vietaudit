"""Hóa đơn đầu vào: đọc danh sách hóa đơn xuất từ Cổng thuế (đã cấp mã, không mã) và từ máy tính
tiền, chuẩn hóa thành một bảng và gắn cờ rủi ro theo từng hóa đơn.

Nguồn (ba file con, đặt trong `data/raw/invoices/`):
- coded.xlsx   : hóa đơn đã cấp mã của cơ quan thuế
- nocode.xlsx  : hóa đơn không mã (cơ quan thuế chỉ nhận)
- pos.xlsx     : hóa đơn có mã khởi tạo từ máy tính tiền

File gộp "DANH SÁCH HÓA ĐƠN-T1-T6.xlsx" KHÔNG được đọc: phần máy tính tiền trong file gộp bị lệch
cột (địa chỉ người bán nằm dưới cột MST người mua) và có một dòng tiêu đề lặp giữa bảng.

Cột đọc theo TÊN tiêu đề chứ không theo vị trí, nên thứ tự cột khác nhau giữa ba file không gây lỗi.
Cột địa chỉ và căn cước công dân không đưa vào bảng chuẩn (không cần cho kiểm tra, và là dữ liệu cá nhân).

Phạm vi: các hóa đơn của một đơn vị làm NGƯỜI MUA (hóa đơn đầu vào). Nguồn này không có sổ cái hay
phiếu giao hàng, nên không đối chiếu được với sổ. Module chỉ kiểm tra tính đầy đủ, nhất quán và
tuân thủ của chính hóa đơn. Module KHÔNG đọc nhãn lỗi.

Ngưỡng và quy tắc thuế trong file này là giả định cần đối chiếu với quy định hiện hành:
NOCODE_THRESHOLD_VND, VAT_RATES.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pandas as pd

SOURCE_FILES = {"coded": "coded.xlsx", "nocode": "nocode.xlsx", "pos": "pos.xlsx"}
SOURCE_LABEL = {"coded": "Đã cấp mã (CQT)", "nocode": "Không mã (CQT)", "pos": "Máy tính tiền"}
DEFAULT_PERIOD = (date(2026, 1, 1), date(2026, 6, 30))

# Tên tiêu đề trong file xuất -> tên cột chuẩn. Cột khác (địa chỉ, CCCD, đơn vị tiền, tỷ giá) bỏ qua.
HEADER_MAP = {
    "Ký hiệu mẫu số": "invoice_template",
    "Ký hiệu hóa đơn": "invoice_series",
    "Số hóa đơn": "invoice_no",
    "Ngày lập": "invoice_date_raw",
    "MST người bán/MST người xuất hàng": "seller_mst_raw",
    "Tên người bán/Tên người xuất hàng": "seller_name",
    "MST người mua/MST người nhận hàng": "buyer_mst",
    "Tên người mua/Tên người nhận hàng": "buyer_name",
    "Tổng tiền chưa thuế": "pre_tax_vnd",
    "Tổng tiền thuế": "vat_vnd",
    "Tổng tiền chiết khấu thương mại": "discount_vnd",
    "Tổng tiền phí": "fee_vnd",
    "Tổng tiền thanh toán": "total_vnd",
    "Trạng thái hóa đơn": "status",
    "Kết quả kiểm tra hóa đơn": "check_result",
}
NUMERIC_COLS = ["pre_tax_vnd", "vat_vnd", "discount_vnd", "fee_vnd", "total_vnd"]
OPTIONAL_HEADERS = {"Tổng tiền phí", "Tổng tiền chiết khấu thương mại", "Kết quả kiểm tra hóa đơn",
                    "Địa chỉ người mua"}
REQUIRED_HEADERS = [h for h in HEADER_MAP if h not in OPTIONAL_HEADERS]

# Ngưỡng hóa đơn không mã. Giả định 5 triệu đồng: cần đối chiếu quy định hiện hành trước khi kết luận.
NOCODE_THRESHOLD_VND = 5_000_000
# Thuế suất GTGT thường gặp. Tỷ lệ thực tế lệch khỏi mức này quá TOLERANCE thì bị gắn cờ.
VAT_RATES = (0.0, 0.05, 0.08, 0.10)
VAT_RATE_TOLERANCE = 0.002
AMOUNT_TOLERANCE_VND = 1  # làm tròn
BRANCH_SUFFIX = re.compile(r"-\d{3}$")  # MST chi nhánh: 4100258747-011 -> 4100258747

FLAGS = {
    "F_MISSING_AMOUNT": ("high", "Thiếu tiền chưa thuế hoặc thuế"),
    "F_TOTAL_MISMATCH": ("high", "Chưa thuế + thuế (+phí - chiết khấu) không khớp tổng thanh toán"),
    "F_DUP_INVOICE": ("high", "Trùng (ký hiệu, số, MST người bán)"),
    "F_NOCODE_OVER_THRESHOLD": ("high", "Hóa đơn không mã có giá trị từ ngưỡng trở lên"),
    "F_VAT_RATE_UNUSUAL": ("medium", "Thuế suất thực tế không thuộc các mức thường gặp"),
    "F_OUT_OF_PERIOD": ("medium", "Ngày lập ngoài kỳ kiểm tra"),
    "F_BAD_DATE": ("medium", "Không đọc được ngày lập"),
    "F_BUYER_MISMATCH": ("medium", "MST người mua khác MST đơn vị được kiểm toán"),
    "F_ADJUSTMENT": ("low", "Hóa đơn điều chỉnh/bị điều chỉnh hoặc số âm; cần ghép với hóa đơn gốc"),
}
LEVEL_ORDER = {"high": 3, "medium": 2, "low": 1, "none": 0}


def _find_header_row(raw: pd.DataFrame) -> int:
    hits = raw.index[raw.iloc[:, 0].astype(str).str.strip().eq("STT")]
    if len(hits) == 0:
        raise ValueError("không tìm thấy dòng tiêu đề (STT)")
    return int(hits[0])


def read_source(path: Path, source: str) -> pd.DataFrame:
    """Đọc một file con, bỏ dòng tiêu đề lặp và dòng không phải hóa đơn, trả về bảng chuẩn."""
    raw = pd.read_excel(path, header=None, dtype=str)
    head = _find_header_row(raw)
    df = pd.read_excel(path, header=head, dtype=str)
    missing = [h for h in REQUIRED_HEADERS if h not in df.columns]
    if missing:
        raise ValueError(f"{Path(path).name}: thiếu cột {missing}")
    # Cột tùy chọn: file máy tính tiền không có "Tổng tiền phí". Thiếu thì coi như trống.
    for h in HEADER_MAP:
        if h not in df.columns:
            df[h] = None
    # Dòng dữ liệu có STT là số; dòng tiêu đề lặp thì STT là chữ.
    is_row = df["STT"].astype(str).str.strip().str.fullmatch(r"\d+").fillna(False).to_numpy(dtype=bool)
    df = df[list(HEADER_MAP)].rename(columns=HEADER_MAP)[is_row].copy()
    df.insert(0, "source", source)
    df.insert(1, "source_label", SOURCE_LABEL[source])
    df.insert(2, "file", Path(path).name)
    for c in NUMERIC_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["invoice_date"] = pd.to_datetime(df["invoice_date_raw"], format="%d/%m/%Y", errors="coerce")
    df["seller_mst"] = df["seller_mst_raw"].astype(str).str.strip().str.replace(BRANCH_SUFFIX, "", regex=True)
    df["invoice_no"] = df["invoice_no"].astype(str).str.strip()
    df["invoice_series"] = df["invoice_series"].astype(str).str.strip()
    return df.reset_index(drop=True)


def load_register(src_dir: Path, files: dict[str, str] | None = None) -> pd.DataFrame:
    """Gộp ba file con. Thiếu file nào thì ValueError (không đoán)."""
    files = files or SOURCE_FILES
    src_dir = Path(src_dir)
    frames = []
    for source, name in files.items():
        path = src_dir / name
        if not path.exists():
            raise ValueError(f"thiếu file {path}")
        frames.append(read_source(path, source))
    return pd.concat(frames, ignore_index=True)


def _vat_rate_off(rate: pd.Series) -> pd.Series:
    """True khi tỷ lệ thuế thực tế cách mức chuẩn gần nhất hơn VAT_RATE_TOLERANCE."""
    nearest = rate.apply(lambda r: min(VAT_RATES, key=lambda x: abs(x - r)) if pd.notna(r) else float("nan"))
    return (rate - nearest).abs().gt(VAT_RATE_TOLERANCE).fillna(False)


def flag_register(df: pd.DataFrame, period: tuple[date, date] = DEFAULT_PERIOD,
                  buyer_mst: str | None = None) -> pd.DataFrame:
    """Gắn cờ cho từng hóa đơn. Một hóa đơn có thể có nhiều cờ; mức rủi ro lấy cờ nặng nhất."""
    out = df.copy()
    pre, vat, total = out["pre_tax_vnd"], out["vat_vnd"], out["total_vnd"]
    disc = out["discount_vnd"].fillna(0)
    fee = out["fee_vnd"].fillna(0)

    out["F_MISSING_AMOUNT"] = pre.isna() | vat.isna() | total.isna()
    both = pre.notna() & vat.notna() & total.notna()
    diff = pre.fillna(0) + vat.fillna(0) + fee - disc - total
    out["F_TOTAL_MISMATCH"] = both & (diff.abs() > AMOUNT_TOLERANCE_VND)

    key = ["invoice_series", "invoice_no", "seller_mst"]
    out["F_DUP_INVOICE"] = out.duplicated(key, keep=False)

    out["F_NOCODE_OVER_THRESHOLD"] = (out["source"].eq("nocode") & total.ge(NOCODE_THRESHOLD_VND)).fillna(False)

    rate = vat / pre.where(pre.gt(0))
    out["F_VAT_RATE_UNUSUAL"] = rate.notna() & _vat_rate_off(rate)

    start, end = period
    dates = out["invoice_date"]
    out["F_BAD_DATE"] = dates.isna()
    out["F_OUT_OF_PERIOD"] = dates.notna() & ((dates.dt.date < start) | (dates.dt.date > end))

    out["F_BUYER_MISMATCH"] = (buyer_mst is not None) & out["buyer_mst"].astype(str).ne(str(buyer_mst))
    adj = out["status"].astype(str).str.contains("điều chỉnh", case=False, na=False)
    out["F_ADJUSTMENT"] = adj | total.lt(0).fillna(False)

    flag_cols = list(FLAGS)
    out[flag_cols] = out[flag_cols].astype(bool)
    out["risk_level"] = out[flag_cols].apply(
        lambda r: max((FLAGS[c][0] for c in flag_cols if r[c]), key=LEVEL_ORDER.get, default="none"), axis=1)
    out["risk_reasons"] = out[flag_cols].apply(
        lambda r: "; ".join(FLAGS[c][1] for c in flag_cols if r[c]), axis=1)
    return out


def summarize(flagged: pd.DataFrame) -> dict:
    """Số liệu tổng hợp để đưa vào báo cáo. Chỉ tính từ dữ liệu, không suy diễn thêm."""
    total = flagged["total_vnd"].sum()
    by_source = flagged.groupby("source_label").agg(
        so_hoa_don=("invoice_no", "size"), tong_thanh_toan=("total_vnd", "sum"))
    flag_counts = {c: int(flagged[c].sum()) for c in FLAGS}
    top = flagged.groupby("seller_mst")["total_vnd"].sum().nlargest(12).sum()
    return {
        "n_invoices": len(flagged),
        "n_by_source": by_source["so_hoa_don"].to_dict(),
        "total_vnd": float(total),
        "total_by_source": by_source["tong_thanh_toan"].astype(float).to_dict(),
        "pre_tax_vnd": float(flagged["pre_tax_vnd"].sum()),
        "vat_vnd": float(flagged["vat_vnd"].sum()),
        "top12_sellers_share": float(top / total) if total else float("nan"),
        "n_sellers": int(flagged["seller_mst"].nunique()),
        "flag_counts": flag_counts,
        "risk_counts": flagged["risk_level"].value_counts().to_dict(),
        "period": (str(flagged["invoice_date"].min().date()), str(flagged["invoice_date"].max().date())),
    }


def write_outputs(flagged: pd.DataFrame, summary: dict, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["source_label", "invoice_series", "invoice_no", "invoice_date_raw", "seller_mst",
            "seller_name", "buyer_mst", "pre_tax_vnd", "vat_vnd", "total_vnd", "status",
            "risk_level", "risk_reasons"]
    flagged[cols].to_csv(out_dir / "invoice_register.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"chi_tieu": k, "gia_tri": str(v)} for k, v in summary.items()]).to_csv(
        out_dir / "invoice_summary.csv", index=False, encoding="utf-8-sig")


def main(argv: list[str] | None = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Đọc hóa đơn đầu vào, gắn cờ rủi ro, ghi kết quả.")
    p.add_argument("--src", default="data/raw/invoices", help="thư mục chứa coded/nocode/pos.xlsx")
    p.add_argument("--out", default="data/processed/invoice_register", help="thư mục ghi kết quả")
    p.add_argument("--buyer-mst", default=None, help="MST đơn vị được kiểm toán (kiểm tra người mua)")
    args = p.parse_args(argv)
    df = load_register(Path(args.src))
    flagged = flag_register(df, buyer_mst=args.buyer_mst)
    summary = summarize(flagged)
    write_outputs(flagged, summary, Path(args.out))
    print(f"{summary['n_invoices']} hóa đơn; mức rủi ro: {summary['risk_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
