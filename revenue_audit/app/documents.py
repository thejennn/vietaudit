"""Nối OCR vào luồng kiểm toán: đọc chứng từ, lập sổ đăng ký chứng từ, đối chiếu với sổ.

Luồng (Master Doc mục 5.1): ảnh/PDF chứng từ -> OCR + trích trường (docai/ocr.py) -> trường
confidence thấp hoặc không qua kiểm tra bị gắn cờ -> kiểm toán viên xác nhận -> đối chiếu với
bảng giao dịch và phiếu giao của doanh nghiệp. Chứng từ còn trường bị gắn cờ KHÔNG được tự kết
luận khớp hay lệch: trạng thái của nó là "chờ xác nhận", kèm kết quả tạm tính.

Module còn dựng bộ chứng từ từ chính các dòng của một bộ dữ liệu (render_pack) để đo cả luồng:
chứng từ dựng từ sổ thì phải khớp sổ, chứng từ bị sửa có kiểm soát thì phải bị báo lệch.

Module này KHÔNG đọc ground truth của bộ benchmark.
"""
from __future__ import annotations

import io
import random
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
from PIL import Image

from revenue_audit.docai import ocr, render
from revenue_audit.docai.normalize import normalize_code, normalize_date, normalize_text

STATUS_MATCH = "Khớp sổ"
STATUS_DIFF = "Lệch so với sổ"
STATUS_MISSING = "Không tìm thấy trong sổ"
STATUS_REVIEW = "Chờ kiểm toán viên xác nhận"
STATUSES = (STATUS_MATCH, STATUS_DIFF, STATUS_MISSING, STATUS_REVIEW)
FIELD_LABEL = {
    "invoice_no": "Số hóa đơn", "invoice_date": "Ngày hóa đơn", "customer_name": "Khách hàng",
    "amount_vnd": "Tiền hàng", "tax_vnd": "Tiền thuế", "delivery_id": "Mã phiếu giao",
    "delivery_date": "Ngày giao", "order_ref": "Mã đơn hàng",
}
TAMPER_KINDS = ("date", "amount")


def ocr_ready() -> tuple[bool, str]:
    """Kiểm tra Tesseract và dữ liệu ngôn ngữ đã sẵn sàng chưa. Trả về (sẵn sàng, lý do nếu chưa)."""
    try:
        languages = ocr._tesseract().get_languages(config="")
    except ImportError:
        return False, "Chưa cài gói pytesseract trong môi trường Python đang chạy."
    except Exception as e:  # pytesseract ném nhiều kiểu lỗi khi thiếu chương trình tesseract
        return False, f"Không gọi được Tesseract: {e}"
    if ocr.TESSERACT_LANG not in languages:
        return False, (f"Tesseract chưa có dữ liệu ngôn ngữ '{ocr.TESSERACT_LANG}'. Đặt biến môi "
                       f"trường TESSDATA_PREFIX trỏ tới thư mục chứa {ocr.TESSERACT_LANG}.traineddata.")
    return True, ""


def load_image(source, name: str | None = None) -> Image.Image:
    """Ảnh trang đầu của một chứng từ. `source`: đường dẫn, bytes hoặc file-like (upload).

    PDF được dựng thành ảnh ở render.DPI; các định dạng khác mở bằng PIL.
    """
    name = str(name or (source if isinstance(source, (str, Path)) else getattr(source, "name", "")))
    if isinstance(source, (str, Path)):
        data = Path(source).read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        data = source.read()
    if name.lower().endswith(".pdf") or data[:5] == b"%PDF-":
        import pymupdf

        with pymupdf.open(stream=data, filetype="pdf") as doc:
            pix = doc[0].get_pixmap(dpi=render.DPI, alpha=False)
            return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
    return Image.open(io.BytesIO(data)).convert("RGB")


def infer_period(tables: dict[str, pd.DataFrame]) -> tuple[str, str] | None:
    """Kỳ kiểm toán suy từ dữ liệu: năm dương lịch có nhiều hóa đơn nhất trong bảng giao dịch."""
    years = pd.to_datetime(tables["transactions"]["invoice_date"], errors="coerce").dt.year.dropna()
    if years.empty:
        return None
    year = int(years.mode().iloc[0])
    return date(year, 1, 1).isoformat(), date(year, 12, 31).isoformat()


def customer_names(tables: dict[str, pd.DataFrame]) -> list[str] | None:
    """Danh mục tên khách hàng để đối chiếu khi trích trường; None nếu bộ không có bảng customers."""
    customers = tables.get("customers")
    if customers is None or "name" not in customers.columns:
        return None
    return sorted({str(n) for n in customers["name"].dropna() if str(n).strip()})


def read_document(source, name: str, customers=None, period=None,
                  config: dict | None = None) -> dict:
    """OCR và trích trường một chứng từ. Trả về kết quả của ocr.extract kèm tên file."""
    config = ocr.load_config() if config is None else config
    result = ocr.extract(load_image(source, name), customers, period=period, config=config)
    return {"file": name, **result}


def register(docs: list[dict]) -> pd.DataFrame:
    """Sổ đăng ký chứng từ: mỗi chứng từ một dòng, mỗi trường một cột giá trị.

    Cột `flagged_fields` liệt kê các trường cần kiểm toán viên xác nhận kèm lý do.
    """
    rows = []
    for d in docs:
        row = {"file": d["file"], "doc_type": d["doc_type"], "needs_review": d["needs_review"]}
        flagged = []
        for field in ocr.ALL_FIELDS:
            f = d["fields"].get(field)
            row[field] = f["value"] if f else None
            if f and f["needs_review"]:
                flagged.append(f"{FIELD_LABEL[field]}: {f['reason']}")
        row["flagged_fields"] = "; ".join(flagged)
        rows.append(row)
    columns = ["file", "doc_type", "needs_review", *ocr.ALL_FIELDS, "flagged_fields"]
    return pd.DataFrame(rows, columns=columns)


def _same_amount(a, b) -> bool:
    return a is not None and pd.notna(b) and abs(float(a) - float(b)) < 0.5


def _name_map(tables: dict[str, pd.DataFrame]) -> dict[str, str]:
    customers = tables.get("customers")
    if customers is None or "name" not in customers.columns:
        return {}
    return {str(i): normalize_text(n) for i, n in zip(customers["customer_id"], customers["name"])}


def _diffs_invoice(doc: pd.Series, txn: pd.Series, names: dict[str, str]) -> list[str]:
    diffs = []
    book_date = normalize_date(txn["invoice_date"]) if pd.notna(txn["invoice_date"]) else None
    if doc["invoice_date"] is not None and doc["invoice_date"] != book_date:
        diffs.append(f"ngày hóa đơn: chứng từ {doc['invoice_date']}, sổ {book_date}")
    if doc["amount_vnd"] is not None and not _same_amount(doc["amount_vnd"], txn["amount_vnd"]):
        diffs.append(f"tiền hàng: chứng từ {int(doc['amount_vnd']):,}, sổ {float(txn['amount_vnd']):,.0f}")
    book_name = names.get(str(txn["customer_id"]))
    if doc["customer_name"] is not None and book_name and doc["customer_name"] != book_name:
        diffs.append(f"khách hàng: chứng từ '{doc['customer_name']}', sổ '{book_name}'")
    return diffs


def _diffs_delivery(doc: pd.Series, note: pd.Series) -> list[str]:
    diffs = []
    book_date = normalize_date(note["delivery_date"]) if pd.notna(note["delivery_date"]) else None
    if doc["delivery_date"] is not None and doc["delivery_date"] != book_date:
        diffs.append(f"ngày giao: chứng từ {doc['delivery_date']}, sổ {book_date}")
    book_order = normalize_code(note["order_id"]) if pd.notna(note.get("order_id")) else None
    if doc["order_ref"] is not None and book_order and doc["order_ref"] != book_order:
        diffs.append(f"mã đơn hàng: chứng từ {doc['order_ref']}, sổ {book_order}")
    return diffs


def reconcile_documents(reg: pd.DataFrame, tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Đối chiếu từng chứng từ trong sổ đăng ký với sổ của doanh nghiệp.

    Hóa đơn tìm theo số hóa đơn trong bảng transactions rồi so ngày, tiền hàng, khách hàng (khi bộ
    có bảng customers). Phiếu giao tìm theo mã phiếu trong delivery_notes rồi so ngày giao và mã
    đơn hàng. Khi số hóa đơn trùng nhiều dòng (dấu hiệu REV-DUP), lấy dòng ít lệch nhất và ghi chú.

    Trạng thái: "Khớp sổ", "Lệch so với sổ", "Không tìm thấy trong sổ"; chứng từ còn trường bị
    gắn cờ thì là "Chờ kiểm toán viên xác nhận" và kết quả so sánh chỉ là tạm tính (cột `tentative`).
    """
    txn = tables["transactions"]
    notes = tables["delivery_notes"]
    names = _name_map(tables)
    txn_keys = txn["invoice_no"].map(normalize_code)
    note_keys = notes["delivery_id"].map(normalize_code)
    rows = []
    for _, doc in reg.iterrows():
        # Trường không đọc được là NaN trong DataFrame; đưa về None để không bị coi là một giá trị.
        doc = doc.astype(object).where(doc.notna(), None)
        is_invoice = doc["doc_type"] == "invoice"
        key = doc["invoice_no"] if is_invoice else doc["delivery_id"]
        matched = (txn[txn_keys == key] if is_invoice else notes[note_keys == key]) if key else None
        txn_id, detail = None, []
        if not key:
            tentative = STATUS_MISSING
            detail.append("không đọc được " + ("số hóa đơn" if is_invoice else "mã phiếu giao"))
        elif matched.empty:
            tentative = STATUS_MISSING
        else:
            scored = [(_diffs_invoice(doc, r, names) if is_invoice else _diffs_delivery(doc, r), r)
                      for _, r in matched.iterrows()]
            diffs, best = min(scored, key=lambda t: len(t[0]))
            detail.extend(diffs)
            tentative = STATUS_DIFF if diffs else STATUS_MATCH
            if len(matched) > 1:
                detail.append(f"{len(matched)} dòng trong sổ có cùng mã này")
            if is_invoice:
                txn_id = best["txn_id"]
            else:
                linked = txn[txn["delivery_id"] == best["delivery_id"]]
                txn_id = linked["txn_id"].iloc[0] if len(linked) else None
        status = STATUS_REVIEW if doc["needs_review"] else tentative
        if doc["needs_review"] and doc["flagged_fields"]:
            detail.append("cần xác nhận: " + doc["flagged_fields"])
        rows.append({"file": doc["file"], "doc_type": doc["doc_type"], "key": key,
                     "status": status, "tentative": tentative, "txn_id": txn_id,
                     "detail": "; ".join(detail)})
    return pd.DataFrame(rows, columns=["file", "doc_type", "key", "status", "tentative", "txn_id",
                                       "detail"])


# --- Dựng chứng từ từ dữ liệu của một bộ -------------------------------------------------------


def _vat_rate(amount: int, tax: int) -> float:
    """Thuế suất in trên hóa đơn, làm tròn tới phần trăm."""
    return round(tax / amount, 2) if amount else 0.0


def _tamper(rec, kind: str, rng: random.Random):
    """Sửa có kiểm soát một trường trên CHỨNG TỪ (sổ giữ nguyên), để chứng từ lệch sổ thật."""
    is_invoice = isinstance(rec, render.InvoiceRecord)
    date_attr = "invoice_date" if is_invoice else "delivery_date"
    if kind == "amount" and is_invoice:
        step = 10 ** max(0, len(str(rec.amount_vnd)) - 2)  # đổi ở chữ số có nghĩa thứ hai
        amount = rec.amount_vnd + step * rng.choice((1, 2, 3))
        # Thuế tính lại theo thuế suất in trên chứng từ: chứng từ bị sửa vẫn nhất quán nội bộ, nên
        # chỉ việc đối chiếu với sổ mới phát hiện được.
        return replace(rec, amount_vnd=amount, tax_vnd=round(amount * rec.vat_rate))
    shift = rng.choice((-3, -2, -1, 1, 2, 3, 5, 7))
    return replace(rec, **{date_attr: getattr(rec, date_attr) + timedelta(days=shift)})


def render_pack(tables: dict[str, pd.DataFrame], out_dir: Path, n_invoices: int,
                n_deliveries: int = 0, seed: int = 0, tamper_rate: float = 0.0,
                fonts: tuple[str, ...] | None = None) -> list[dict]:
    """Dựng PDF hóa đơn và phiếu giao từ chính các dòng của bộ dữ liệu.

    `tables` cần "invoices" và "customers" (và "delivery_notes" khi n_deliveries > 0). Chỉ lấy hóa
    đơn có tiền hàng dương và phiếu giao có ngày giao. Bố cục, phông, định dạng tiền và ngày chọn
    ngẫu nhiên theo `seed`. Với xác suất `tamper_rate`, một trường (ngày hoặc tiền) trên chứng từ
    bị sửa khác sổ. Trả về danh sách nhãn: file PDF, loại, khóa trong sổ, trường bị sửa (nếu có).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    fonts = tuple(fonts or render.available_fonts())
    names = {str(i): str(n) for i, n in zip(tables["customers"]["customer_id"],
                                            tables["customers"]["name"])}
    inv = tables["invoices"].copy()
    inv["amount_vnd"] = pd.to_numeric(inv["amount_vnd"], errors="coerce")
    inv["tax_vnd"] = pd.to_numeric(inv["tax_vnd"], errors="coerce").fillna(0)
    inv = inv[(inv["amount_vnd"] > 0) & inv["invoice_date"].notna()
              & ~inv["invoice_no"].duplicated(keep=False)]
    labels = []

    def finish(rec, kind: str, key: str, i: int) -> None:
        tampered = None
        if tamper_rate and rng.random() < tamper_rate:
            tampered = rng.choice(TAMPER_KINDS) if kind == "invoice" else "date"
            rec = _tamper(rec, tampered, rng)
        pdf = out_dir / f"{'INV' if kind == 'invoice' else 'DLV'}-{i:04d}.pdf"
        (render.render_invoice_pdf if kind == "invoice" else render.render_delivery_pdf)(rec, pdf)
        labels.append({"file": pdf.name, "doc_type": kind, "key": normalize_code(key),
                       "tampered": tampered, "layout": rec.layout, "font": rec.font})

    def style() -> dict:
        layout = rng.choice(sorted(render.INVOICE_LAYOUTS))
        return {"layout": layout, "font": rng.choice(fonts), "money_fmt": rng.randrange(4)}

    for i, (_, r) in enumerate(inv.sample(min(n_invoices, len(inv)), random_state=seed).iterrows(), 1):
        st = style()
        amount, tax = int(r["amount_vnd"]), int(r["tax_vnd"])
        rec = render.InvoiceRecord(
            invoice_no=str(r["invoice_no"]), customer_name=names.get(str(r["customer_id"]),
                                                                     str(r["customer_id"])),
            invoice_date=date.fromisoformat(str(r["invoice_date"])[:10]), amount_vnd=amount,
            tax_vnd=tax, vat_rate=_vat_rate(amount, tax),
            date_fmt=(render.LONG_DATE if st["layout"] == "C"
                      else rng.choice(render._BENCH_DATE_FMTS[st["layout"]])), **st)
        finish(rec, "invoice", r["invoice_no"], i)

    if n_deliveries:
        dn = tables["delivery_notes"]
        dn = dn[dn["delivery_date"].notna() & dn["delivery_id"].notna()]
        orders = tables.get("sales_orders")
        cust_of_order = ({} if orders is None else
                         dict(zip(orders["order_id"].astype(str), orders["customer_id"].astype(str))))
        dn = dn[dn["order_id"].astype(str).isin(cust_of_order)]  # cần biết khách hàng nhận
        for i, (_, r) in enumerate(dn.sample(min(n_deliveries, len(dn)), random_state=seed).iterrows(), 1):
            st = style()
            cust = cust_of_order[str(r["order_id"])]
            rec = render.DeliveryRecord(
                delivery_id=str(r["delivery_id"]), customer_name=names.get(cust, cust),
                delivery_date=date.fromisoformat(str(r["delivery_date"])[:10]),
                order_ref=str(r["order_id"]),
                date_fmt=rng.choice(render._BENCH_DATE_FMTS[st["layout"]]), **st)
            finish(rec, "delivery", r["delivery_id"], i)
    return labels
