"""Test luồng chứng từ -> sổ đăng ký -> đối chiếu với sổ (revenue_audit/app/documents.py)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from revenue_audit.app import documents as D  # noqa: E402
from revenue_audit.benchmark import docflow_eval as E  # noqa: E402


def _tables() -> dict[str, pd.DataFrame]:
    """Bảng nhỏ đúng schema nguồn (docs/SCHEMA.md); hai dòng trùng số hóa đơn INV003."""
    transactions = pd.DataFrame({
        "txn_id": ["TX1", "TX2", "TX3", "TX4"],
        "invoice_no": ["INV001", "INV002", "INV003", "INV003"],
        "delivery_id": ["DN001", "DN002", None, None],
        "entry_id": ["GL1", "GL2", "GL3", "GL4"],
        "customer_id": ["C1", "C2", "C1", "C1"],
        "invoice_date": ["2026-03-05", "2026-12-30", "2026-07-01", "2026-07-02"],
        "delivery_date": ["2026-03-06", "2026-12-31", None, None],
        "posting_date": ["2026-03-05", "2026-12-30", "2026-07-01", "2026-07-02"],
        "amount_vnd": [96334000.0, 5925000.0, 1000000.0, 1000000.0],
    })
    delivery_notes = pd.DataFrame({
        "delivery_id": ["DN001", "DN002"], "order_id": ["SO001", "SO002"],
        "invoice_no": ["INV001", "INV002"], "delivery_date": ["2026-03-06", "2026-12-31"],
        "confirmed": ["True", "True"], "confirm_date": ["2026-03-06", "2026-12-31"],
    })
    customers = pd.DataFrame({"customer_id": ["C1", "C2"],
                              "name": ["Công ty Cổ phần Đầu tư Minh Phát",
                                       "Công ty TNHH Giải pháp Số Sao Việt"],
                              "region": [None, None]})
    invoices = pd.DataFrame({
        "invoice_no": ["INV001", "INV002"], "customer_id": ["C1", "C2"],
        "order_id": ["SO001", "SO002"], "invoice_date": ["2026-03-05", "2026-12-30"],
        "amount_vnd": ["96334000", "5925000"], "tax_vnd": ["9633400", "474000"],
        "status": ["issued", "issued"],
    })
    sales_orders = pd.DataFrame({"order_id": ["SO001", "SO002"], "customer_id": ["C1", "C2"],
                                 "order_date": ["2026-03-05", "2026-12-30"],
                                 "contract_id": [None, None]})
    return {"transactions": transactions, "delivery_notes": delivery_notes,
            "customers": customers, "invoices": invoices, "sales_orders": sales_orders}


def _field(value, needs_review=False, reason="ok"):
    return {"value": value, "raw": str(value), "conf": 0.95, "needs_review": needs_review,
            "reason": reason}


def _invoice_doc(name, no, day, amount, customer="công ty cổ phần đầu tư minh phát", **flags):
    fields = {"invoice_no": _field(no), "invoice_date": _field(day),
              "customer_name": _field(customer), "amount_vnd": _field(amount),
              "tax_vnd": _field(amount // 10)}
    for key, reason in flags.items():
        fields[key] = _field(fields[key]["value"], True, reason)
    return {"file": name, "doc_type": "invoice", "fields": fields,
            "needs_review": any(f["needs_review"] for f in fields.values())}


def _delivery_doc(name, delivery_id, day, order="SO001"):
    fields = {"delivery_id": _field(delivery_id), "delivery_date": _field(day),
              "customer_name": _field("công ty cổ phần đầu tư minh phát"),
              "order_ref": _field(order)}
    return {"file": name, "doc_type": "delivery", "fields": fields, "needs_review": False}


def test_infer_period_and_customer_names():
    tables = _tables()
    assert D.infer_period(tables) == ("2026-01-01", "2026-12-31")
    assert D.customer_names(tables) == sorted(tables["customers"]["name"])
    assert D.customer_names({"transactions": tables["transactions"]}) is None


def test_register_has_one_row_per_document_with_flag_reasons():
    docs = [_invoice_doc("a.png", "INV001", "2026-03-05", 96334000),
            _invoice_doc("b.png", "INV002", "2026-12-30", 5925000,
                         invoice_date="confidence thấp")]
    reg = D.register(docs)
    assert list(reg["file"]) == ["a.png", "b.png"]
    assert list(reg["needs_review"]) == [False, True]
    assert reg.loc[1, "flagged_fields"] == "Ngày hóa đơn: confidence thấp"
    assert pd.isna(reg.loc[0, "delivery_id"])


def test_reconcile_documents_statuses():
    tables = _tables()
    docs = [
        _invoice_doc("khop.png", "INV001", "2026-03-05", 96334000),
        _invoice_doc("lech_tien.png", "INV001", "2026-03-05", 97334000),
        _invoice_doc("lech_khach.png", "INV001", "2026-03-05", 96334000,
                     customer="công ty tnhh giải pháp số sao việt"),
        _invoice_doc("khong_co.png", "INV999", "2026-03-05", 1000),
        _invoice_doc("cho_xem.png", "INV001", "2028-03-05", 96334000,
                     invoice_date="ngày nằm ngoài kỳ kiểm toán"),
        _invoice_doc("trung_so.png", "INV003", "2026-07-02", 1000000),
        _delivery_doc("pg_khop.png", "DN001", "2026-03-06"),
        _delivery_doc("pg_lech.png", "DN002", "2027-01-03", order="SO002"),
    ]
    rec = D.reconcile_documents(D.register(docs), tables).set_index("file")

    assert rec.loc["khop.png", ["status", "txn_id"]].tolist() == [D.STATUS_MATCH, "TX1"]
    assert rec.loc["lech_tien.png", "status"] == D.STATUS_DIFF
    assert "tiền hàng" in rec.loc["lech_tien.png", "detail"]
    assert rec.loc["lech_khach.png", "status"] == D.STATUS_DIFF
    assert rec.loc["khong_co.png", "status"] == D.STATUS_MISSING
    # Còn trường bị gắn cờ: không tự kết luận, chỉ ghi kết quả tạm tính.
    assert rec.loc["cho_xem.png", ["status", "tentative"]].tolist() == [D.STATUS_REVIEW, D.STATUS_DIFF]
    assert "cần xác nhận" in rec.loc["cho_xem.png", "detail"]
    # Hai dòng trùng số hóa đơn: lấy dòng khớp và ghi chú số dòng trùng.
    assert rec.loc["trung_so.png", ["status", "txn_id"]].tolist() == [D.STATUS_MATCH, "TX4"]
    assert "2 dòng" in rec.loc["trung_so.png", "detail"]
    assert rec.loc["pg_khop.png", ["status", "txn_id"]].tolist() == [D.STATUS_MATCH, "TX1"]
    assert rec.loc["pg_lech.png", "status"] == D.STATUS_DIFF
    assert "ngày giao" in rec.loc["pg_lech.png", "detail"]


def test_render_pack_builds_documents_from_table_rows(tmp_path):
    tables = _tables()
    labels = D.render_pack(tables, tmp_path, n_invoices=2, n_deliveries=2, seed=3)
    assert sorted(lab["key"] for lab in labels) == ["DN001", "DN002", "INV001", "INV002"]
    assert all((tmp_path / lab["file"]).read_bytes()[:4] == b"%PDF" for lab in labels)
    assert all(lab["tampered"] is None for lab in labels)

    tampered = D.render_pack(tables, tmp_path / "t", n_invoices=2, n_deliveries=2, seed=3,
                             tamper_rate=1.0)
    assert {lab["tampered"] for lab in tampered} <= set(D.TAMPER_KINDS)
    assert all(lab["tampered"] == "date" for lab in tampered if lab["doc_type"] == "delivery")


def test_load_image_reads_pdf_and_bytes(tmp_path):
    labels = D.render_pack(_tables(), tmp_path, n_invoices=1, seed=1)
    pdf = tmp_path / labels[0]["file"]
    from_path = D.load_image(pdf)
    from_bytes = D.load_image(pdf.read_bytes(), "upload.pdf")
    assert from_path.size == from_bytes.size and from_path.mode == "RGB"


def test_classify_outcome_and_summary():
    assert E.classify_outcome(D.STATUS_MATCH, False) == E.OUTCOME_AUTO_OK
    assert E.classify_outcome(D.STATUS_DIFF, False) == E.OUTCOME_FALSE_ALARM
    assert E.classify_outcome(D.STATUS_MISSING, False) == E.OUTCOME_FALSE_ALARM
    assert E.classify_outcome(D.STATUS_REVIEW, False) == E.OUTCOME_REVIEW
    assert E.classify_outcome(D.STATUS_DIFF, True) == E.OUTCOME_DETECTED
    assert E.classify_outcome(D.STATUS_MATCH, True) == E.OUTCOME_MISSED
    assert E.classify_outcome(D.STATUS_MISSING, True) == E.OUTCOME_WRONG_KIND
    assert E.classify_outcome(D.STATUS_REVIEW, True) == E.OUTCOME_REVIEW

    rows = [{"level": "clean", "tampered": None, "outcome": E.OUTCOME_AUTO_OK},
            {"level": "clean", "tampered": "date", "outcome": E.OUTCOME_DETECTED},
            {"level": "stamp", "tampered": None, "outcome": E.OUTCOME_REVIEW}]
    assert E.summarize(rows) == [
        {"group": "tất cả", "tampered": False, "n": 2, E.OUTCOME_AUTO_OK: 1, E.OUTCOME_REVIEW: 1},
        {"group": "tất cả", "tampered": True, "n": 1, E.OUTCOME_DETECTED: 1}]
    assert [r["group"] for r in E.summarize(rows, "level")] == ["clean", "clean", "stamp"]


def _tesseract_available() -> bool:
    return D.ocr_ready()[0]


def test_document_flow_end_to_end_with_tesseract(tmp_path):
    """Dựng một hóa đơn từ bảng, OCR, đối chiếu: không được báo lệch hay không tìm thấy."""
    if not _tesseract_available():
        pytest.skip("Tesseract hoặc vie.traineddata chưa cài (đặt TESSDATA_PREFIX)")
    tables = _tables()
    labels = D.render_pack(tables, tmp_path, n_invoices=1, seed=5, fonts=("arial",))
    doc = D.read_document(tmp_path / labels[0]["file"], labels[0]["file"],
                          D.customer_names(tables), D.infer_period(tables))
    rec = D.reconcile_documents(D.register([doc]), tables).iloc[0]
    assert rec["key"] == labels[0]["key"]
    assert rec["status"] in (D.STATUS_MATCH, D.STATUS_REVIEW)
    assert rec["tentative"] == D.STATUS_MATCH


def test_reconcile_treats_unread_field_as_missing_not_as_difference():
    tables = _tables()
    doc = _invoice_doc("thieu_ngay.png", "INV001", "2026-03-05", 96334000)
    doc["fields"]["invoice_date"] = {"value": None, "raw": None, "conf": None,
                                     "needs_review": True, "reason": "không tìm thấy"}
    doc["needs_review"] = True
    other = _invoice_doc("du.png", "INV002", "2026-12-30", 5925000,
                         customer="công ty tnhh giải pháp số sao việt")
    rec = D.reconcile_documents(D.register([doc, other]), tables).set_index("file")
    # Ngày không đọc được: chờ xác nhận, nhưng các trường đọc được đều khớp nên tạm tính là khớp.
    assert rec.loc["thieu_ngay.png", ["status", "tentative"]].tolist() == [D.STATUS_REVIEW, D.STATUS_MATCH]
    assert "nan" not in rec.loc["thieu_ngay.png", "detail"]
    assert rec.loc["du.png", "status"] == D.STATUS_MATCH
