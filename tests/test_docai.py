import os
import shutil
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revenue_audit.docai.normalize import normalize_amount, normalize_date  # noqa: E402
from revenue_audit.docai import render as R  # noqa: E402

pytestmark = pytest.mark.skipif(not os.path.exists(R.FONT_REG),
                                reason="thiếu font Arial (C:/Windows/Fonts/arial.ttf)")


def _sample_invoice() -> R.InvoiceRecord:
    return R.InvoiceRecord(
        invoice_no="HD-2026-00042",
        customer_name="Công ty TNHH Thương mại Hòa Bình",
        invoice_date=date(2026, 3, 5),
        amount_vnd=550_000_000,
        tax_vnd=55_000_000,
        money_fmt=0,
        date_fmt=0,
    )


def test_render_invoice_pdf_and_ground_truth(tmp_path):
    rec = _sample_invoice()
    pdf = tmp_path / "inv.pdf"
    bboxes = R.render_invoice_pdf(rec, pdf)
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"
    gt = R.invoice_ground_truth(rec, bboxes)
    assert set(gt) == {"invoice_no", "invoice_date", "customer_name", "amount_vnd", "tax_vnd"}
    assert gt["amount_vnd"]["value"] == 550000000
    assert gt["tax_vnd"]["value"] == 55000000
    assert gt["invoice_date"]["value"] == "2026-03-05"
    assert gt["invoice_no"]["value"] == "HD-2026-00042"
    assert gt["customer_name"]["value"] == "công ty tnhh thương mại hòa bình"
    # Các trường hiển thị trên trang đều có bbox
    assert all(gt[k]["bbox"] is not None for k in gt)


def test_render_delivery_pdf_and_ground_truth(tmp_path):
    rec = R.DeliveryRecord(
        delivery_id="PGH-00007", customer_name="Công ty Cổ phần Vận tải Hải Long",
        delivery_date=date(2026, 11, 2), order_ref="DH-2026-4471", money_fmt=1, date_fmt=1,
    )
    pdf = tmp_path / "dlv.pdf"
    bboxes = R.render_delivery_pdf(rec, pdf)
    assert pdf.read_bytes()[:4] == b"%PDF"
    gt = R.delivery_ground_truth(rec, bboxes)
    assert set(gt) == {"delivery_id", "delivery_date", "customer_name", "order_ref"}
    assert gt["delivery_date"]["value"] == "2026-11-02"
    assert gt["delivery_date"]["raw"] == "02-11-2026"


def test_money_formats_render_as_expected():
    assert R.format_money(550_000_000, 0) == "550.000.000 VNĐ"
    assert R.format_money(550_000_000, 1) == "550,000,000"
    assert normalize_amount(R.format_money(550_000_000, 2)) == 550000000


def test_normalize_amount():
    assert normalize_amount("550.000.000 VNĐ") == 550000000
    assert normalize_amount("550,000,000") == 550000000
    assert normalize_amount("550000000") == 550000000
    assert normalize_amount("550 000 000 đ") == 550000000
    assert normalize_amount("55.00") is None
    assert normalize_amount("abc") is None
    assert normalize_amount("") is None


def test_normalize_date():
    assert normalize_date("05/03/2026") == "2026-03-05"
    assert normalize_date("05-03-2026") == "2026-03-05"
    assert normalize_date("07 -07-2026") == "2026-07-07"  # khoảng trắng do OCR
    assert normalize_date("2026-03-05") == "2026-03-05"
    assert normalize_date("31/02/2026") is None
    assert normalize_date("không phải ngày") is None


def _tesseract_available() -> bool:
    has_bin = shutil.which("tesseract") is not None or Path(
        "C:/Program Files/Tesseract-OCR/tesseract.exe").exists()
    prefix = os.environ.get("TESSDATA_PREFIX", "")
    has_lang = bool(prefix) and (Path(prefix) / "vie.traineddata").exists()
    return has_bin and has_lang


def test_extract_runs_on_sample_image(tmp_path):
    try:
        import pytesseract  # noqa: F401
    except ImportError:
        pytest.skip("pytesseract chưa cài trong venv")
    if not _tesseract_available():
        pytest.skip("Tesseract hoặc vie.traineddata chưa cài (đặt TESSDATA_PREFIX)")
    from revenue_audit.docai.ocr import ALL_FIELDS, extract

    rec = _sample_invoice()
    pdf = tmp_path / "inv.pdf"
    R.render_invoice_pdf(rec, pdf)
    img = R.augment(R.rasterize_pdf(pdf), "medium", seed=1)
    png = tmp_path / "inv.png"
    img.save(png)
    res = extract(png)
    assert res["doc_type"] in ("invoice", "delivery")
    assert set(res["fields"]) <= set(ALL_FIELDS)
    for f in res["fields"].values():
        assert set(f) >= {"value", "raw", "conf", "needs_review", "reason"}
    assert isinstance(res["needs_review"], bool)


# --- Bộ benchmark nhiều bố cục ---

@pytest.mark.parametrize("layout", ["A", "B", "C"])
def test_bench_invoice_layouts_render(tmp_path, layout):
    import random

    rec = R.build_bench_invoice(random.Random(layout), 42, layout)
    assert rec.tax_vnd * 100 == rec.amount_vnd * round(rec.vat_rate * 100)
    pdf = tmp_path / "inv.pdf"
    gt = R.invoice_ground_truth(rec, R.render_invoice_pdf(rec, pdf))
    assert pdf.read_bytes()[:4] == b"%PDF"
    assert all(gt[k]["bbox"] is not None for k in gt)
    assert gt["invoice_date"]["raw"].startswith("Ngày ") == (layout == "C")


@pytest.mark.parametrize("layout", ["A", "B", "C"])
def test_bench_delivery_layouts_render(tmp_path, layout):
    import random

    rec = R.build_bench_delivery(random.Random(layout), 7, layout)
    pdf = tmp_path / "dlv.pdf"
    gt = R.delivery_ground_truth(rec, R.render_delivery_pdf(rec, pdf))
    assert pdf.read_bytes()[:4] == b"%PDF"
    assert all(gt[k]["bbox"] is not None for k in gt)


def test_generate_bench_labels_splits_and_rebuilt_images(tmp_path):
    import json

    stats = R.generate_bench(tmp_path, n_per_layout=2, n_dev=1, layouts=("A", "B"))
    assert stats == {"docs": 8, "images": 0}
    assert not list(tmp_path.glob("*.png"))  # ảnh nhiễu không lưu, dựng lại từ seed
    assert (tmp_path / "customers.txt").read_text(encoding="utf-8").splitlines() == R.CUSTOMER_MASTER
    gts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(tmp_path.glob("*.json"))]
    assert sorted(g["split"] for g in gts) == ["dev"] * 4 + ["test"] * 4
    assert {g["layout"] for g in gts} == {"A", "B"}

    gt = gts[0]
    clean = R.load_variant(tmp_path, gt, "clean")
    lowres = R.load_variant(tmp_path, gt, "lowres")
    assert lowres.size[0] == round(clean.size[0] * 0.5)
    stamp = R.load_variant(tmp_path, gt, "stamp")
    assert stamp.size == clean.size
    assert stamp.tobytes() == R.load_variant(tmp_path, gt, "stamp").tobytes()  # tái lập được


# --- Trích trường từ các dòng OCR (không cần Tesseract) ---

def _line(text: str, conf: float = 0.95):
    return (text, conf, [conf] * len(text.split(" ")))


MASTER = ["Công ty Cổ phần Đầu tư Minh Phát", "Công ty Cổ phần Đầu tư Minh Phúc",
          "Công ty TNHH Giải pháp Số Sao Việt"]


def test_extract_from_lines_tolerates_misread_label_diacritics():
    from revenue_audit.docai.ocr import extract_from_lines

    # Dòng lấy từ kết quả Tesseract thật trên phần dev: nhãn sai dấu, "GTGT" thành "OTGT".
    lines = [
        _line("HOA ĐƠN GIA TRỊ GIÁ TÃNG Ký hiệu: 1C26TQT"),
        _line("(Bản thể hiện của hóa đơn điện tử) Số: 00002007"),
        _line("Ngày 05 tháng 03 năm 2026"),
        _line("Mã số thuế: 0312345678"),
        _line("Tên đơn vị: Công ty TNHH Giải pháp Số Sao Việt"),
        _line("Cộng tiên hàng: 96,334,000"),
        _line("Thuế suất GTOT: 10% Tiền thuế OTGT: 9,633,400"),
        _line("Tổng cộng tiền thanh toán: 105,967,400"),
    ]
    res = extract_from_lines(lines, MASTER)
    values = {k: v["value"] for k, v in res["fields"].items()}
    assert res["doc_type"] == "invoice"
    assert values == {"invoice_no": "00002007", "invoice_date": "2026-03-05",
                      "customer_name": "công ty tnhh giải pháp số sao việt",
                      "amount_vnd": 96334000, "tax_vnd": 9633400}
    assert not res["needs_review"]


def test_extract_from_lines_flags_tax_that_matches_no_vat_rate():
    from revenue_audit.docai.ocr import extract_from_lines

    lines = [_line("Mã hóa đơn: HD-2026-00042 Ngày hóa đơn: 05.03.2026"),
             _line("Đơn vị mua hàng: Công ty Cổ phần Đầu tư Minh Phát"),
             _line("Tiền hàng trước thuế: 100.000.000 VNĐ"),
             _line("Tiền thuế GTGT (8%); 40.000.000 VNĐ.")]
    res = extract_from_lines(lines, MASTER)
    assert res["fields"]["tax_vnd"]["value"] == 40000000
    assert res["fields"]["tax_vnd"]["needs_review"] and res["fields"]["amount_vnd"]["needs_review"]
    assert not res["fields"]["invoice_no"]["needs_review"]

    lines[-1] = _line("Tiền thuế GTGT (8%): 8.000.000 VNĐ")
    assert not extract_from_lines(lines, MASTER)["needs_review"]


def test_extract_from_lines_delivery_with_misread_title_and_low_confidence():
    from revenue_audit.docai.ocr import extract_from_lines

    lines = [_line("PHIÉU GIAO HÀNG Số phiều: GH/2026/02004"),
             _line("Liên 2: Giao khách hàng Ngày giao: 25.08.2026"),
             _line("Khách hàng nhận: Công ty Cổ phần Đầu tư Minh Phát"),
             _line("Đơn hàng tham chiều: DH-2026-8563 Kho xuất: Kho Tân Bình", conf=0.80)]
    res = extract_from_lines(lines, MASTER)
    f = res["fields"]
    assert res["doc_type"] == "delivery"
    assert f["delivery_id"]["value"] == "GH/2026/02004"
    assert f["delivery_date"]["value"] == "2026-08-25"
    assert f["order_ref"]["value"] == "DH-2026-8563"
    assert f["order_ref"]["needs_review"] and f["order_ref"]["reason"] == "confidence thấp"
    assert not f["delivery_id"]["needs_review"]


def test_match_customer_corrects_only_character_level_misreads():
    from revenue_audit.docai.normalize import normalize_text
    from revenue_audit.docai.ocr import match_customer

    def match(name):
        return match_customer(normalize_text(name), MASTER)

    assert match("Công ty TNHH Giải pháp Số Sao Việt") == ("công ty tnhh giải pháp số sao việt", "exact")
    # sai dấu và sai một ký tự: sửa về tên trong danh mục
    assert match("Oông ty TNHH Giải pháp Sô Sao Việt") == ("công ty tnhh giải pháp số sao việt",
                                                           "corrected")
    # thêm một từ: khách hàng khác, giữ nguyên tên đọc được
    assert match("Công ty Cổ phần Đầu tư Minh Phát Hưng")[1] == "unknown"
    # lệch đều hai tên trong danh mục (Phát / Phúc): không đoán
    assert match("Công ty Cổ phần Đầu tư Minh Phít")[1] == "unknown"


def test_customer_name_review_flag_follows_master_match():
    from revenue_audit.docai.ocr import extract_from_lines

    def name_field(name, customers):
        lines = [_line("Số hóa đơn: HD-2026-00001"), _line("Tên khách hàng:"), _line(name)]
        return extract_from_lines(lines, customers)["fields"]["customer_name"]

    misread = "Công ty Cỏ phần Đầu tư Minh Phát"
    assert not name_field(misread, None)["needs_review"]  # không có danh mục: lỗi lọt
    fixed = name_field(misread, MASTER)
    assert fixed["value"] == "công ty cổ phần đầu tư minh phát" and fixed["needs_review"]
    unknown = name_field("Cửa hàng Vật liệu Xây dựng Ba Miền", MASTER)
    assert unknown["value"] == "cửa hàng vật liệu xây dựng ba miền" and unknown["needs_review"]


# --- Chỉ số chấm điểm ---

def test_field_metrics_counts_precision_recall_and_silent_errors():
    from revenue_audit.docai.evaluate import field_metrics, summarize

    def rec(pred, correct, flagged, level="clean"):
        return {"layout": "A", "level": level, "field": "invoice_no", "pred": pred,
                "correct": correct, "needs_review": flagged}

    items = [rec("x", True, False)] * 6 + [rec("x", True, True)]      # 7 đúng, 1 bị gắn cờ thừa
    items += [rec("y", False, True), rec("y", False, False)]          # 2 sai, 1 lọt cờ
    items += [rec(None, False, True)]                                 # 1 không tìm thấy
    m = field_metrics(items)
    assert (m["n"], m["tp"], m["fp"], m["fn"]) == (10, 7, 2, 3)
    assert m["precision"] == round(7 / 9, 4) and m["recall"] == 0.7
    assert m["f1"] == round(2 * (7 / 9) * 0.7 / (7 / 9 + 0.7), 4)
    assert (m["flagged"], m["errors"], m["errors_flagged"], m["silent_errors"]) == (3, 3, 2, 1)

    docs = [{"layout": "A", "level": "clean", "type_correct": True, "needs_review": False}]
    rows = summarize(items, docs)
    keys = {(r["layout"], r["noise_level"], r["field"]) for r in rows}
    assert {("all", "all", "_all"), ("A", "clean", "invoice_no"), ("all", "clean", "_doc_type")} <= keys
    assert all(r["tp"] == 7 for r in rows if r["field"] in ("_all", "invoice_no"))


# --- Cấu hình đọc, kỳ kiểm toán, đọc hai lần, hiệu chỉnh ngưỡng ---

def test_parse_profile_reads_width_and_blur():
    from revenue_audit.docai.ocr import OCR_WIDTH, parse_profile

    assert parse_profile(None) == {"width": OCR_WIDTH, "blur": 0.0}
    assert parse_profile("base") == parse_profile(None)
    assert parse_profile("w2480") == {"width": 2480, "blur": 0.0}
    assert parse_profile("w3100b1.5") == {"width": 3100, "blur": 1.5}
    with pytest.raises(ValueError):
        parse_profile("blur2")


def test_prepare_resizes_to_profile_width():
    from PIL import Image

    from revenue_audit.docai.ocr import prepare

    img = Image.new("RGB", (400, 560), (255, 255, 255))
    out = prepare(img, width=800, blur=1.0)
    assert out.size == (800, 1120) and out.mode == "L"


def _delivery_lines(date_text: str, code: str = "BBGN-2026-0007"):
    return [_line("BIÊN BẢN GIAO NHẬN HÀNG HÓA"),
            _line(f"Số biên bản: {code} Ngày giao hàng: {date_text}"),
            _line("Bên nhận: Công ty Cổ phần Đầu tư Minh Phát"),
            _line("Theo đơn đặt hàng số: DH-2026-1234")]


def test_period_flags_out_of_period_date_and_future_year_code():
    from revenue_audit.docai.ocr import (REASON_FUTURE_YEAR, REASON_OUT_OF_PERIOD,
                                         extract_from_lines)

    period = ("2026-01-01", "2026-12-31")
    ok = extract_from_lines(_delivery_lines("05/03/2026"), MASTER, period)
    assert not ok["needs_review"] and ok["fields"]["delivery_date"]["in_period"]

    # Lỗi OCR điển hình: năm 2026 đọc thành 2028, confidence vẫn cao.
    bad = extract_from_lines(_delivery_lines("05/03/2028", "BBGN-2028-0007"), MASTER, period)
    assert bad["fields"]["delivery_date"]["reason"] == REASON_OUT_OF_PERIOD
    assert bad["fields"]["delivery_id"]["reason"] == REASON_FUTURE_YEAR
    assert not bad["fields"]["order_ref"]["needs_review"]

    # Không truyền kỳ thì không có cờ này (hành vi cũ).
    assert not extract_from_lines(_delivery_lines("05/03/2028"), MASTER)["needs_review"]


def test_order_ref_accepts_codes_without_year_group():
    from revenue_audit.docai.ocr import extract_from_lines

    lines = _delivery_lines("05/03/2026")
    lines[-1] = _line("Đơn hàng tham chiếu: SO050564 Kho xuất: Kho Tân Bình")
    assert extract_from_lines(lines, MASTER)["fields"]["order_ref"]["value"] == "SO050564"


def test_tax_check_uses_rate_printed_on_invoice():
    from revenue_audit.docai.ocr import extract_from_lines

    lines = [_line("Mã hóa đơn: INV048562 Ngày hóa đơn: 05.06.2015"),
             _line("Đơn vị mua hàng: Công ty Cổ phần Đầu tư Minh Phát"),
             _line("Tiền hàng trước thuế: 5.925.000 VNĐ"),
             _line("Tiền thuế GTGT (15%): 888.750 VNĐ")]
    assert not extract_from_lines(lines, MASTER)["needs_review"]


def test_combine_reads_agreement_disagreement_and_single_read():
    from revenue_audit.docai.ocr import (REASON_DISAGREE, REASON_LOW_CONF, REASON_SINGLE_READ,
                                         combine_reads, extract_from_lines)

    first = extract_from_lines(
        [(t, 0.8, [0.8] * len(t.split(" "))) for t, _, _ in _delivery_lines("05/03/2026")], MASTER)
    assert first["fields"]["delivery_date"]["reason"] == REASON_LOW_CONF

    # Lần hai trùng mọi trường: ngưỡng riêng cho trường hợp trùng nhau bỏ được cờ confidence.
    second = extract_from_lines(_delivery_lines("05/03/2026"), MASTER)
    both = combine_reads(first, second, dict.fromkeys(first["fields"], 0.7))
    assert not both["needs_review"]
    assert all(f["agree"] for f in both["fields"].values())
    strict = combine_reads(first, first, dict.fromkeys(first["fields"], 0.9))
    assert strict["fields"]["delivery_date"]["reason"] == REASON_LOW_CONF

    # Lần hai đọc năm khác: giữ giá trị lần một, gắn cờ, ghi giá trị kia.
    other = extract_from_lines(_delivery_lines("05/03/2028"), MASTER)
    mixed = combine_reads(second, other)
    f = mixed["fields"]["delivery_date"]
    assert (f["value"], f["alt_value"], f["reason"]) == ("2026-03-05", "2028-03-05", REASON_DISAGREE)
    assert not mixed["fields"]["order_ref"]["needs_review"]

    # Lần một không tìm thấy mã đơn hàng, lần hai tìm thấy.
    missing = extract_from_lines(_delivery_lines("05/03/2026")[:3], MASTER)
    filled = combine_reads(missing, second)
    assert filled["fields"]["order_ref"]["value"] == "DH-2026-1234"
    assert filled["fields"]["order_ref"]["reason"] == REASON_SINGLE_READ


def test_best_threshold_trades_silent_errors_against_review_load():
    from revenue_audit.docai.calibrate import best_threshold

    rows = ([{"conf": 0.95, "correct": True}] * 10 + [{"conf": 0.80, "correct": True}] * 3
            + [{"conf": 0.85, "correct": False}])
    # Bắt trường sai (conf 0,85) tốn 4 lượt xem lại (3 trường đúng và chính nó): đáng khi lỗi lọt
    # cờ đắt, không đáng khi rẻ.
    assert best_threshold(rows, silent_cost=50) == (0.95, 4.0)
    assert best_threshold(rows, silent_cost=2) == (0.80, 2.0)
    # Không có trường sai: ngưỡng cao nhất không gắn cờ trường đúng nào.
    assert best_threshold([r for r in rows if r["correct"]], silent_cost=50) == (0.80, 0.0)


def test_generate_bench_fonts_and_out_of_period_dates(tmp_path):
    import json

    fonts = [f for f in ("arial", "times") if f in R.available_fonts()]
    if len(fonts) < 2:
        pytest.skip("máy không có đủ phông Arial và Times New Roman")
    stats = R.generate_bench(tmp_path, n_per_layout=3, n_dev=0, layouts=("A",), seed=7,
                             fonts=tuple(fonts), out_of_period_rate=0.5)
    assert stats["docs"] == 12
    gts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(tmp_path.glob("*.json"))]
    assert {g["font"] for g in gts} == set(fonts)
    assert all(g["doc_id"].endswith("-times") == (g["font"] == "times") for g in gts)
    assert all(g["period"] == ["2026-01-01", "2026-12-31"] for g in gts)
    for g in gts:
        key = "invoice_date" if g["doc_type"] == "invoice" else "delivery_date"
        assert g["in_period"] == ("2026-01-01" <= g["fields"][key]["value"] <= "2026-12-31")
    assert {g["in_period"] for g in gts} == {True, False}


def test_code_split_by_space_is_joined_and_flagged():
    from revenue_audit.docai.ocr import REASON_SPLIT_CODE, extract_from_lines

    # Dòng thật của Tesseract trên phông Times New Roman: "1106" bị đọc thành "1 106".
    lines = _delivery_lines("27/12/2026")
    lines[1] = _line("Số biên bản: BBGN-2026-1 106 Ngày giao hàng: 27/12/2026")
    f = extract_from_lines(lines, MASTER)["fields"]
    assert f["delivery_id"]["value"] == "BBGN-2026-1106"
    assert f["delivery_id"]["needs_review"] and f["delivery_id"]["reason"] == REASON_SPLIT_CODE
    assert f["delivery_date"]["value"] == "2026-12-27"

    inv = [_line("Mã hóa đơn: HD-2026-01 106 Ngày hóa đơn: 16/02/2026"),
           _line("Đơn vị mua hàng: Công ty Cổ phần Đầu tư Minh Phát"),
           _line("Tiền hàng trước thuế: 100.000.000 VNĐ"),
           _line("Tiền thuế GTGT (8%): 8.000.000 VNĐ")]
    f = extract_from_lines(inv, MASTER)["fields"]
    assert f["invoice_no"]["value"] == "HD-2026-01106" and f["invoice_no"]["needs_review"]
    # Mã không bị tách thì không có cờ này.
    assert not extract_from_lines(_delivery_lines("05/03/2026"), MASTER)["needs_review"]
