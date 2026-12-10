"""OCR và trích xuất trường cho hóa đơn / phiếu giao hàng tiếng Việt.

Engine: Tesseract 5 (lang=vie) qua pytesseract, PSM 6 (một khối văn bản).
Lý do: PaddleOCR không tải được model từ mạng (xem báo cáo); docTR không có bộ ký tự
tiếng Việt có thanh điệu sẵn. vie.traineddata có đủ dấu.
Cần: biến môi trường TESSDATA_PREFIX trỏ tới thư mục chứa vie.traineddata.
Ảnh được tiền xử lý trước khi OCR (xem prepare); ảnh phải là trọn một trang A4 dọc.

extract(image, customers=None) trả về dict:
    {"doc_type": "invoice" | "delivery",
     "fields": {field: {"value": chuẩn hóa | None, "raw": str | None,
                        "conf": float | None, "needs_review": bool, "reason": str}},
     "needs_review": bool,
     "lines": [(text, score), ...]}   # debug

Trích trường theo nhãn: mỗi trường có một danh sách nhãn (các cách ghi khác nhau giữa các bố
cục), thử lần lượt. confidence của trường = trung bình confidence các từ của chính giá trị.
Trường được gắn needs_review=True khi: confidence dưới ngưỡng của trường, không parse được,
không tìm thấy, lệch kiểm tra chéo thuế (thuế khác thuế suất ghi trên hóa đơn × tiền hàng; hóa
đơn không ghi thuế suất thì thử 8% và 10%), tên khách hàng không khớp nguyên văn danh mục khách
hàng (khi có truyền danh mục), ngày nằm ngoài kỳ kiểm toán hoặc mã chứng từ chứa năm sau kỳ (khi
có truyền kỳ), hoặc hai lần đọc cho kết quả khác nhau (khi cấu hình đọc hai lần).

Cấu hình tiền xử lý ("profile") và ngưỡng confidence theo trường nằm trong docai/config.json, do
docai/calibrate.py chọn trên phần dev. extract(image, config=load_config()) dùng cấu hình đó;
extract(image) không truyền config giữ hành vi gốc (một lần đọc, ngưỡng CONF_THRESHOLD).
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from rapidfuzz.distance import Levenshtein

from .normalize import normalize_amount, normalize_code, normalize_date, normalize_text

CONF_THRESHOLD = 0.90
TESSERACT_LANG = "vie"
# Độ rộng ảnh đưa vào Tesseract: trang A4 ở 375 dpi. Ở 250 dpi, Tesseract hay đọc "2026" thành
# "2028" với chữ thường cỡ 10pt; phóng 1,5 lần thì hết, phóng 2 lần lại sai (đo trên phần dev).
OCR_WIDTH = 3100
_TESSERACT_DEFAULT = Path("C:/Program Files/Tesseract-OCR/tesseract.exe")
VAT_RATES = (0.08, 0.10)
# Tên đọc được chỉ lệch một tên trong danh mục ở mức lỗi đọc ký tự thì lấy tên trong danh mục,
# nhưng vẫn gắn cờ để người dùng xác nhận (xem match_customer).
CUSTOMER_MAX_EDIT_RATE = 0.06
CUSTOMER_EDIT_MARGIN = 2

REASON_LOW_CONF = "confidence thấp"
REASON_DISAGREE = "hai lần đọc cho kết quả khác nhau"
REASON_SINGLE_READ = "chỉ một trong hai lần đọc tìm thấy giá trị"
REASON_OUT_OF_PERIOD = "ngày nằm ngoài kỳ kiểm toán"
REASON_FUTURE_YEAR = "mã chứng từ chứa năm sau kỳ kiểm toán"
REASON_SPLIT_CODE = "mã bị tách bởi khoảng trắng, đã nối lại"
_SPLIT_TAIL_RX = re.compile(r"\s(\d+)(?=\s|$)")
# Cấu hình học trên phần dev bởi docai/calibrate.py: cấu hình đọc lần 1, lần 2 và ngưỡng
# confidence theo trường. Không có file thì đọc một lần với CONF_THRESHOLD cho mọi trường.
CONFIG_PATH = Path(__file__).with_name("config.json")
DATE_FIELDS = ("invoice_date", "delivery_date")
CODE_FIELDS = ("invoice_no", "delivery_id", "order_ref")
_YEAR_TOKEN_RX = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")

INVOICE_FIELDS = ["invoice_no", "invoice_date", "customer_name", "amount_vnd", "tax_vnd"]
DELIVERY_FIELDS = ["delivery_id", "delivery_date", "customer_name", "order_ref"]
ALL_FIELDS = list(dict.fromkeys(INVOICE_FIELDS + DELIVERY_FIELDS))

# Nhãn và mẫu giá trị đều viết KHÔNG DẤU và được khớp trên bản bỏ dấu của dòng (_fold), vì
# Tesseract hay đọc sai dấu của nhãn ("Số phiều", "Cộng tiên hàng", "PHIÉU GIAO") dù đọc đúng
# giá trị. Dấu cách trong nhãn khớp với 0 hoặc nhiều khoảng trắng ("Mãhàng").
_DATE_PAT = r"(\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*\d{4})"
_LONG_DATE_RX = re.compile(r"ngay\s+(\d{1,2})\s+thang\s+(\d{1,2})\s+nam\s+(\d{4})", re.IGNORECASE)
_SEP = r"\s*[:;.]?\s*"  # dấu ":" sau nhãn có thể bị đọc thành ";" hoặc "."
_MONEY_PAT = r"(\d[\d.,\s]*\d)\s*(?:vnd|d)?[\s.,;:]*$"
_CODE_PAT = r"([A-Z0-9][A-Z0-9\-/]*\d)"
# Mã đơn hàng: 1-4 chữ cái rồi các nhóm chữ số nối bằng "-", "/" hoặc khoảng trắng (OCR hay chèn
# khoảng trắng quanh dấu gạch), ví dụ DH-2026-1234, SO050564.
_ORDER_PAT = r"([A-Z]{1,4}[-\s/]?\d(?:[\d\-/]|\s(?=[\d\-/]))*\d)"

# Nhãn của từng trường, thử theo thứ tự. Nhãn "Số:" trần đứng cuối vì dễ nhầm nhất.
_INVOICE_NO_LABELS = ["so hoa don", "ma hoa don", r"(?:^|(?<=\s))so\s*[:;]"]
_INVOICE_DATE_LABELS = ["ngay lap", "ngay hoa don"]
_AMOUNT_LABELS = ["cong tien hang", "tien hang truoc thue"]
# "Thuế" + một từ 3-5 ký tự (GTGT, hay bị đọc thành OTGT / GTOT), trừ "Thuế suất"; nhờ bắt buộc
# có từ này mà "Mã số thuế: 0312345678" không bị nhận là tiền thuế.
_TAX_LABELS = [r"thue\s*(?!suat)[a-z0-9]{3,5}\s*(?:\(\d+%\))?"]
_INVOICE_NAME_LABEL = "ten khach hang|don vi mua hang|ten don vi|khach hang"
_DELIVERY_ID_LABELS = ["so phieu", "so bien ban"]
_DELIVERY_DATE_LABELS = [r"ngay giao(?:\s*hang)?"]
_DELIVERY_NAME_LABEL = "khach hang nhan|ben nhan"
_ORDER_LABELS = ["tham chieu", "dat hang so"]
_VAT_RATE_RX = re.compile(r"thue[^%\n]{0,40}?(\d{1,2})\s*%", re.IGNORECASE)
# Phân loại chứng từ bằng cách đếm dấu hiệu của từng loại, để một tiêu đề đọc hỏng không đủ
# làm phân loại sai.
_DELIVERY_CUES = ["phieu giao", "so phieu", "bien ban giao", "so bien ban", "ngay giao",
                  "khach hang nhan", "ben nhan", "thu kho", "nguoi giao hang"]
_INVOICE_CUES = ["hoa don", "thue", "tien hang", "thanh toan", "don gia", "thanh tien"]

Line = tuple  # (text, line_score, [word_conf, ...])


def _fold(text: str) -> str:
    """Bỏ dấu từng ký tự và giữ nguyên độ dài, để vị trí khớp trên bản bỏ dấu dùng được trên bản gốc."""
    out = []
    for ch in text:
        base = unicodedata.normalize("NFD", ch)[0]
        out.append({"đ": "d", "Đ": "D"}.get(base, base))
    return "".join(out)


def _label_rx(label: str) -> str:
    return "(?:" + label.replace(" ", r"\s*") + ")"


def _count_cues(folded: str, cues: list[str]) -> int:
    return sum(bool(re.search(_label_rx(c), folded, re.IGNORECASE)) for c in cues)


def _tesseract():
    import pytesseract  # import muộn: module vẫn import được khi chưa cài

    if shutil.which("tesseract") is None and _TESSERACT_DEFAULT.exists():
        pytesseract.pytesseract.tesseract_cmd = str(_TESSERACT_DEFAULT)
    # Dự án để vie.traineddata trong <môi trường Python>/tessdata; dùng nó khi chưa đặt biến.
    local = Path(sys.prefix) / "tessdata"
    if "TESSDATA_PREFIX" not in os.environ and (local / f"{TESSERACT_LANG}.traineddata").exists():
        os.environ["TESSDATA_PREFIX"] = str(local)
    return pytesseract


_PROFILE_RX = re.compile(r"^w(\d+)(?:b(\d+(?:\.\d+)?))?$")


def parse_profile(profile: str | None) -> dict:
    """Cấu hình tiền xử lý viết gọn: "w3100" = bề rộng 3.100 px; "w2480b0.8" thêm làm mờ Gaussian
    bán kính 0,8 px sau khi co giãn. None hoặc "base" là cấu hình mặc định (OCR_WIDTH, không mờ).
    """
    if profile in (None, "", "base"):
        return {"width": OCR_WIDTH, "blur": 0.0}
    m = _PROFILE_RX.match(profile)
    if not m:
        raise ValueError(f"profile OCR không hợp lệ: {profile!r} (dạng w<bề rộng>[b<bán kính mờ>])")
    return {"width": int(m.group(1)), "blur": float(m.group(2) or 0.0)}


def prepare(image: Image.Image, width: int = OCR_WIDTH, blur: float = 0.0) -> Image.Image:
    """Tiền xử lý trước OCR: lấy kênh đỏ, đưa về độ rộng `width` rồi chia cho nền ước lượng.

    Trên kênh đỏ, mực dấu đỏ gần sáng bằng giấy nên con dấu đè lên chữ mờ đi, còn chữ đen vẫn
    tối. Ảnh được coi là trọn một trang A4 dọc và được co giãn về `width`. Nền ước lượng bằng
    cách thu nhỏ ảnh 8 lần, lọc cực đại (xóa nét chữ) rồi làm mờ; chia cho nền khử ánh sáng
    không đều của ảnh chụp. `blur` > 0 làm mờ nhẹ ảnh sau khi co giãn.
    """
    red = image.convert("RGB").getchannel("R")
    w, h = red.size
    if w != width:
        red = red.resize((width, round(h * width / w)), Image.LANCZOS)
        w, h = red.size
    if blur:
        red = red.filter(ImageFilter.GaussianBlur(blur))
    small = red.resize((max(1, w // 8), max(1, h // 8)), Image.BILINEAR)
    bg = small.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(6))
    bg = np.asarray(bg.resize((w, h), Image.BILINEAR), dtype=np.float32)
    norm = np.asarray(red, dtype=np.float32) / np.maximum(bg, 1.0) * 255.0
    return Image.fromarray(np.clip(norm, 0, 255).astype(np.uint8))


def ocr_lines(image, preprocess: bool = True, profile: str | None = None, psm: int = 6) -> list[Line]:
    """Chạy Tesseract; trả về các dòng (text, score, word_confs) theo thứ tự từ trên xuống.

    Từ có conf = -1 (khoảng trống của Tesseract) bị bỏ. Confidence đơn vị 0-1.
    `profile`: cấu hình tiền xử lý (xem parse_profile); bỏ qua khi preprocess=False.
    `psm`: chế độ phân đoạn trang Tesseract. Mặc định 6 (trang hóa đơn; cấu hình production đã
    hiệu chỉnh với 6). Biên lai dùng 4 (benchmark/receipt_ablation.py).
    """
    pt = _tesseract()
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    image = prepare(image, **parse_profile(profile)) if preprocess else image.convert("RGB")
    data = pt.image_to_data(
        image, lang=TESSERACT_LANG, config=f"--psm {psm}",
        output_type=pt.Output.DICT,
    )
    groups: dict[tuple, dict] = {}
    for i, word in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if not word.strip() or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        g = groups.setdefault(key, {"words": [], "confs": [], "top": data["top"][i]})
        g["words"].append(word)
        g["confs"].append(conf / 100.0)
    lines = []
    for g in sorted(groups.values(), key=lambda g: g["top"]):
        score = sum(g["confs"]) / len(g["confs"])
        lines.append((" ".join(g["words"]), score, g["confs"]))
    return lines


def _span_conf(text: str, confs: list[float], start: int, end: int):
    """Trung bình confidence của các từ nằm trong đoạn [start, end) của dòng.

    Dòng là các từ nối bằng một dấu cách, nên vị trí ký tự suy ra được từ nào.
    """
    picked, pos = [], 0
    for word, conf in zip(text.split(" "), confs):
        w_start, w_end = pos, pos + len(word)
        if w_end > start and w_start < end:
            picked.append(conf)
        pos = w_end + 1
    return sum(picked) / len(picked) if picked else None


def _search(lines: list[Line], labels, value_pat: str):
    """Tìm dòng chứa một trong các nhãn rồi lấy giá trị theo value_pat sau nhãn.

    Thử từng nhãn theo thứ tự; trả về (raw, conf) của lần khớp đầu tiên, (None, None) nếu không có.
    """
    if isinstance(labels, str):
        labels = [labels]
    for label in labels:
        rx = re.compile(_label_rx(label) + _SEP + value_pat, re.IGNORECASE)
        for text, _, confs in lines:
            m = rx.search(_fold(text))
            if m:
                raw = text[m.start(1):m.end(1)].strip()
                return raw, _span_conf(text, confs, m.start(1), m.end(1))
    return None, None


def _long_date(lines: list[Line]):
    """Ngày ghi dạng 'Ngày 05 tháng 03 năm 2026'. Trả về (dd/mm/yyyy, conf)."""
    for text, _, confs in lines:
        m = _LONG_DATE_RX.search(_fold(text))
        if m:
            raw = f"{m.group(1)}/{m.group(2)}/{m.group(3)}"
            return raw, _span_conf(text, confs, m.start(1), m.end(3))
    return None, None


def _name(lines: list[Line], label: str):
    """Tên khách hàng: phần còn lại của dòng sau nhãn, hoặc dòng kế tiếp nếu sau nhãn không có gì."""
    rx = re.compile(_label_rx(label) + _SEP + r"(.*)$", re.IGNORECASE)
    for i, (text, _, confs) in enumerate(lines):
        m = rx.search(_fold(text))
        if not m:
            continue
        rest = text[m.start(1):m.end(1)].strip()
        if len(rest) >= 3:
            return rest, _span_conf(text, confs, m.start(1), m.end(1))
        if i + 1 < len(lines):
            text2, score2, _ = lines[i + 1]
            return text2.strip(), score2
    return None, None


def _field(raw, conf, normalizer, missing_reason="không tìm thấy",
           threshold: float = CONF_THRESHOLD):
    """Đóng gói một trường: chuẩn hóa giá trị và gắn cờ needs_review."""
    if raw is None:
        return {"value": None, "raw": None, "conf": None, "needs_review": True,
                "reason": missing_reason}
    value = normalizer(raw)
    if value is None:
        return {"value": None, "raw": raw, "conf": conf, "needs_review": True,
                "reason": "không parse được"}
    if conf is None or conf < threshold:
        return {"value": value, "raw": raw, "conf": conf, "needs_review": True,
                "reason": REASON_LOW_CONF}
    return {"value": value, "raw": raw, "conf": conf, "needs_review": False, "reason": "ok"}


def _search_field(lines, labels, value_pat, normalizer, threshold: float = CONF_THRESHOLD):
    raw, conf = _search(lines, labels, value_pat)
    return _field(raw, conf, normalizer, threshold=threshold)


def _search_code_field(lines, labels, value_pat, threshold: float = CONF_THRESHOLD):
    """Như _search_field cho mã chứng từ, có xử lý mã bị OCR tách bởi khoảng trắng.

    Với một số phông (Times New Roman), Tesseract chèn khoảng trắng giữa hai chữ số 1 đứng liền
    nhau: "BBGN-2026-1106" thành "BBGN-2026-1 106". Khi ngay sau mã là một khoảng trắng rồi một
    nhóm chỉ gồm chữ số, nhóm đó được nối vào mã và trường bị gắn cờ để người xem xác nhận.
    """
    if isinstance(labels, str):
        labels = [labels]
    for label in labels:
        rx = re.compile(_label_rx(label) + _SEP + value_pat, re.IGNORECASE)
        for text, _, confs in lines:
            folded = _fold(text)
            m = rx.search(folded)
            if not m:
                continue
            end = m.end(1)
            tail = _SPLIT_TAIL_RX.match(folded, end)
            if tail:
                end = tail.end(1)
            field = _field(text[m.start(1):end].strip(),
                           _span_conf(text, confs, m.start(1), end), normalize_code,
                           threshold=threshold)
            if tail and field["value"] is not None:
                _flag(field, REASON_SPLIT_CODE)
            return field
    return _field(None, None, normalize_code)


def _skeleton(name: str) -> str:
    """Tên bỏ dấu, chỉ giữ chữ và số. Hai tên chỉ khác nhau ở dấu thì có cùng skeleton."""
    s = unicodedata.normalize("NFD", name.casefold().replace("đ", "d"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def match_customer(name: str | None, customers) -> tuple[str | None, str]:
    """So tên đã chuẩn hóa với danh mục khách hàng.

    Trả về (tên, trạng thái): "exact" nếu trùng nguyên văn; "corrected" nếu chỉ lệch một tên
    trong danh mục ở mức lỗi đọc ký tự (trả về tên trong danh mục); "unknown" nếu không khớp
    (giữ tên đọc được).

    Chỉ sửa khi tên đọc được có cùng số từ với tên trong danh mục, khoảng cách sửa trên dạng bỏ
    dấu không quá CUSTOMER_MAX_EDIT_RATE × độ dài, và tên gần thứ hai xa hơn ít nhất
    CUSTOMER_EDIT_MARGIN ký tự. Tên dài hơn hoặc ngắn hơn một từ ("... Minh Phát Hưng" so với
    "... Minh Phát") là khách hàng khác, không sửa.
    """
    if not name:
        return name, "unknown"
    master = [m for m in (normalize_text(c) for c in customers) if m]
    if name in master:
        return name, "exact"
    sk = _skeleton(name)
    n_words = len(sk.split())
    limit = max(1, round(CUSTOMER_MAX_EDIT_RATE * len(sk)))
    near = sorted(
        (Levenshtein.distance(sk, m_sk), m)
        for m, m_sk in ((m, _skeleton(m)) for m in master)
        if len(m_sk.split()) == n_words
    )
    if near and near[0][0] <= limit and (
            len(near) == 1 or near[1][0] - near[0][0] >= CUSTOMER_EDIT_MARGIN):
        return near[0][1], "corrected"
    return name, "unknown"


def _check_customer(field: dict, customers) -> None:
    """Đối chiếu trường tên khách hàng với danh mục; sửa theo danh mục hoặc gắn cờ."""
    if customers is None or field["value"] is None:
        return
    value, status = match_customer(field["value"], customers)
    field["master_match"] = status
    if status == "corrected":
        field.update(value=value, needs_review=True,
                     reason="tên đọc được lệch danh mục khách hàng, đã lấy tên gần nhất")
    elif status == "unknown":
        field.update(needs_review=True, reason="tên không khớp danh mục khách hàng")


def _check_tax(fields: dict, lines: list[Line]) -> None:
    """Kiểm tra chéo: thuế = thuế suất × tiền hàng (thuế suất ghi trên hóa đơn, hoặc 8% / 10%)."""
    amount, tax = fields["amount_vnd"]["value"], fields["tax_vnd"]["value"]
    if amount is None or tax is None:
        return
    rates = VAT_RATES
    m = _VAT_RATE_RX.search(_fold("\n".join(t for t, _, _ in lines)))
    if m:  # thuế suất in trên hóa đơn (bất kỳ mức nào) được ưu tiên hơn danh sách mặc định
        rates = (int(m.group(1)) / 100,)
    if all(abs(tax - amount * r) > 1 for r in rates):
        for key in ("amount_vnd", "tax_vnd"):
            fields[key]["needs_review"] = True
            fields[key]["reason"] = "lệch kiểm tra chéo thuế suất"


def _flag(field: dict, reason: str) -> None:
    field["needs_review"] = True
    field["reason"] = reason


def _period_bounds(period) -> tuple[str, str] | None:
    """Kỳ kiểm toán (ngày đầu, ngày cuối) về dạng ISO; None nếu không truyền hoặc không hợp lệ."""
    if not period:
        return None
    start, end = (normalize_date(p) for p in period)
    return (start, end) if start and end and start <= end else None


def _check_period(fields: dict, period) -> None:
    """Gắn cờ ngày nằm ngoài kỳ kiểm toán và mã chứng từ chứa năm sau kỳ.

    Ngày ngoài kỳ là điều kiểm toán viên cần nhìn trong mọi trường hợp: hoặc OCR đọc sai năm,
    hoặc chứng từ thuộc kỳ khác (thử nghiệm chia cắt niên độ). Ngày ISO so sánh được theo chuỗi.
    """
    bounds = _period_bounds(period)
    if bounds is None:
        return
    start, end = bounds
    for key in DATE_FIELDS:
        f = fields.get(key)
        if f and f["value"] is not None:
            f["in_period"] = start <= f["value"] <= end
            if not f["in_period"]:
                _flag(f, REASON_OUT_OF_PERIOD)
    end_year = int(end[:4])
    for key in CODE_FIELDS:
        f = fields.get(key)
        if f and f["value"] is not None and any(
                int(y) > end_year for y in _YEAR_TOKEN_RX.findall(f["value"])):
            _flag(f, REASON_FUTURE_YEAR)


def extract_from_lines(lines: list[Line], customers=None, period=None,
                       thresholds: dict | None = None) -> dict:
    """Trích trường từ các dòng OCR.

    `customers`: danh mục tên khách hàng để đối chiếu (tuỳ chọn). `period`: (ngày đầu, ngày cuối)
    của kỳ kiểm toán, để gắn cờ ngày ngoài kỳ (tuỳ chọn). `thresholds`: ngưỡng confidence theo
    trường; trường không có trong dict dùng CONF_THRESHOLD.
    """
    lines = [(unicodedata.normalize("NFC", t), s, c) for t, s, c in lines]
    full = _fold(" ".join(t for t, _, _ in lines))
    fields: dict[str, dict] = {}

    def thr(name: str) -> float:
        return float((thresholds or {}).get(name, CONF_THRESHOLD))

    if _count_cues(full, _DELIVERY_CUES) <= _count_cues(full, _INVOICE_CUES):
        doc_type = "invoice"
        fields["invoice_no"] = _search_code_field(lines, _INVOICE_NO_LABELS, _CODE_PAT,
                                                  thr("invoice_no"))
        raw, conf = _search(lines, _INVOICE_DATE_LABELS, _DATE_PAT)
        if raw is None:
            raw, conf = _long_date(lines)
        fields["invoice_date"] = _field(raw, conf, normalize_date, threshold=thr("invoice_date"))
        fields["customer_name"] = _field(*_name(lines, _INVOICE_NAME_LABEL), normalize_text,
                                         threshold=thr("customer_name"))
        fields["amount_vnd"] = _search_field(lines, _AMOUNT_LABELS, _MONEY_PAT, normalize_amount,
                                             thr("amount_vnd"))
        fields["tax_vnd"] = _search_field(lines, _TAX_LABELS, _MONEY_PAT, normalize_amount,
                                          thr("tax_vnd"))
        _check_tax(fields, lines)
    else:
        doc_type = "delivery"
        fields["delivery_id"] = _search_code_field(lines, _DELIVERY_ID_LABELS, _CODE_PAT,
                                                   thr("delivery_id"))
        fields["delivery_date"] = _search_field(lines, _DELIVERY_DATE_LABELS, _DATE_PAT,
                                                normalize_date, thr("delivery_date"))
        fields["customer_name"] = _field(*_name(lines, _DELIVERY_NAME_LABEL), normalize_text,
                                         threshold=thr("customer_name"))
        fields["order_ref"] = _search_field(lines, _ORDER_LABELS, _ORDER_PAT, normalize_code,
                                            thr("order_ref"))

    _check_customer(fields["customer_name"], customers)
    _check_period(fields, period)
    needs_review = any(f["needs_review"] for f in fields.values())
    return {"doc_type": doc_type, "fields": fields, "needs_review": needs_review,
            "lines": [(t, s) for t, s, _ in lines]}


def combine_reads(first: dict, second: dict, agree_thresholds: dict | None = None) -> dict:
    """Gộp kết quả trích trường của hai lần đọc cùng một ảnh ở hai cấu hình tiền xử lý.

    Lỗi đọc chữ số của Tesseract (6 thành 8) phụ thuộc cỡ chữ trên ảnh, nên hai độ phóng ít khi
    sai giống nhau. Với từng trường của lần đọc thứ nhất:
    - hai lần cho cùng giá trị: giữ giá trị; nếu trường không có cờ nào khác thì cờ confidence
      được xét lại theo `agree_thresholds` (ngưỡng riêng cho trường hợp hai lần đọc trùng nhau),
      dùng confidence cao hơn trong hai lần;
    - hai lần khác nhau: giữ giá trị lần một, gắn cờ, ghi giá trị lần hai vào "alt_value";
    - chỉ một lần tìm thấy: lấy giá trị đó và gắn cờ.
    Hai lần phân loại chứng từ khác nhau thì mọi trường bị gắn cờ.
    """
    same_type = first["doc_type"] == second["doc_type"]
    fields = {}
    for name, a in first["fields"].items():
        f = dict(a)
        b = second["fields"].get(name) if same_type else None
        b_value = b["value"] if b else None
        if not same_type:
            _flag(f, "hai lần đọc phân loại chứng từ khác nhau")
        elif a["value"] is not None and a["value"] == b_value:
            f["agree"] = True
            confs = [c for c in (a["conf"], b["conf"]) if c is not None]
            f["conf"] = max(confs) if confs else None
            if a["reason"] in ("ok", REASON_LOW_CONF):  # không có cờ nào khác ngoài confidence
                limit = float((agree_thresholds or {}).get(name, CONF_THRESHOLD))
                low = f["conf"] is None or f["conf"] < limit
                f["needs_review"], f["reason"] = low, (REASON_LOW_CONF if low else "ok")
        elif a["value"] is not None and b_value is not None:
            f["agree"], f["alt_value"] = False, b_value
            _flag(f, REASON_DISAGREE)
        elif a["value"] is None and b_value is not None:
            f = dict(b)
            f["agree"] = False
            _flag(f, REASON_SINGLE_READ)
        elif a["value"] is not None:
            f["agree"] = False
            _flag(f, REASON_SINGLE_READ)
        fields[name] = f
    return {"doc_type": first["doc_type"], "fields": fields,
            "needs_review": any(f["needs_review"] for f in fields.values()),
            "lines": first["lines"]}


def load_config(path: Path | None = None) -> dict:
    """Cấu hình đã hiệu chỉnh (xem docai/calibrate.py). Không có file thì trả về cấu hình mặc định:
    đọc một lần, CONF_THRESHOLD cho mọi trường."""
    import json

    path = Path(path) if path else CONFIG_PATH
    config = {"primary_profile": None, "secondary_profile": None,
              "thresholds": {}, "agree_thresholds": {}}
    if path.exists():
        config.update(json.loads(path.read_text(encoding="utf-8")))
    return config


def extract_with_config(lines_first: list[Line], lines_second: list[Line] | None, config: dict,
                        customers=None, period=None) -> dict:
    """Trích trường theo cấu hình: một lần đọc, hoặc hai lần đọc rồi gộp (combine_reads)."""
    first = extract_from_lines(lines_first, customers, period, config.get("thresholds"))
    if lines_second is None:
        return first
    second = extract_from_lines(lines_second, customers, period, config.get("thresholds"))
    return combine_reads(first, second, config.get("agree_thresholds"))


def extract(image, customers=None, preprocess: bool = True, period=None,
            config: dict | None = None) -> dict:
    """OCR một ảnh và trích trường. `config=None` giữ hành vi cũ (một lần đọc, ngưỡng mặc định);
    truyền `load_config()` để dùng cấu hình đã hiệu chỉnh (có thể đọc hai lần)."""
    if config is None:
        return extract_from_lines(ocr_lines(image, preprocess), customers, period)
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    first = ocr_lines(image, preprocess, config.get("primary_profile"))
    second = (ocr_lines(image, preprocess, config["secondary_profile"])
              if preprocess and config.get("secondary_profile") else None)
    return extract_with_config(first, second, config, customers, period)
