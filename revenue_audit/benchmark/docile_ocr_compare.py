"""So sánh Tesseract và PaddleOCR trên N tài liệu val của DocILE (thước đo gián tiếp).

Thước đo: một trường nhãn được coi là đọc đúng nếu mọi token của giá trị nhãn (text) đều xuất
hiện trong văn bản OCR của trang đó. Đây là đo chất lượng OCR, không phải chấm trích xuất trường.

Các lệnh (chạy từ thư mục gốc repo):
    python -m revenue_audit.benchmark.docile_ocr_compare render          # venv revenue-audit
    python -m revenue_audit.benchmark.docile_ocr_compare tesseract       # venv revenue-audit
    python -m revenue_audit.benchmark.docile_ocr_compare paddle          # venv paddle-test
    python -m revenue_audit.benchmark.docile_ocr_compare score           # venv revenue-audit
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("C:/Users/NhatBang/datasets/docile")
PAGES = Path("C:/Users/NhatBang/datasets/docile_pages")
OUT = Path("C:/Users/NhatBang/datasets/docile_compare")
N_DOCS = 100


def selected_docs() -> list[str]:
    ids = json.loads((ROOT / "val.json").read_text(encoding="utf-8"))
    return ids[:N_DOCS]


def page_count(doc_id: str) -> int:
    a = json.loads((ROOT / "annotations" / f"{doc_id}.json").read_text(encoding="utf-8"))
    return int(a["metadata"].get("page_count", 1))


def page_png(doc_id: str, page: int) -> Path:
    return PAGES / f"{doc_id}_p{page}.png"


def cmd_render() -> None:
    import fitz  # PyMuPDF
    PAGES.mkdir(parents=True, exist_ok=True)
    n = 0
    for doc_id in selected_docs():
        pdf = fitz.open(ROOT / "pdfs" / f"{doc_id}.pdf")
        for p in range(min(page_count(doc_id), len(pdf))):
            out = page_png(doc_id, p)
            if not out.exists():
                pdf[p].get_pixmap(dpi=200).save(out)
            n += 1
        pdf.close()
    print(f"render: {n} trang", flush=True)


def _save(name: str, data: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def cmd_tesseract() -> None:
    from revenue_audit.docai.ocr import ocr_lines
    res: dict = {}
    for doc_id in selected_docs():
        for p in range(page_count(doc_id)):
            lines = ocr_lines(page_png(doc_id, p), preprocess=True, profile=None)
            res.setdefault(doc_id, {})[str(p)] = [line[0] for line in lines]
    _save("tesseract.json", res)
    print(f"tesseract: {len(res)} tài liệu", flush=True)


PADDLE_LOG = OUT / "paddle.jsonl"


def _read_paddle() -> dict:
    """Kết quả PaddleOCR đã ghi từng trang: {doc_id: {page: [dòng]}}. Dòng ghi dở bị bỏ qua."""
    res: dict = {}
    if PADDLE_LOG.exists():
        for line in PADDLE_LOG.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            res.setdefault(rec["doc_id"], {})[rec["page"]] = rec["texts"]
    return res


def cmd_paddle() -> None:
    from paddleocr import PaddleOCR
    OUT.mkdir(parents=True, exist_ok=True)
    have = _read_paddle()
    todo = [(d, p) for d in selected_docs() for p in range(page_count(d))
            if str(p) not in have.get(d, {})]
    print(f"còn {len(todo)} trang", flush=True)
    if not todo:
        return
    ocr = PaddleOCR(lang="vi", use_doc_orientation_classify=False, use_doc_unwarping=False,
                    use_textline_orientation=False, enable_mkldnn=False)
    if PADDLE_LOG.exists() and PADDLE_LOG.stat().st_size:
        with PADDLE_LOG.open("rb+") as g:  # lần chạy trước bị ngắt giữa dòng: xuống dòng trước
            g.seek(-1, 2)
            if g.read(1) != b"\n":
                g.write(b"\n")
    with PADDLE_LOG.open("a", encoding="utf-8") as f:
        for i, (doc_id, p) in enumerate(todo, 1):
            out = ocr.predict(str(page_png(doc_id, p)))
            r = out[0] if out else {}
            rec = {"doc_id": doc_id, "page": str(p), "texts": list(r.get("rec_texts", []))}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(todo)} {doc_id} trang {p}", flush=True)
    print(f"paddle: xong {len(_read_paddle())} tài liệu", flush=True)


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def cmd_score() -> None:
    engines = {"tesseract (vie)": json.loads((OUT / "tesseract.json").read_text(encoding="utf-8")),
               "tesseract (eng)": json.loads((OUT / "tesseract_eng.json").read_text(encoding="utf-8")),
               "paddle (vi)": _read_paddle()}

    fields = []
    for doc_id in selected_docs():
        a = json.loads((ROOT / "annotations" / f"{doc_id}.json").read_text(encoding="utf-8"))
        for f in a["field_extractions"] + a["line_item_extractions"]:
            tokens = _tokens(str(f.get("text", "")))
            if tokens:
                fields.append((doc_id, str(f["page"]), f["fieldtype"], tokens))

    print(f"tài liệu: {len(selected_docs())}, trường có nội dung: {len(fields)}")
    for name, ocr in engines.items():
        page_tokens: dict = {}
        found = 0
        tok_total = tok_hit = 0
        by_type: dict = defaultdict(lambda: [0, 0])
        for doc_id, page, ftype, tokens in fields:
            key = (doc_id, page)
            if key not in page_tokens:
                texts = ocr.get(doc_id, {}).get(page, [])
                page_tokens[key] = {t for line in texts for t in _tokens(line)}
            have = page_tokens[key]
            hits = sum(t in have for t in tokens)
            tok_total += len(tokens)
            tok_hit += hits
            ok = hits == len(tokens)
            found += ok
            by_type[ftype][0] += ok
            by_type[ftype][1] += 1
        print(f"\n== {name}")
        print(f"  trường đọc đúng đủ token: {found}/{len(fields)} = {found / len(fields):.3f}")
        print(f"  token nhận được: {tok_hit}/{tok_total} = {tok_hit / tok_total:.3f}")
        for ftype, (ok, n) in sorted(by_type.items(), key=lambda kv: -kv[1][1])[:8]:
            print(f"    {ftype:32s} n={n:<4} đúng={ok / n:.3f}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="So sánh OCR trên DocILE.")
    p.add_argument("command", choices=["render", "tesseract", "paddle", "score"])
    args = p.parse_args(argv)
    {"render": cmd_render, "tesseract": cmd_tesseract,
     "paddle": cmd_paddle, "score": cmd_score}[args.command]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
