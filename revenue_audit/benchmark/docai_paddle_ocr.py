"""OCR ảnh biến thể hóa đơn tổng hợp bằng PaddleOCR (PP-OCRv5, lang='vi') và ghi cache JSONL.

Chạy trong venv RIÊNG có paddleocr (C:/Users/NhatBang/.venvs/paddle-test). Ảnh xuất trước từ venv chính
(xem manifest.json). Định dạng bản ghi giống docai/evaluate.py::_ocr_task để chấm bằng:
    python -m revenue_audit.docai.evaluate --samples data/docai_bench_v2 --split test \
        --ocr-cache data/processed/docai_paddle/paddle_cache.jsonl --profile paddle --out ...

Lưu ý: PaddleOCR chỉ trả confidence theo dòng; mỗi từ của dòng nhận confidence của dòng đó
(xấp xỉ, khác Tesseract vốn có confidence theo từng từ). Script tiếp tục từ chỗ dừng nếu bị ngắt.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def build_ocr():
    from paddleocr import PaddleOCR
    return PaddleOCR(lang="vi", use_doc_orientation_classify=False, use_doc_unwarping=False,
                     use_textline_orientation=False, enable_mkldnn=False)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PaddleOCR cho ảnh biến thể hóa đơn.")
    p.add_argument("--manifest", default="data/processed/docai_paddle/manifest.json")
    p.add_argument("--cache", default="data/processed/docai_paddle/paddle_cache.jsonl")
    args = p.parse_args(argv)
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    cache = Path(args.cache)
    done = set()
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                done.add((rec["doc_id"], rec["level"]))
            except json.JSONDecodeError:
                continue  # dòng ghi dở khi lần chạy trước bị ngắt
    todo = [m for m in manifest if (m["doc_id"], m["level"]) not in done]
    print(f"còn {len(todo)}/{len(manifest)} ảnh", flush=True)
    if not todo:
        return 0
    ocr = build_ocr()
    t0 = time.time()
    with cache.open("a", encoding="utf-8") as f:
        for i, m in enumerate(todo, 1):
            t1 = time.time()
            res = ocr.predict(m["path"])
            r = res[0] if res else {}
            texts = list(r.get("rec_texts", []))
            scores = [float(s) for s in r.get("rec_scores", [])]
            lines = []
            for text, score in zip(texts, scores):
                words = text.split() or [text]
                lines.append([text, score, [score] * len(words)])
            # Thứ tự từ trên xuống, như ocr_lines (dựa trên tọa độ y của hộp).
            boxes = r.get("rec_boxes")
            if boxes is not None and len(boxes) == len(lines):
                order = sorted(range(len(lines)), key=lambda k: float(boxes[k][1]))
                lines = [lines[k] for k in order]
            rec = {"doc_id": m["doc_id"], "level": m["level"], "preprocess": True, "profile": "paddle",
                   "seconds": round(time.time() - t1, 2), "lines": lines}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(todo)} {m['doc_id']} {m['level']} lines={len(lines)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
