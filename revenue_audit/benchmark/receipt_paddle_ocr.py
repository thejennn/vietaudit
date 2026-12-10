"""OCR biên lai bằng PaddleOCR (PP-OCRv5, lang='vi' -> mô hình latin_PP-OCRv5_mobile_rec).

Chạy trong venv RIÊNG có paddlepaddle và paddleocr (không dùng venv revenue-audit):
    C:/Users/NhatBang/.venvs/paddle-test/Scripts/python.exe -m revenue_audit.benchmark.receipt_paddle_ocr \
        --sample data/processed/receipt_ocr/paddle_sample.json \
        --out data/processed/receipt_ocr/paddle_texts.json

Đầu vào: danh sách {dataset, image_id, path} (tạo từ venv chính, xem receipt_ablation). Đầu ra: văn bản
theo từng ảnh, cùng khóa "dataset/image_id", để chấm bằng receipts.line_hits trong venv chính.

enable_mkldnn=False: bản paddlepaddle 3.3.1 trên Windows lỗi "ConvertPirAttribute2RuntimeAttribute"
khi bật oneDNN.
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


def ocr_texts(ocr, path: str) -> list[str]:
    res = ocr.predict(path)
    return list(res[0].get("rec_texts", [])) if res else []


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="PaddleOCR (vi) trên mẫu biên lai.")
    p.add_argument("--sample", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    items = json.loads(Path(args.sample).read_text(encoding="utf-8"))
    ocr = build_ocr()
    out, t0 = {}, time.time()
    for i, it in enumerate(items, 1):
        key = f"{it['dataset']}/{it['image_id']}"
        out[key] = ocr_texts(ocr, it["path"])
        print(f"{i}/{len(items)} {key} lines={len(out[key])} ({time.time() - t0:.0f}s)", flush=True)
        Path(args.out).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
