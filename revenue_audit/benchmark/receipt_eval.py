"""Chạy OCR (Tesseract, docai/ocr.py::ocr_lines) trên mẫu biên lai thật có nhãn và chấm.

Chạy:
    set TESSDATA_PREFIX=C:/Users/NhatBang/.venvs/revenue-audit/tessdata
    C:/Users/NhatBang/.venvs/revenue-audit/Scripts/python.exe -m revenue_audit.benchmark.receipt_eval --n 60

Dữ liệu đọc từ data/raw/receipts/ (đã gitignore; xem docai/receipts.py về cấu trúc). Kết quả:
data/processed/receipt_ocr/rows.csv (từng ảnh) và summary.json (tổng hợp). Mẫu lấy ngẫu nhiên có seed
cố định nên chạy lại cho cùng ảnh. Mỗi ảnh mất khoảng 10 giây trên máy này, nên --n lớn sẽ lâu.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import pandas as pd

from revenue_audit.docai import receipts
from revenue_audit.docai.ocr import ocr_lines

RAW = Path("data/raw/receipts")
OUT = Path("data/processed/receipt_ocr")


RECEIPT_PSM = 4  # PSM 4 tốt hơn PSM 6 trên biên lai (docs/results/receipt_ocr.md, ablation)


def ocr_texts(path: Path) -> list[str]:
    return [text for text, _score, _confs in ocr_lines(path, preprocess=True, psm=RECEIPT_PSM)]


def sample(records: list[dict], n: int, seed: int) -> list[dict]:
    if len(records) <= n:
        return records
    rng = random.Random(seed)
    return rng.sample(records, n)


def run(n: int, seed: int) -> dict:
    mc = sample(receipts.load_mcocr(RAW / "mcocr"), n, seed)
    uit = sample(receipts.load_uit(RAW / "uit", "train"), n, seed)
    cache_path = OUT / f"ocr_texts_psm{RECEIPT_PSM}.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    rows, t0 = [], time.time()
    for rec in mc + uit:
        key = f"{rec['dataset']}/{rec['image_id']}"
        if key not in cache:
            cache[key] = ocr_texts(rec["image_path"])
            OUT.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
        texts = cache[key]
        rows.append(receipts.score_record(rec, texts))
        print(f"{len(rows):4d}/{len(mc) + len(uit)} {rec['dataset']} {rec['image_id']} "
              f"hit {rows[-1]['n_hit']}/{rows[-1]['n_gt_lines']} ({time.time() - t0:.0f}s)", flush=True)
    summary = receipts.summarize(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "rows.csv", index=False, encoding="utf-8-sig")
    (OUT / "summary.json").write_text(json.dumps({"n_per_dataset": n, "seed": seed, "summary": summary},
                                                 ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="OCR trên biên lai thật (MC-OCR, UIT-MLReceipts train).")
    p.add_argument("--n", type=int, default=60, help="số ảnh mỗi bộ")
    p.add_argument("--seed", type=int, default=20261114)
    args = p.parse_args(argv)
    summary = run(args.n, args.seed)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
