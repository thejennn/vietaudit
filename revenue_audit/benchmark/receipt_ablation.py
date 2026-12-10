"""Thử nghiệm so sánh cấu hình OCR trên biên lai thật (MC-OCR, UIT train), mỗi cấu hình đổi một yếu tố.

Cấu hình:
- base      : đường OCR hiện tại (ocr_lines, PSM 6, width 3100, không mờ)
- psm4      : như base nhưng PSM 4 (cột văn bản kích thước thay đổi)
- psm11     : như base nhưng PSM 11 (văn bản rời rạc)
- w1536     : như base nhưng co ảnh về rộng 1536 (biên lai gốc ~768 px)
- osd       : xoay ảnh theo Tesseract OSD trước khi OCR (PSM 6)
- crop_psm7 : OCR riêng từng hộp nhãn (cắt theo tọa độ TSV), PSM 7; chỉ MC-OCR.
              Đo nhận dạng khi vùng chữ đã biết, để tách lỗi phát hiện vùng khỏi lỗi nhận dạng.

Chấm: cấu hình toàn ảnh dùng receipts.line_hits (partial ratio); crop_psm7 so từng hộp với nhãn của
chính hộp đó (tỷ lệ tương đồng ≥ 85). Kết quả: data/processed/receipt_ocr/ablation.csv.
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

import pandas as pd
from PIL import Image
from rapidfuzz import fuzz

from revenue_audit.benchmark.receipt_eval import OUT, RAW, sample
from revenue_audit.docai import receipts
from revenue_audit.docai.ocr import TESSERACT_LANG, _tesseract, ocr_lines, prepare

CONFIGS = ["base", "psm4", "psm11", "w1536", "osd", "crop_psm7"]
BOX_MATCH = 85
KIE_DIR = RAW / "mcocr" / "kie_data" / "kie_data" / "boxes_and_transcripts"


def _lines_from_data(data: dict) -> list[str]:
    groups: dict[tuple, dict] = {}
    for i, word in enumerate(data["text"]):
        conf = float(data["conf"][i])
        if not word.strip() or conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        g = groups.setdefault(key, {"words": [], "top": data["top"][i]})
        g["words"].append(word)
    return [" ".join(g["words"]) for g in sorted(groups.values(), key=lambda g: g["top"])]


def ocr_psm(img: Image.Image, psm: int, width: int = 3100) -> list[str]:
    pt = _tesseract()
    data = pt.image_to_data(prepare(img, width=width), lang=TESSERACT_LANG,
                            config=f"--psm {psm}", output_type=pt.Output.DICT)
    return _lines_from_data(data)


def _osd_angle(img: Image.Image) -> int:
    pt = _tesseract()
    try:
        m = re.search(r"Rotate:\s*(\d+)", pt.image_to_osd(img))
        return int(m.group(1)) if m else 0
    except Exception:  # OSD cần đủ chữ; không đủ thì coi như không xoay
        return 0


def deskew(img: Image.Image) -> Image.Image:
    """Xoay theo OSD. Thử chiều còn lại nếu chiều đầu không đưa OSD về 0."""
    angle = _osd_angle(img)
    if angle == 0:
        return img
    for sign in (-1, 1):
        cand = img.rotate(sign * angle, expand=True)
        if _osd_angle(cand) == 0:
            return cand
    return img


def parse_boxes(path: Path) -> list[tuple[tuple[int, int, int, int], str]]:
    """Mỗi dòng TSV có nội dung -> (hộp bao [x0, y0, x1, y1], nội dung)."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split(",")
        if len(parts) < 10:
            continue
        text = ",".join(parts[9:-1]).strip()
        if not text:
            continue
        xs = [int(float(parts[i])) for i in range(1, 9, 2)]
        ys = [int(float(parts[i])) for i in range(2, 9, 2)]
        out.append(((min(xs), min(ys), max(xs), max(ys)), text))
    return out


def ocr_boxes(rec: dict) -> list[str]:
    """Một chuỗi OCR cho mỗi hộp TSV, theo đúng thứ tự hộp (chuỗi rỗng nếu hộp quá nhỏ)."""
    img = Image.open(rec["image_path"]).convert("RGB")
    texts = []
    for (x0, y0, x1, y1), _gt in parse_boxes(KIE_DIR / f"{rec['image_id']}.tsv"):
        crop = img.crop((max(0, x0 - 2), max(0, y0 - 2), x1 + 2, y1 + 2))
        if crop.width < 2 or crop.height < 2:
            texts.append("")
            continue
        crop = crop.resize((crop.width * 3, crop.height * 3), Image.LANCZOS)
        texts.append(" ".join(ocr_psm(crop, 7, width=crop.width)))
    return texts


def run_config(cfg: str, rec: dict) -> list[str]:
    path = rec["image_path"]
    if cfg == "base":
        return [t for t, _s, _c in ocr_lines(path, preprocess=True)]
    if cfg == "psm4":
        return ocr_psm(Image.open(path), 4)
    if cfg == "psm11":
        return ocr_psm(Image.open(path), 11)
    if cfg == "w1536":
        return ocr_psm(Image.open(path), 6, width=1536)
    if cfg == "osd":
        return ocr_psm(deskew(Image.open(path)), 6)
    raise ValueError(cfg)


def score_crop(rec: dict) -> dict:
    boxes = parse_boxes(KIE_DIR / f"{rec['image_id']}.tsv")
    texts = ocr_boxes(rec)
    flags = [bool(o) and fuzz.ratio(g.lower(), o.lower()) >= BOX_MATCH for (_, g), o in zip(boxes, texts)]
    long_idx = [i for i, (_, g) in enumerate(boxes) if len(g.replace(" ", "")) >= 6]
    return {"n_gt": len(boxes), "n_hit": sum(flags), "n_long": len(long_idx),
            "n_long_hit": sum(flags[i] for i in long_idx)}


def score_full(rec: dict, texts: list[str]) -> dict:
    gt = [t for _, t in rec["gt_lines"]]
    hits = receipts.line_hits(gt, texts)
    long_idx = [i for i, g in enumerate(gt) if len(g.replace(" ", "")) >= 6]
    return {"n_gt": len(gt), "n_hit": sum(hits), "n_long": len(long_idx),
            "n_long_hit": sum(hits[i] for i in long_idx)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Thử nghiệm cấu hình OCR trên biên lai thật.")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=20261114)
    p.add_argument("--configs", default=",".join(CONFIGS))
    args = p.parse_args(argv)
    mc = sample(receipts.load_mcocr(RAW / "mcocr"), args.n, args.seed)
    uit = sample(receipts.load_uit(RAW / "uit", "train"), args.n, args.seed)
    rows, t0 = [], time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    for cfg in args.configs.split(","):
        for rec in mc + uit:
            if cfg == "crop_psm7":
                if rec["dataset"] != "mcocr":
                    continue
                res = score_crop(rec)
            else:
                res = score_full(rec, run_config(cfg, rec))
            rows.append({"config": cfg, "dataset": rec["dataset"], "image_id": rec["image_id"], **res})
        print(f"[{cfg}] xong ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "ablation.csv", index=False, encoding="utf-8-sig")
    df = pd.DataFrame(rows)
    agg = df.groupby(["config", "dataset"])[["n_gt", "n_hit", "n_long", "n_long_hit"]].sum()
    agg["recall"] = agg["n_hit"] / agg["n_gt"]
    agg["long_recall"] = agg["n_long_hit"] / agg["n_long"]
    print(agg.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
