"""Biên lai tiếng Việt thật (MC-OCR 2021 và UIT-MLReceipts) làm bộ đo cho bước đọc chữ (OCR).

Bộ này KHÔNG phải hóa đơn GTGT: chỉ dùng để đo Tesseract (docai/ocr.py::ocr_lines) trên ảnh thật
có nhãn. Không dùng để kết luận về trích trường hóa đơn.

Hai bộ có mức nhãn khác nhau, nên hai cách chấm khác nhau:
- MC-OCR (kie_data/*.tsv): mỗi dòng là một hộp có tọa độ, nội dung và nhãn KIE. Nhãn đầy đủ cho
  từng ảnh (SELLER, ADDRESS, TIMESTAMP, TOTAL_COST, OTHER), nên đo được độ phủ theo từng nhãn.
- UIT-MLReceipts (COCO json): chỉ split train có nội dung thật; val/test toàn ký tự "a" giữ chỗ,
  nên chỉ dùng split train và bỏ qua chú thích không có nội dung.

Chỉ số:
- line recall: tỷ lệ dòng nhãn xuất hiện (partial ratio ≥ MATCH_THRESHOLD) trong văn bản OCR.
  Bản đầu so từng dòng và cho kết quả ~12%; chẩn đoán cho thấy đó là lỗi của cách chấm (xem
  line_hits), không phải lỗi đọc của OCR.
  Chỉ số này không bị phạt khi nhãn chỉ phủ một phần ảnh (UIT train chỉ có ~25% chú thích có text).
- CER (chỉ MC-OCR, nhãn đầy đủ): khoảng cách Levenshtein ký tự (bỏ khoảng trắng) giữa chuỗi nhãn
  và chuỗi OCR, chia cho độ dài chuỗi nhãn.
"""

from __future__ import annotations

import json
from pathlib import Path

from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

MATCH_THRESHOLD = 0.85
PLACEHOLDER_TEXTS = {"", "a"}
MCOCR_LABELS = ("SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST", "OTHER")


def parse_mcocr_tsv(path: Path) -> list[tuple[str, str]]:
    """Trả về [(nhãn, nội dung)] theo thứ tự trong file. Nội dung có thể chứa dấu phẩy."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split(",")
        if len(parts) < 10:  # 1 chỉ số + 8 tọa độ + nội dung (>=0 cột) + nhãn
            continue
        label = parts[-1].strip()
        text = ",".join(parts[9:-1]).strip()
        out.append((label, text))
    return out


def load_mcocr(root: Path, image_dir: str = "train_images/train_images",
               kie_dir: str = "kie_data/kie_data/boxes_and_transcripts") -> list[dict]:
    """Ghép ảnh gốc với nhãn KIE cùng tên. Bỏ ảnh không có nhãn và ảnh không có dòng nào."""
    root = Path(root)
    records = []
    for tsv in sorted((root / kie_dir).glob("*.tsv")):
        img = root / image_dir / (tsv.stem + ".jpg")
        if not img.exists():
            continue
        lines = [(lab, txt) for lab, txt in parse_mcocr_tsv(tsv) if txt]
        if not lines:
            continue
        records.append({"dataset": "mcocr", "image_id": tsv.stem, "image_path": img,
                        "gt_lines": lines, "complete": True})
    return records


def load_uit(root: Path, split: str = "train") -> list[dict]:
    """Chú thích có nội dung thật của UIT-MLReceipts. Nhãn chỉ phủ một phần ảnh (complete=False)."""
    root = Path(root)
    data = json.loads((root / "UIT-MLReceipts" / f"{split}.json").read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in data["categories"]}
    files = {im["id"]: im["file_name"] for im in data["images"]}
    by_img: dict[int, list] = {}
    for a in data["annotations"]:
        text = (a.get("text") or "").strip()
        if text in PLACEHOLDER_TEXTS:
            continue
        by_img.setdefault(a["image_id"], []).append((cats[a["category_id"]], text))
    records = []
    for img_id, lines in sorted(by_img.items()):
        img = root / "UIT-MLReceipts" / split / files[img_id]
        if not img.exists():
            continue
        records.append({"dataset": f"uit_{split}", "image_id": files[img_id], "image_path": img,
                        "gt_lines": lines, "complete": False})
    return records


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def line_hits(gt_texts: list[str], ocr_texts: list[str], threshold: float = MATCH_THRESHOLD) -> list[bool]:
    """Với mỗi dòng nhãn: nó có xuất hiện (gần đúng) trong văn bản OCR không.

    So với toàn bộ văn bản OCR (partial ratio), không so từng dòng riêng: Tesseract hay gộp hai
    nhãn vào một dòng (vd. "Tổng cộng :" và "Tiền khách trả:"), nên so từng dòng sẽ phạt oan.
    """
    joined = " ".join(_norm(t) for t in ocr_texts)
    return [fuzz.partial_ratio(_norm(g), joined) >= threshold * 100 for g in gt_texts]


def char_error(gt_texts: list[str], ocr_texts: list[str]) -> tuple[int, int]:
    """(số ký tự sai, số ký tự nhãn), bỏ khoảng trắng."""
    gt = "".join(gt_texts).replace(" ", "")
    ocr = "".join(ocr_texts).replace(" ", "")
    return Levenshtein.distance(gt, ocr), len(gt)


def score_record(record: dict, ocr_texts: list[str]) -> dict:
    """Chấm một ảnh. Trả về dòng kết quả (không gồm ảnh)."""
    gt_texts = [t for _, t in record["gt_lines"]]
    hits = line_hits(gt_texts, ocr_texts)
    row = {"dataset": record["dataset"], "image_id": record["image_id"],
           "n_gt_lines": len(gt_texts), "n_hit": sum(hits), "n_ocr_lines": len(ocr_texts),
           "complete": record["complete"]}
    for label in MCOCR_LABELS:
        idx = [i for i, (lab, _) in enumerate(record["gt_lines"]) if lab == label]
        row[f"n_{label.lower()}"] = len(idx)
        row[f"hit_{label.lower()}"] = sum(hits[i] for i in idx)
    if record["complete"]:
        errs, n_chars = char_error(gt_texts, ocr_texts)
        row["char_errors"], row["gt_chars"] = errs, n_chars
    return row


def summarize(rows: list[dict]) -> dict:
    """Tổng hợp theo bộ dữ liệu. Chỉ tính từ các dòng đã chấm."""
    import pandas as pd
    df = pd.DataFrame(rows)
    out = {}
    for name, g in df.groupby("dataset"):
        d = {"images": len(g), "gt_lines": int(g["n_gt_lines"].sum()),
             "line_recall": float(g["n_hit"].sum() / g["n_gt_lines"].sum())}
        for label in MCOCR_LABELS:
            n = int(g[f"n_{label.lower()}"].sum())
            if n:
                d[f"recall_{label.lower()}"] = float(g[f"hit_{label.lower()}"].sum() / n)
                d[f"n_{label.lower()}"] = n
        if "char_errors" in g and g["gt_chars"].notna().any():
            gc = g.dropna(subset=["gt_chars"])
            d["cer"] = float(gc["char_errors"].sum() / gc["gt_chars"].sum())
        out[name] = d
    return out
