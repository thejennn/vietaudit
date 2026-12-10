"""Bộ nạp và bộ chấm biên lai (docai/receipts.py). Dữ liệu tổng hợp, dựng trong thư mục tạm."""

from __future__ import annotations

import json
from pathlib import Path

from revenue_audit.docai import receipts as r


def _tsv(path: Path, rows: list[str]) -> Path:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_parse_tsv_keeps_commas_in_text_and_label(tmp_path):
    f = _tsv(tmp_path / "a.tsv", [
        "1,307,1339,582,1330,583,1355,308,1364,,OTHER",
        "2,248,1241,479,1236,480,1260,249,1265,2,220,000,OTHER",
        "3,1,2,3,4,5,6,7,8,CÔNG TY TNHH, ABC,SELLER",
    ])
    out = r.parse_mcocr_tsv(f)
    assert out[0] == ("OTHER", "")
    assert out[1] == ("OTHER", "2,220,000")
    assert out[2] == ("SELLER", "CÔNG TY TNHH, ABC")


def test_load_mcocr_pairs_labels_with_raw_images(tmp_path):
    kie = tmp_path / "kie_data" / "kie_data" / "boxes_and_transcripts"
    kie.mkdir(parents=True)
    img_dir = tmp_path / "train_images" / "train_images"
    img_dir.mkdir(parents=True)
    _tsv(kie / "x1.tsv", ["1,0,0,1,0,1,1,0,1,Shop,SELLER", "2,0,0,1,0,1,1,0,1,,OTHER"])
    (img_dir / "x1.jpg").write_bytes(b"jpg")
    _tsv(kie / "x2.tsv", ["1,0,0,1,0,1,1,0,1,Shop,SELLER"])  # thiếu ảnh -> bỏ
    recs = r.load_mcocr(tmp_path)
    assert [x["image_id"] for x in recs] == ["x1"]
    assert recs[0]["gt_lines"] == [("SELLER", "Shop")]  # dòng rỗng bị bỏ
    assert recs[0]["complete"] is True


def test_load_uit_skips_placeholders_and_missing_images(tmp_path):
    split_dir = tmp_path / "UIT-MLReceipts" / "train"
    split_dir.mkdir(parents=True)
    (split_dir / "000001.jpg").write_bytes(b"jpg")
    coco = {
        "images": [{"id": 0, "file_name": "000001.jpg"}, {"id": 1, "file_name": "missing.jpg"}],
        "categories": [{"id": 15, "name": "SELLER"}, {"id": 18, "name": "TOTAL_COST"}],
        "annotations": [
            {"image_id": 0, "category_id": 15, "text": "KACHA TEA"},
            {"image_id": 0, "category_id": 18, "text": "a"},          # giữ chỗ -> bỏ
            {"image_id": 0, "category_id": 18, "text": "75000"},
            {"image_id": 1, "category_id": 15, "text": "ABC"},         # không có ảnh -> bỏ
        ],
    }
    (tmp_path / "UIT-MLReceipts" / "train.json").write_text(json.dumps(coco), encoding="utf-8")
    recs = r.load_uit(tmp_path, "train")
    assert len(recs) == 1
    assert recs[0]["gt_lines"] == [("SELLER", "KACHA TEA"), ("TOTAL_COST", "75000")]
    assert recs[0]["complete"] is False


def test_line_hits_tolerates_small_ocr_errors():
    hits = r.line_hits(["TỔNG CỘNG", "Cảm ơn quý khách"], ["Tông cộng", "xyz"])
    assert hits == [True, False]


def test_char_error_ignores_spaces():
    errs, n = r.char_error(["ab c"], ["abd"])
    assert (errs, n) == (1, 3)


def test_score_record_counts_by_label_and_cer_only_when_complete():
    rec = {"dataset": "mcocr", "image_id": "x", "complete": True,
           "gt_lines": [("SELLER", "Shop A"), ("TOTAL_COST", "75000")], "image_path": None}
    row = r.score_record(rec, ["Shop A", "7500OOO"])  # sai 3/7 ký tự: không khớp
    assert row["n_hit"] == 1
    assert row["hit_seller"] == 1 and row["hit_total_cost"] == 0
    assert "char_errors" in row
    partial = dict(rec, complete=False)
    assert "char_errors" not in r.score_record(partial, ["Shop A"])


def test_summarize_aggregates_recall_and_cer():
    rows = [
        {"dataset": "mcocr", "n_gt_lines": 2, "n_hit": 1, "n_seller": 1, "hit_seller": 1,
         "n_address": 0, "hit_address": 0, "n_timestamp": 0, "hit_timestamp": 0,
         "n_total_cost": 1, "hit_total_cost": 0, "n_other": 0, "hit_other": 0,
         "char_errors": 2, "gt_chars": 10, "complete": True},
        {"dataset": "mcocr", "n_gt_lines": 2, "n_hit": 2, "n_seller": 1, "hit_seller": 1,
         "n_address": 0, "hit_address": 0, "n_timestamp": 0, "hit_timestamp": 0,
         "n_total_cost": 1, "hit_total_cost": 1, "n_other": 0, "hit_other": 0,
         "char_errors": 0, "gt_chars": 10, "complete": True},
    ]
    s = r.summarize(rows)["mcocr"]
    assert s["images"] == 2
    assert s["line_recall"] == 0.75
    assert s["recall_total_cost"] == 0.5
    assert s["cer"] == 0.1
