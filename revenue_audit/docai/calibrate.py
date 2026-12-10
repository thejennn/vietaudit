"""Hiệu chỉnh cấu hình OCR trên phần dev: cặp cấu hình đọc và ngưỡng confidence theo trường.

Vấn đề cần giải: ngưỡng confidence 0,90 dùng chung cho mọi trường gắn cờ quá nhiều trường đọc
đúng (mã đơn hàng bị gắn cờ 31,6% trong khi chỉ sai 2,7%), còn lỗi đọc 6 thành 8 thì Tesseract
lại báo confidence cao nên lọt cờ.

Cách làm, chỉ dùng phần dev:
1. Với mỗi cách đọc (một lần ở một cấu hình, hoặc hai lần ở hai cấu hình rồi gộp), lấy các bản
   ghi theo trường khi tắt hẳn cờ confidence (ngưỡng 0). Trường đã bị gắn cờ vì lý do khác (hai
   lần đọc lệch nhau, lệch kiểm tra thuế, tên không khớp danh mục) nằm ngoài việc chọn ngưỡng.
2. Với từng trường, chọn ngưỡng t làm nhỏ nhất
       chi phí = silent_cost × (số trường sai không bị gắn cờ) + (số trường bị gắn cờ),
   tức một trường sai lọt cờ được coi là đắt bằng `silent_cost` lượt xem lại. Trường bị gắn cờ
   tốn một lượt xem lại dù đọc đúng hay sai. Khi nhiều ngưỡng cho cùng chi phí, lấy ngưỡng cao
   nhất (thận trọng nhất).
3. Chọn cách đọc có tổng chi phí nhỏ nhất trên dev. Đọc hai lần tốn gấp đôi thời gian OCR, nên
   chỉ được chọn khi chi phí của nó thấp hơn cách đọc một lần tốt nhất.

Cấu hình ghi ra docai/config.json; ocr.load_config() đọc lại. Các dòng OCR của mọi cấu hình phải
có sẵn trong cache (chạy evaluate --split dev --profile <cấu hình> trước).

    python -m revenue_audit.docai.calibrate --samples data/docai_bench_v2 \
        --ocr-cache results/docai_bench_v2_ocr.jsonl --profiles base,w2480,w3720

Phần dev nên có nhiều phông chữ. Lần hiệu chỉnh đầu chỉ dùng phần dev một phông (Arial) đã chọn
cấu hình làm mờ sửa được Arial nhưng làm Times New Roman sai nhiều hơn; lỗi này chỉ lộ ra trên bộ
test nhiều phông (docs/results/ocr_bench_v3.md). Gộp nhiều bộ dev bằng dấu phẩy:

    python -m revenue_audit.docai.calibrate \
        --samples data/docai_bench_v2,data/docai_dev_fonts \
        --ocr-cache results/docai_bench_v2_ocr.jsonl,results/docai_dev_fonts_ocr.jsonl \
        --profiles base,w3100b2.0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import permutations
from pathlib import Path

from .evaluate import field_metrics, load_customers, load_ground_truth, read_cache, score
from .ocr import ALL_FIELDS, CONFIG_PATH

DEFAULT_SILENT_COST = 50.0
FLAG_ALL = 1.0001  # ngưỡng cao hơn mọi confidence: gắn cờ tất cả


def best_threshold(records: list[dict], silent_cost: float) -> tuple[float, float]:
    """Ngưỡng confidence có chi phí nhỏ nhất cho một nhóm bản ghi {"conf", "correct"}.

    Bản ghi bị gắn cờ khi conf < ngưỡng (conf None luôn bị gắn cờ). Trả về (ngưỡng, chi phí).
    Trong các ngưỡng cùng chi phí, trả về ngưỡng cao nhất.
    """
    confs = sorted({r["conf"] for r in records if r["conf"] is not None})
    best_t, best_cost = 0.0, None
    for t in [0.0, *confs, FLAG_ALL]:
        cost = 0.0
        for r in records:
            flagged = r["conf"] is None or r["conf"] < t
            if flagged:
                cost += 1.0
            elif not r["correct"]:
                cost += silent_cost
        if best_cost is None or cost <= best_cost:
            best_t, best_cost = t, cost
    return best_t, float(best_cost or 0.0)


def calibrate_thresholds(rows: list[dict], silent_cost: float) -> dict[str, float]:
    """Ngưỡng theo trường từ các bản ghi chấm với ngưỡng 0 (xem score).

    Chỉ các bản ghi chưa bị gắn cờ vì lý do khác mới tham gia: với chúng, cờ confidence là hàng
    rào duy nhất.
    """
    thresholds = {}
    for field in ALL_FIELDS:
        open_rows = [r for r in rows if r["field"] == field and not r["needs_review"]]
        if open_rows:
            thresholds[field] = round(best_threshold(open_rows, silent_cost)[0], 4)
    return thresholds


def _zero_config() -> dict:
    zero = dict.fromkeys(ALL_FIELDS, 0.0)
    return {"thresholds": zero, "agree_thresholds": dict(zero)}


def evaluate_option(gts, caches: dict, customers, primary: str, secondary: str | None,
                    silent_cost: float) -> dict:
    """Hiệu chỉnh ngưỡng cho một cách đọc và chấm lại trên chính phần dev."""
    second = caches[secondary] if secondary else None
    rows, _ = score(gts, caches[primary], customers, second, _zero_config())
    thresholds = calibrate_thresholds(rows, silent_cost)
    config = {
        "primary_profile": None if primary == "base" else primary,
        "secondary_profile": secondary,
        # Đọc hai lần: trường mà hai lần trùng nhau dùng agree_thresholds; ngưỡng của lần đọc đơn
        # đặt 0 vì trường hai lần lệch nhau đã bị gắn cờ sẵn.
        "thresholds": dict.fromkeys(thresholds, 0.0) if secondary else thresholds,
        "agree_thresholds": thresholds if secondary else {},
    }
    rows, docs = score(gts, caches[primary], customers, second, config)
    m = field_metrics(rows)
    flagged_correct = m["flagged"] - m["errors_flagged"]
    return {
        "config": config,
        "metrics": {
            "n": m["n"], "f1": m["f1"], "errors": m["errors"],
            "silent_errors": m["silent_errors"], "flagged": m["flagged"],
            "flagged_correct": flagged_correct,
            "docs_flagged": sum(d["needs_review"] for d in docs), "docs": len(docs),
            "cost": silent_cost * m["silent_errors"] + m["flagged"],
        },
    }


def calibrate(samples, cache_path, profiles: list[str],
              silent_cost: float = DEFAULT_SILENT_COST, no_customers: bool = False) -> dict:
    """`samples` và `cache_path`: một thư mục / file, hoặc danh sách (gộp phần dev của nhiều bộ,
    ví dụ bộ một phông và bộ nhiều phông, để ngưỡng không bị lệch theo một phông)."""
    sample_dirs = [Path(p) for p in (samples if isinstance(samples, (list, tuple)) else [samples])]
    cache_paths = [Path(p) for p in (cache_path if isinstance(cache_path, (list, tuple))
                                     else [cache_path])]
    gts = [g for d in sample_dirs for g in load_ground_truth(d, "dev")]
    if not gts:
        raise ValueError(f"{sample_dirs} không có chứng từ thuộc phần dev")
    if len({g["doc_id"] for g in gts}) < len(gts):
        raise ValueError("doc_id trùng nhau giữa các bộ dev được gộp")
    n_images = sum(len(g.get("levels") or g["variants"]) for g in gts)
    caches = {}
    for p in profiles:
        caches[p] = {}
        for path in cache_paths:
            caches[p].update(read_cache(path, True, None if p == "base" else p))
        have = sum((g["doc_id"], lvl) in caches[p] for g in gts
                   for lvl in (g.get("levels") or g["variants"]))
        if have < n_images:
            raise ValueError(f"cache thiếu {n_images - have}/{n_images} ảnh dev của cấu hình {p!r}; "
                             f"chạy evaluate --split dev --profile {p} trước")
    customers = None if no_customers else load_customers(sample_dirs[0])
    options = [(p, None) for p in profiles] + list(permutations(profiles, 2))
    results = []
    for primary, secondary in options:
        res = evaluate_option(gts, caches, customers, primary, secondary, silent_cost)
        results.append({"primary": primary, "secondary": secondary, **res})
    single = min((r for r in results if r["secondary"] is None), key=lambda r: r["metrics"]["cost"])
    dual = min((r for r in results if r["secondary"]), key=lambda r: r["metrics"]["cost"],
               default=None)
    chosen = dual if dual and dual["metrics"]["cost"] < single["metrics"]["cost"] else single
    return {"chosen": chosen, "options": results, "n_dev_docs": len(gts), "n_dev_images": n_images}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="data/docai_bench_v2",
                    help="thư mục bộ có phần dev; nhiều bộ thì cách nhau bằng dấu phẩy")
    ap.add_argument("--ocr-cache", default="results/docai_bench_v2_ocr.jsonl",
                    help="file cache OCR; nhiều file thì cách nhau bằng dấu phẩy")
    ap.add_argument("--profiles", default="base",
                    help="các cấu hình đọc đã có trong cache, cách nhau bằng dấu phẩy")
    ap.add_argument("--silent-cost", type=float, default=DEFAULT_SILENT_COST,
                    help="một trường sai lọt cờ đắt bằng bao nhiêu lượt xem lại trường đọc đúng")
    ap.add_argument("--no-customers", action="store_true")
    ap.add_argument("--out", default=str(CONFIG_PATH))
    ap.add_argument("--report", default=None, help="ghi bảng so sánh mọi cách đọc ra file JSON")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    result = calibrate(args.samples.split(","), args.ocr_cache.split(","),
                       args.profiles.split(","), args.silent_cost, args.no_customers)
    print(f"{'lần 1':10s} {'lần 2':10s} {'F1':>7s} {'sai':>4s} {'lọt cờ':>6s} "
          f"{'bị cờ':>6s} {'chứng từ bị cờ':>14s} {'chi phí':>8s}")
    for r in sorted(result["options"], key=lambda r: r["metrics"]["cost"]):
        m = r["metrics"]
        print(f"{r['primary']:10s} {r['secondary'] or '-':10s} {m['f1']:7.4f} {m['errors']:4d} "
              f"{m['silent_errors']:6d} {m['flagged']:6d} "
              f"{m['docs_flagged']:7d}/{m['docs']:<6d} {m['cost']:8.0f}")
    chosen = result["chosen"]
    config = {
        **chosen["config"],
        "silent_cost": args.silent_cost,
        "calibrated_on": {"samples": str(args.samples), "split": "dev",
                          "docs": result["n_dev_docs"], "images": result["n_dev_images"],
                          "date": time.strftime("%Y-%m-%d")},
        "dev_metrics": chosen["metrics"],
    }
    Path(args.out).write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    print(f"Đã chọn: lần 1 = {chosen['primary']}, lần 2 = {chosen['secondary'] or 'không'}; "
          f"ghi {args.out}")
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(result["options"], ensure_ascii=False, indent=1),
                                     encoding="utf-8")


if __name__ == "__main__":
    main()
