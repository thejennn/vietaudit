"""Chấm OCR và trích trường: precision / recall / F1 theo trường, bố cục và mức nhiễu.

Hai bước tách rời:
1. OCR từng ảnh (chậm, ~2 giây/ảnh) và ghi các dòng đọc được vào cache JSONL. Chạy lại thì chỉ
   OCR những ảnh chưa có trong cache, nên có thể chạy theo nhiều đoạn với --time-budget.
2. Trích trường từ các dòng trong cache rồi so với ground truth (nhanh, không cần Tesseract).

Cách đếm cho một trường: TP = giá trị trích được trùng ground truth; FP = trích được nhưng sai;
FN = sai hoặc không trích được. Mọi chứng từ đều có đủ các trường của loại đó, nên recall cũng
là độ chính xác theo trường. "silent_errors" là số giá trị sai mà không bị gắn cờ needs_review.

Chạy từ thư mục gốc dự án (cần TESSDATA_PREFIX trỏ tới thư mục chứa vie.traineddata):
    python -m revenue_audit.docai.evaluate --samples data/docai_bench_v2 --split test \
        --out results/docai_bench_v2_test.csv --ocr-cache results/docai_bench_v2_ocr.jsonl \
        --workers 3 --time-budget 540

Chấm theo cấu hình đã hiệu chỉnh (docai/config.json) và gắn cờ ngày ngoài kỳ kiểm toán:
    python -m revenue_audit.docai.evaluate --samples data/docai_bench_v3 --split test \
        --config revenue_audit/docai/config.json --period \
        --out results/docai_bench_v3_final.csv --ocr-cache results/docai_bench_v3_ocr.jsonl

Ngoài bảng chính, script ghi <out>_font.csv (theo phông), <out>_reasons.csv (theo lý do gắn cờ),
<out>_customer.csv (đối chiếu tên khách hàng) và <out>_fields.json (từng trường).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

from . import render
from .normalize import NORMALIZERS
from .ocr import ALL_FIELDS, extract_with_config, load_config, ocr_lines

METRIC_COLUMNS = [
    "layout", "noise_level", "field", "n", "tp", "fp", "fn", "precision", "recall", "f1",
    "flagged", "flagged_rate", "errors", "errors_flagged", "error_catch_rate",
    "silent_errors", "silent_error_rate",
]


def _gt_value(field: str, value):
    """Giá trị ground truth đã ở dạng chuẩn; chuẩn hóa lại để so sánh an toàn."""
    norm = NORMALIZERS.get(field)
    return norm(value) if norm and value is not None else value


def levels_of(gt: dict) -> list[str]:
    return list(gt.get("levels") or gt["variants"])


def load_ground_truth(samples: Path, split: str = "all", limit: int | None = None) -> list[dict]:
    """Đọc nhãn. Bộ cũ không có trường "split"; mọi chứng từ của nó được coi là "test"."""
    gts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(samples.glob("*.json"))]
    if split != "all":
        gts = [g for g in gts if g.get("split", "test") == split]
    return gts[:limit] if limit else gts


def load_customers(samples: Path) -> list[str]:
    """Danh mục khách hàng: customers.txt trong thư mục mẫu, không có thì danh sách của bộ cũ."""
    path = samples / "customers.txt"
    if path.exists():
        return [s.strip() for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
    return list(render.CUSTOMERS)


def _profile_key(profile: str | None) -> str:
    return profile or "base"


def _ocr_task(task) -> dict:
    samples, gt, level, preprocess, profile = task
    t0 = time.time()
    lines = ocr_lines(render.load_variant(Path(samples), gt, level), preprocess, profile)
    return {"doc_id": gt["doc_id"], "level": level, "preprocess": preprocess,
            "profile": _profile_key(profile), "seconds": round(time.time() - t0, 2),
            "lines": [[text, score, confs] for text, score, confs in lines]}


def read_cache(path: Path, preprocess: bool = True, profile: str | None = None) -> dict:
    """Các dòng OCR đã lưu của một cấu hình. Bản ghi cũ không có "profile" thuộc cấu hình "base"."""
    cache = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # dòng ghi dở khi lần chạy trước bị ngắt
                if (rec.get("preprocess", True) == preprocess
                        and rec.get("profile", "base") == _profile_key(profile)):
                    cache[(rec["doc_id"], rec["level"])] = rec["lines"]
    return cache


def run_ocr(samples: Path, gts: list[dict], cache_path: Path, workers: int = 1,
            time_budget: float | None = None, preprocess: bool = True,
            profile: str | None = None) -> tuple[dict, int]:
    """OCR các ảnh chưa có trong cache. Trả về (cache, số ảnh còn thiếu)."""
    cache = read_cache(cache_path, preprocess, profile)
    todo = [(gt, lvl) for gt in gts for lvl in levels_of(gt) if (gt["doc_id"], lvl) not in cache]
    if not todo:
        return cache, 0
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and cache_path.stat().st_size:
        with cache_path.open("rb+") as f:  # lần chạy trước bị ngắt giữa dòng: xuống dòng trước khi ghi tiếp
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                f.write(b"\n")
    t0 = time.time()
    done = 0

    def over_budget() -> bool:
        return time_budget is not None and time.time() - t0 > time_budget

    with cache_path.open("a", encoding="utf-8") as f:
        def save(rec: dict) -> None:
            nonlocal done
            cache[(rec["doc_id"], rec["level"])] = rec["lines"]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done += 1
            if done % 50 == 0:
                print(f"  OCR {done}/{len(todo)} ảnh, {time.time() - t0:.0f}s", flush=True)

        tasks = ((str(samples), gt, lvl, preprocess, profile) for gt, lvl in todo)
        if workers <= 1:
            for task in tasks:
                if over_budget():
                    break
                save(_ocr_task(task))
        else:
            # Mỗi tiến trình Tesseract chỉ dùng một luồng để các tiến trình không tranh CPU.
            os.environ.setdefault("OMP_THREAD_LIMIT", "1")
            with ProcessPoolExecutor(max_workers=workers) as pool:
                pending = set()

                def submit_next() -> None:
                    if over_budget():
                        return
                    task = next(tasks, None)
                    if task is not None:
                        pending.add(pool.submit(_ocr_task, task))

                for _ in range(workers * 2):
                    submit_next()
                while pending:
                    finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        pending.discard(fut)
                        save(fut.result())
                        submit_next()
    return cache, len(todo) - done


def score(gts: list[dict], cache: dict, customers, second_cache: dict | None = None,
          config: dict | None = None, use_period: bool = False) -> tuple[list[dict], list[dict]]:
    """Trích trường từ các dòng OCR trong cache và so với ground truth.

    Trả về (bản ghi theo trường, bản ghi theo chứng từ). Ảnh chưa có trong cache bị bỏ qua.
    `second_cache`: các dòng của lần đọc thứ hai (gộp bằng combine_reads). `config`: ngưỡng theo
    trường (xem ocr.load_config). `use_period`: truyền kỳ kiểm toán ghi trong nhãn cho bộ trích
    trường, để ngày ngoài kỳ bị gắn cờ.
    """
    config = config or {}
    field_rows, doc_rows = [], []
    for gt in gts:
        period = gt.get("period") if use_period else None
        for level in levels_of(gt):
            key = (gt["doc_id"], level)
            lines = cache.get(key)
            lines2 = second_cache.get(key) if second_cache is not None else None
            if lines is None or (second_cache is not None and lines2 is None):
                continue
            res = extract_with_config(lines, lines2, config, customers, period)
            base = {"doc_id": gt["doc_id"], "layout": gt.get("layout", "A"),
                    "font": gt.get("font", render.DEFAULT_FONT), "level": level}
            doc_rows.append({**base, "type_correct": res["doc_type"] == gt["doc_type"],
                             "needs_review": res["needs_review"]})
            for field, gt_field in gt["fields"].items():
                got = res["fields"].get(field, {})
                expected = _gt_value(field, gt_field["value"])
                pred = got.get("value")
                field_rows.append({
                    **base, "field": field, "gt": expected, "pred": pred, "raw": got.get("raw"),
                    "conf": got.get("conf"), "agree": got.get("agree"),
                    "alt_value": got.get("alt_value"),
                    "correct": pred is not None and pred == expected,
                    "needs_review": bool(got.get("needs_review", True)),
                    "reason": got.get("reason", "không có trường này"),
                    "master_match": got.get("master_match"),
                    "in_master": gt.get("customer_in_master", True),
                    "in_period": gt.get("in_period", True),
                })
    return field_rows, doc_rows


def _ratio(a: int, b: int):
    return round(a / b, 4) if b else ""


def field_metrics(items: list[dict]) -> dict:
    """Chỉ số của một nhóm bản ghi theo trường (mỗi bản ghi có pred, correct, needs_review)."""
    n = len(items)
    tp = sum(r["correct"] for r in items)
    fp = sum(r["pred"] is not None and not r["correct"] for r in items)
    flagged = sum(r["needs_review"] for r in items)
    errors = n - tp
    errors_flagged = sum(r["needs_review"] and not r["correct"] for r in items)
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / n if n else None
    f1 = 2 * precision * recall / (precision + recall) if precision and recall else None
    return {
        "n": n, "tp": tp, "fp": fp, "fn": errors,
        "precision": "" if precision is None else round(precision, 4),
        "recall": "" if recall is None else round(recall, 4),
        "f1": (0.0 if n else "") if f1 is None else round(f1, 4),
        "flagged": flagged, "flagged_rate": _ratio(flagged, n),
        "errors": errors, "errors_flagged": errors_flagged,
        "error_catch_rate": _ratio(errors_flagged, errors),
        "silent_errors": errors - errors_flagged,
        "silent_error_rate": _ratio(errors - errors_flagged, n),
    }


def summarize(field_rows: list[dict], doc_rows: list[dict]) -> list[dict]:
    """Bảng chỉ số cho mọi tổ hợp (bố cục hoặc "all") × (mức nhiễu hoặc "all") × trường.

    Trường "_all" gộp mọi trường; "_doc_type" là độ chính xác phân loại chứng từ;
    "_doc_needs_review" là tỉ lệ chứng từ có ít nhất một trường bị gắn cờ.
    """
    layouts = ["all"] + sorted({r["layout"] for r in field_rows})
    levels = ["all"] + list(dict.fromkeys(r["level"] for r in field_rows))
    blank = dict.fromkeys(METRIC_COLUMNS[3:], "")
    rows = []
    for layout in layouts:
        for level in levels:
            def keep(r, layout=layout, level=level):
                return layout in ("all", r["layout"]) and level in ("all", r["level"])

            group = [r for r in field_rows if keep(r)]
            if not group:
                continue
            head = {"layout": layout, "noise_level": level}
            rows.append({**head, "field": "_all", **field_metrics(group)})
            for field in ALL_FIELDS:
                items = [r for r in group if r["field"] == field]
                if items:
                    rows.append({**head, "field": field, **field_metrics(items)})
            docs = [r for r in doc_rows if keep(r)]
            ok = sum(r["type_correct"] for r in docs)
            rows.append({**head, "field": "_doc_type", **blank, "n": len(docs), "tp": ok,
                         "fn": len(docs) - ok, "recall": _ratio(ok, len(docs))})
            flagged = sum(r["needs_review"] for r in docs)
            rows.append({**head, "field": "_doc_needs_review", **blank, "n": len(docs),
                         "flagged": flagged, "flagged_rate": _ratio(flagged, len(docs))})
    return rows


def summarize_by(field_rows: list[dict], doc_rows: list[dict], key: str) -> list[dict]:
    """Chỉ số theo một chiều bất kỳ của bản ghi (ví dụ "font", "reason") × trường."""
    rows = []
    for value in sorted({str(r[key]) for r in field_rows}):
        group = [r for r in field_rows if str(r[key]) == value]
        rows.append({key: value, "field": "_all", **field_metrics(group)})
        for field in ALL_FIELDS:
            items = [r for r in group if r["field"] == field]
            if items:
                rows.append({key: value, "field": field, **field_metrics(items)})
        docs = [r for r in doc_rows if str(r.get(key)) == value]
        if docs:
            flagged = sum(r["needs_review"] for r in docs)
            rows.append({key: value, "field": "_doc_needs_review",
                         **dict.fromkeys(METRIC_COLUMNS[3:], ""), "n": len(docs),
                         "flagged": flagged, "flagged_rate": _ratio(flagged, len(docs))})
    return rows


def flag_reasons(field_rows: list[dict]) -> list[dict]:
    """Đếm trường theo lý do gắn cờ và đúng/sai: cho biết mỗi loại cờ bắt được bao nhiêu lỗi và
    tốn bao nhiêu lượt xem lại trên trường đọc đúng."""
    counts = Counter((r["reason"], r["needs_review"], r["correct"]) for r in field_rows)
    return [{"reason": reason, "flagged": flagged, "correct": correct, "count": c}
            for (reason, flagged, correct), c in sorted(counts.items(), key=lambda kv: str(kv[0]))]


def customer_outcome(r: dict) -> str:
    """Kết quả đối chiếu tên khách hàng của một bản ghi."""
    if r["pred"] is None:
        return "không tìm thấy tên"
    verdict = "đúng" if r["correct"] else "sai"
    return {
        "exact": f"trùng danh mục, {verdict}",
        "corrected": f"sửa theo danh mục, {verdict}",
        "unknown": f"không khớp danh mục, đọc {verdict}",
    }.get(r["master_match"], f"không đối chiếu, {verdict}")


def customer_outcomes(field_rows: list[dict]) -> list[dict]:
    counts = Counter()
    for r in field_rows:
        if r["field"] == "customer_name":
            for level in ("all", r["level"]):
                counts[(level, r["in_master"], customer_outcome(r), r["needs_review"])] += 1
    return [{"noise_level": lv, "in_master": im, "outcome": oc, "flagged": fl, "count": c}
            for (lv, im, oc, fl), c in sorted(counts.items(), key=lambda kv: str(kv[0]))]


def _write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default="data/docai_bench_v2")
    ap.add_argument("--out", default="results/docai_bench_v2.csv")
    ap.add_argument("--ocr-cache", default=None,
                    help="file JSONL lưu các dòng OCR (mặc định: <out>_ocr.jsonl)")
    ap.add_argument("--split", choices=["all", "dev", "test"], default="all")
    ap.add_argument("--workers", type=int, default=1, help="số tiến trình OCR song song")
    ap.add_argument("--time-budget", type=float, default=None,
                    help="dừng OCR sau số giây này; chạy lại lệnh để làm tiếp")
    ap.add_argument("--no-customers", action="store_true",
                    help="không đối chiếu danh mục khách hàng")
    ap.add_argument("--no-preprocess", action="store_true", help="OCR ảnh gốc, không tiền xử lý")
    ap.add_argument("--profile", default=None,
                    help="cấu hình tiền xử lý, ví dụ w2480 hoặc w3100b0.8 (mặc định: base)")
    ap.add_argument("--limit", type=int, default=None, help="chỉ chấm N chứng từ đầu (thử nghiệm)")
    ap.add_argument("--second-profile", default=None,
                    help="đọc lần hai ở cấu hình này rồi gộp hai kết quả (xem ocr.combine_reads)")
    ap.add_argument("--config", default=None,
                    help="file cấu hình đã hiệu chỉnh (docai/config.json): cấu hình đọc và ngưỡng "
                         "theo trường; ghi đè --profile và --second-profile")
    ap.add_argument("--period", action="store_true",
                    help="gắn cờ ngày nằm ngoài kỳ kiểm toán ghi trong nhãn")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    samples, out = Path(args.samples), Path(args.out)
    cache_path = Path(args.ocr_cache) if args.ocr_cache else out.with_name(out.stem + "_ocr.jsonl")
    gts = load_ground_truth(samples, args.split, args.limit)
    config = load_config(Path(args.config)) if args.config else {}
    profile = config.get("primary_profile") if args.config else args.profile
    second_profile = config.get("secondary_profile") if args.config else args.second_profile
    preprocess = not args.no_preprocess
    cache, missing = run_ocr(samples, gts, cache_path, args.workers, args.time_budget,
                             preprocess=preprocess, profile=profile)
    second_cache = None
    if second_profile and not missing:
        second_cache, missing = run_ocr(samples, gts, cache_path, args.workers, args.time_budget,
                                        preprocess=preprocess, profile=second_profile)
    if missing:
        print(f"Còn {missing} ảnh chưa OCR. Chạy lại cùng lệnh để làm tiếp.")
        sys.exit(2)

    customers = None if args.no_customers else load_customers(samples)
    field_rows, doc_rows = score(gts, cache, customers, second_cache, config, args.period)
    rows = summarize(field_rows, doc_rows)
    _write_csv(out, rows, METRIC_COLUMNS)
    _write_csv(out.with_name(out.stem + "_customer.csv"), customer_outcomes(field_rows),
               ["noise_level", "in_master", "outcome", "flagged", "count"])
    _write_csv(out.with_name(out.stem + "_font.csv"), summarize_by(field_rows, doc_rows, "font"),
               ["font"] + METRIC_COLUMNS[2:])
    _write_csv(out.with_name(out.stem + "_reasons.csv"), flag_reasons(field_rows),
               ["reason", "flagged", "correct", "count"])
    out.with_name(out.stem + "_fields.json").write_text(
        json.dumps(field_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    for r in rows:
        if r["layout"] == "all" and not r["field"].startswith("_doc"):
            print(f"{r['noise_level']:7s} {r['field']:14s} n={r['n']:<4} P={r['precision']} "
                  f"R={r['recall']} F1={r['f1']} gắn cờ={r['flagged']} "
                  f"sai={r['errors']} sai không cờ={r['silent_errors']}")


if __name__ == "__main__":
    main()
