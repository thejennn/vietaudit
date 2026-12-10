"""EXP-DOCFLOW: đo cả luồng chứng từ -> OCR -> trích trường -> đối chiếu với sổ.

Câu hỏi: khi OCR được nối vào pipeline, bao nhiêu chứng từ được đối chiếu tự động đúng, bao
nhiêu phải chuyển cho kiểm toán viên, và có chứng từ nào bị kết luận sai mà không ai xem không?

Cách đo:
1. Dựng PDF hóa đơn / phiếu giao từ chính các dòng của một bộ dữ liệu (app/documents.render_pack):
   bench v2 (tự sinh, có phiếu giao) hoặc dữ liệu thật (chỉ hóa đơn). Chứng từ dựng từ sổ thì
   kết quả đúng là "khớp sổ".
2. Với xác suất `--tamper-rate`, sửa có kiểm soát ngày hoặc số tiền trên chứng từ (sổ giữ nguyên).
   Với các chứng từ này kết quả đúng là "lệch so với sổ".
3. Thêm nhiễu kiểu scan (docai/render.augment), OCR theo cấu hình đã hiệu chỉnh (docai/config.json),
   đối chiếu (app/documents.reconcile_documents) rồi so với kết quả đúng.

Phân loại kết quả của một ảnh chứng từ:
- chứng từ khớp sổ: "tự động đúng" (báo khớp), "chuyển người xem" (có trường bị gắn cờ),
  "báo động giả" (báo lệch hoặc không tìm thấy mà không gắn cờ: lỗi OCR lọt cờ);
- chứng từ bị sửa: "phát hiện tự động" (báo lệch), "chuyển người xem", "báo sai loại" (báo không
  tìm thấy), "bỏ sót" (báo khớp: sai lệch thật không ai thấy).

Ảnh là ảnh dựng, không phải ảnh scan thật; bố cục là ba bố cục mà bộ trích trường đã biết.

    python -m revenue_audit.benchmark.docflow_eval --bench data/bench_v2 --n-invoices 40 \
        --n-deliveries 40 --out data/processed/docflow_eval_bench_v2.json --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from revenue_audit.app import documents as D
from revenue_audit.docai import ocr, render

OUTCOME_AUTO_OK = "tự động đúng"
OUTCOME_REVIEW = "chuyển người xem"
OUTCOME_FALSE_ALARM = "báo động giả"
OUTCOME_DETECTED = "phát hiện tự động"
OUTCOME_WRONG_KIND = "báo sai loại"
OUTCOME_MISSED = "bỏ sót"
PACK_TABLES = ("invoices", "customers", "delivery_notes", "sales_orders")


def classify_outcome(status: str, tampered: bool) -> str:
    """Kết quả của một chứng từ so với kết quả đúng (khớp nếu không bị sửa, lệch nếu bị sửa)."""
    if status == D.STATUS_REVIEW:
        return OUTCOME_REVIEW
    if tampered:
        return {D.STATUS_DIFF: OUTCOME_DETECTED, D.STATUS_MATCH: OUTCOME_MISSED}.get(
            status, OUTCOME_WRONG_KIND)
    return OUTCOME_AUTO_OK if status == D.STATUS_MATCH else OUTCOME_FALSE_ALARM


def summarize(rows: list[dict], key: str | None = None) -> list[dict]:
    """Đếm kết quả theo nhóm `key` (None = gộp tất cả), tách chứng từ khớp sổ và chứng từ bị sửa."""
    groups = sorted({str(r[key]) for r in rows}) if key else ["tất cả"]
    out = []
    for g in groups:
        sub = [r for r in rows if not key or str(r[key]) == g]
        for tampered in (False, True):
            part = [r for r in sub if bool(r["tampered"]) == tampered]
            if not part:
                continue
            counts = Counter(r["outcome"] for r in part)
            out.append({"group": g, "tampered": tampered, "n": len(part), **dict(counts)})
    return out


def load_tables(bench: Path, transactions: Path | None = None) -> dict[str, pd.DataFrame]:
    tables = {name: pd.read_csv(bench / f"{name}.csv", dtype=str) for name in PACK_TABLES
              if (bench / f"{name}.csv").exists()}
    txn = pd.read_csv(transactions or bench / "transactions.csv", dtype=str)
    txn["amount_vnd"] = txn["amount_vnd"].astype(float)
    tables["transactions"] = txn
    return tables


def _ocr_task(task) -> dict:
    pdf, level, seed, customers, period, config = task
    image = render.augment(render.rasterize_pdf(Path(pdf)), level, seed)
    t0 = time.time()
    result = ocr.extract(image, customers, period=period, config=config)
    result.pop("lines", None)
    return {"file": f"{Path(pdf).name}@{level}", "pdf": Path(pdf).name, "level": level,
            "seconds": round(time.time() - t0, 2), **result}


def run(bench: Path, work: Path, n_invoices: int, n_deliveries: int, levels: list[str],
        tamper_rate: float, seed: int, workers: int, transactions: Path | None = None,
        config: dict | None = None) -> dict:
    tables = load_tables(bench, transactions)
    config = ocr.load_config() if config is None else config
    labels = D.render_pack(tables, work, n_invoices, n_deliveries, seed, tamper_rate)
    customers, period = D.customer_names(tables), D.infer_period(tables)
    tasks = [(str(work / lab["file"]), level, render._stable_seed(seed, lab["file"], level),
              customers, period, config) for lab in labels for level in levels]
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            docs = list(pool.map(_ocr_task, tasks, chunksize=2))
    else:
        docs = [_ocr_task(t) for t in tasks]
    elapsed = time.time() - t0

    rec = D.reconcile_documents(D.register(docs), tables)
    by_pdf = {lab["file"]: lab for lab in labels}
    rows = []
    for doc, (_, r) in zip(docs, rec.iterrows()):
        lab = by_pdf[doc["pdf"]]
        rows.append({
            "file": doc["file"], "doc_type": lab["doc_type"], "level": doc["level"],
            "layout": lab["layout"], "font": lab["font"], "tampered": lab["tampered"],
            "expected_key": lab["key"], "key": r["key"], "status": r["status"],
            "tentative": r["tentative"], "detail": r["detail"],
            "outcome": classify_outcome(r["status"], bool(lab["tampered"])),
            # kết quả tạm tính của chứng từ chờ xác nhận có đúng không (để biết người xem thấy gì)
            "tentative_correct": r["tentative"] == (D.STATUS_DIFF if lab["tampered"]
                                                    else D.STATUS_MATCH),
        })
    return {
        "bench": str(bench), "period": period, "levels": levels, "tamper_rate": tamper_rate,
        "seed": seed, "documents": len(labels), "images": len(rows),
        "ocr_config": {k: config.get(k) for k in ("primary_profile", "secondary_profile",
                                                  "thresholds", "agree_thresholds")},
        "ocr_seconds_per_image": round(sum(d["seconds"] for d in docs) / max(1, len(docs)), 2),
        "wall_seconds": round(elapsed, 1),
        "summary": summarize(rows), "by_level": summarize(rows, "level"),
        "by_doc_type": summarize(rows, "doc_type"), "by_font": summarize(rows, "font"),
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="data/bench_v2")
    ap.add_argument("--transactions", default=None,
                    help="bảng giao dịch đã ghép (mặc định: <bench>/transactions.csv)")
    ap.add_argument("--work", default=None,
                    help="thư mục chứa PDF dựng ra (mặc định: results/docflow_<bench>)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-invoices", type=int, default=40)
    ap.add_argument("--n-deliveries", type=int, default=40)
    ap.add_argument("--levels", default="clean,medium,stamp")
    ap.add_argument("--tamper-rate", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=20261113)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    bench = Path(args.bench)
    work = Path(args.work) if args.work else Path("results") / f"docflow_{bench.name}"
    out = Path(args.out) if args.out else Path("data/processed") / f"docflow_eval_{bench.name}.json"
    result = run(bench, work, args.n_invoices, args.n_deliveries, args.levels.split(","),
                 args.tamper_rate, args.seed, args.workers,
                 Path(args.transactions) if args.transactions else None)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{result['documents']} chứng từ, {result['images']} ảnh, "
          f"{result['ocr_seconds_per_image']} giây OCR/ảnh, kỳ {result['period']}")
    for name in ("summary", "by_level", "by_doc_type"):
        for row in result[name]:
            print(name, row)
    print(f"Ghi {out}")


if __name__ == "__main__":
    main()
