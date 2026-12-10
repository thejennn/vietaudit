"""Chạy trọn pipeline trên một bộ dữ liệu không có ground truth (ví dụ dữ liệu thật).

Việc được làm, đúng như app làm: chấm điểm rủi ro (bỏ các tín hiệu không áp dụng được), tách
tổng thể theo mức trọng yếu thực hiện của giấy làm việc A710 (nếu có A710 cùng kỳ), rồi so sánh
các phương pháp chọn mẫu trên phần còn lại. Random và MUS chạy nhiều seed; QAOA mô phỏng chạy
trên bài toán con nhỏ lấy từ đầu tập ứng viên.

Kết quả chỉ gồm số liệu tổng hợp (số lượng, tỷ trọng, giá trị hàm mục tiêu); không ghi tên
khách hàng hay từng giao dịch. Không có ground truth nên không có precision / recall: đây là
bằng chứng pipeline chạy được trên dữ liệu thật và mô tả cái nó trả về, không phải số đo độ đúng.

    python -m revenue_audit.benchmark.dataset_run --dataset real --out data/processed/dataset_run_real.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from revenue_audit.app import datasets, materiality, pipeline
from revenue_audit.sampling import SamplingProblem
from revenue_audit.scoring.risk import FEATURES, REASON_THRESHOLD

SEEDED_METHODS = ("random", "mus")
METRICS = ("objective", "optimality_gap_pct", "risk_coverage", "monetary_coverage", "customers",
           "months", "violations", "runtime_s")


def find_materiality(data_root: Path, summary: dict) -> materiality.Materiality | None:
    """A710 dưới thư mục dữ liệu có ngày kết thúc kỳ nằm trong kỳ của bộ dữ liệu."""
    for path in materiality.find_workpapers(data_root):
        try:
            mat = materiality.parse_a710(path)
        except (materiality.MaterialityError, OSError, KeyError, ValueError):
            continue
        if materiality.matches_period(mat, summary["period_start"], summary["period_end"]):
            return mat
    return None


def _mean_std(values: list[float]) -> dict:
    arr = np.array([v for v in values if v is not None and not pd.isna(v)], dtype=float)
    if not len(arr):
        return {"mean": None, "std": None, "n": 0}
    return {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std()), 4), "n": len(arr)}


def compare_over_seeds(problem: SamplingProblem, methods: list[str], seeds: int, **kwargs) -> list[dict]:
    """So sánh phương pháp; phương pháp ngẫu nhiên lấy trung bình trên `seeds` seed."""
    runs = [pipeline.compare_methods(problem, methods, seed=s, **kwargs)[0] for s in range(seeds)]
    out = []
    for method in methods:
        rows = [r[r["method"] == method].iloc[0] for r in runs]
        ok = [r for r in rows if r["status"] == "ok"]
        entry = {"method": method, "label": pipeline.METHOD_LABEL[method], "runs": len(rows),
                 "ok": len(ok), "feasible": sum(bool(r["feasible"]) for r in ok)}
        if not ok:
            entry["status"] = rows[0]["status"]
        deterministic = method not in SEEDED_METHODS and method != "qaoa"
        for metric in METRICS:
            values = [r[metric] for r in ok]
            entry[metric] = (None if not ok or pd.isna(values[0]) else round(float(values[0]), 4)
                             ) if deterministic else _mean_std(values)
        out.append(entry)
    return out


def run(data_root: Path, dataset_key: str, pool_n: int, k: int, m: int, seeds: int,
        qaoa_n: int, qaoa_k: int, qaoa_seeds: int) -> dict:
    ds = next((d for d in datasets.discover(data_root) if d.key == dataset_key), None)
    if ds is None:
        raise SystemExit(f"Không mở được bộ {dataset_key!r} dưới {data_root}: "
                         f"{datasets.scan(data_root)[1].get(dataset_key, 'không có thư mục này')}")
    tables = datasets.load(ds)
    summary = pipeline.describe_tables(tables)
    skipped = pipeline.inapplicable_signals(tables)
    report = pipeline.score_tables(tables)

    bands = report["risk_score"].map(pipeline.band).value_counts().to_dict()
    signals = {name: int((report[name] >= REASON_THRESHOLD[name]).sum())
               for name in FEATURES if name not in skipped}
    mat = find_materiality(data_root, summary)
    parts = materiality.partition_population(report, mat.performance if mat else None)
    partition = [{"part": key, "n": len(df), "amount_vnd": float(df["amount_vnd"].astype(float).sum())}
                 for key, df in parts.items()]

    population = parts["sampling"]
    pool = pipeline.candidate_pool(population, pool_n)
    problem = SamplingProblem.from_frame(pool, min(k, len(pool)), m)
    classical = [name for name in pipeline.METHOD_LABEL if name != "qaoa"]
    result = {
        "dataset": ds.key,
        "summary": {key: (str(v.date()) if isinstance(v, pd.Timestamp) else v)
                    for key, v in summary.items()},
        "skipped_signals": skipped,
        "bands": {str(b): int(c) for b, c in bands.items()},
        "transactions_with_signal": signals,
        "materiality": None if mat is None else {
            "overall": mat.overall, "performance": mat.performance, "trivial": mat.trivial,
            "period_end": str(mat.period_end)},
        "partition": partition,
        "sampling": {
            "params": {"pool": len(pool), "K": problem.k, "m": m, "seeds": seeds,
                       "month_constraint": problem.month_constraint,
                       "distinct_customers": len(problem.distinct_customers),
                       "distinct_months": len(problem.distinct_months),
                       "pool_risk_min": round(float(problem.risk.min()), 4),
                       "pool_risk_max": round(float(problem.risk.max()), 4)},
            "methods": compare_over_seeds(problem, classical, seeds),
        },
    }
    if qaoa_n and len(pool) >= qaoa_n:
        small = SamplingProblem.from_frame(pool.head(qaoa_n), qaoa_k, m)
        result["qaoa_small"] = {
            "params": {"n": qaoa_n, "K": qaoa_k, "m": m, "seeds": qaoa_seeds,
                       "month_constraint": small.month_constraint,
                       "note": "QAOA mô phỏng cổ điển (Qiskit Aer), không phải phần cứng lượng tử"},
            "methods": compare_over_seeds(small, ["greedy", "ilp", "qaoa"], qaoa_seeds),
        }
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="thư mục dữ liệu (như app)")
    ap.add_argument("--dataset", required=True, help="tên thư mục của bộ, ví dụ real")
    ap.add_argument("--pool", type=int, default=300, help="cỡ tập ứng viên (điểm rủi ro cao nhất)")
    ap.add_argument("--k", type=int, default=20, help="số mẫu cần chọn")
    ap.add_argument("--m", type=int, default=2, help="số mẫu tối đa mỗi khách hàng")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--qaoa-n", type=int, default=8, help="cỡ bài toán con cho QAOA (0 = bỏ qua)")
    ap.add_argument("--qaoa-k", type=int, default=3)
    ap.add_argument("--qaoa-seeds", type=int, default=5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    result = run(Path(args.data), args.dataset, args.pool, args.k, args.m, args.seeds,
                 args.qaoa_n, args.qaoa_k, args.qaoa_seeds)
    out = Path(args.out) if args.out else Path(args.data) / "processed" / f"dataset_run_{args.dataset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "sampling" and k != "qaoa_small"},
                     ensure_ascii=False, indent=1, default=str))
    for block in ("sampling", "qaoa_small"):
        if block in result:
            print(block, result[block]["params"])
            for row in result[block]["methods"]:
                print("  ", {k: row[k] for k in ("method", "feasible", "runs", "objective",
                                                  "optimality_gap_pct", "monetary_coverage",
                                                  "customers", "runtime_s")})
    print(f"Ghi {out}")


if __name__ == "__main__":
    main()
