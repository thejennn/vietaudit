"""Bài trọn luồng: chấm điểm rủi ro (ML) -> danh sách ngắn -> chọn mẫu có ràng buộc (cổ điển / QAOA).

Câu hỏi: chất lượng mẫu kiểm toán cuối cùng phụ thuộc vào bước chấm điểm (ML) nhiều hơn hay vào
bước tối ưu (ILP, Greedy, QAOA) nhiều hơn, và mỗi bước tốn bao nhiêu tài nguyên?

Mỗi lần chạy (seed s):
1. Mô hình học trên tập train (seed s). Quần thể đánh giá là các tập chưa thấy (test + yearend);
   lấy ngẫu nhiên SUBSAMPLE của quần thể theo seed s để có biến động giữa các seed.
2. Mỗi cách chấm điểm cho điểm mọi giao dịch của quần thể con; điểm đổi thành hạng phần trăm
   trong quần thể con (thang [0, 1], mọi cách chấm cùng thang).
3. Danh sách ngắn = n giao dịch điểm cao nhất (n = "all" là cả quần thể con).
4. Chọn K mẫu trong danh sách ngắn: tối đa m mẫu mỗi khách hàng, phủ mọi tháng khi K đủ lớn.
   Hàm mục tiêu = tổng điểm (đã đổi hạng) của mẫu.

Cách chấm điểm (phía ML): random (mốc sàn, không ML), rule, risk_score, iforest, lgbm_raw,
lgbm_raw_rule, oracle (biết nhãn, mốc trần; không phải phương pháp dùng được).
Cách chọn (phía tối ưu): ml_topk (K điểm cao nhất, bỏ qua ràng buộc), greedy, ilp, qaoa
(mô phỏng Aer, chỉ n nhỏ), random, mus.

Chỉ số: số lỗi thật trong mẫu, precision = lỗi / K, recall trong quần thể con, thỏa ràng buộc,
gap mục tiêu so với ILP cùng cách chấm, thời gian, số qubit. Nhãn chỉ dùng để chấm.

Cách dùng:
    python -m revenue_audit.benchmark.e2e_tradeoff --out data/processed/e2e_tradeoff.csv
    python -m revenue_audit.benchmark.e2e_tradeoff --summarize data/processed/e2e_tradeoff.csv
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revenue_audit.benchmark.ml_eval import load_frame, model_scores
from revenue_audit.sampling import InfeasibleError, SamplingProblem, solve_ilp
from revenue_audit.sampling.baselines import mus_sample, random_sample, top_risk
from revenue_audit.sampling.greedy import greedy_by_risk
from revenue_audit.sampling.metrics import optimality_gap

BENCH = Path("data/bench_v2")
EVAL_SPLITS = ("test", "yearend")
SUBSAMPLE = 0.7
SEEDS = (0, 1, 2, 3, 4)
# (n danh sách ngắn, K). n = None: cả quần thể con. K = n // 2 ở cỡ QAOA như sampling_bench.
SIZES = [(8, 4), (12, 6), (16, 8), (50, 20), (200, 30), (None, 50)]
M = 2
QAOA_MAX_N = 16
QAOA_P, QAOA_MAXITER, QAOA_PENALTY, QAOA_MAX_QUBITS = 3, 100, 1.0, 26
ILP_TIME_LIMIT = 120.0
SCORERS = ("random", "rule", "risk_score", "iforest", "lgbm_raw", "lgbm_raw_rule", "oracle")
SELECTORS = ("ml_topk", "greedy", "ilp", "qaoa", "random", "mus")


def load_population(bench: Path) -> pd.DataFrame:
    """Khung của ml_eval cộng các cột chọn mẫu (khách hàng, tháng, số tiền)."""
    frame = load_frame(bench)
    t = pd.read_csv(Path(bench) / "transactions.csv", dtype=str)
    t = t[["txn_id", "customer_id", "invoice_date", "amount_vnd"]]
    frame = frame.merge(t, on="txn_id", how="left", validate="one_to_one")
    frame["month"] = frame["invoice_date"].str[:7]
    frame["amount_vnd"] = frame["amount_vnd"].astype(float)
    return frame


def all_scores(frame: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    """Điểm thô của mọi cách chấm cho mọi dòng; mô hình chỉ học trên train (xem ml_eval)."""
    scores = {k: v for k, v in model_scores(frame, seed).items() if not k.startswith("_")}
    rng = np.random.default_rng(10_000 + seed)
    scores["random"] = rng.random(len(frame))
    # Oracle: nhãn thật, phá hòa ngẫu nhiên. Chỉ làm mốc trần.
    scores["oracle"] = frame["y"].to_numpy() + 0.01 * rng.random(len(frame))
    return scores


def to_rank(score: np.ndarray) -> np.ndarray:
    """Hạng phần trăm trong (0, 1]; hòa nhau nhận hạng trung bình."""
    return pd.Series(score).rank(pct=True, method="average").to_numpy()


def build_problem(sub: pd.DataFrame, rank: np.ndarray, n: int | None, k: int) -> SamplingProblem:
    df = sub.assign(risk_score=rank)
    df = df.sort_values("risk_score", ascending=False, kind="stable")
    if n is not None:
        df = df.head(n)
    df = df.assign(candidate_id=df["txn_id"], customer_id=df["customer_id"].astype(str),
                   error_code=df["error_code"].where(df["y"] == 1))
    return SamplingProblem.from_frame(
        df[["candidate_id", "customer_id", "month", "risk_score", "amount_vnd", "error_code"]], k=k, m=M)


def run_selectors(problem: SamplingProblem, seed: int, with_qaoa: bool) -> dict:
    """{selector: (SampleResult | None, note)}."""
    out = {"ml_topk": (top_risk(problem), ""), "greedy": (greedy_by_risk(problem), ""),
           "random": (random_sample(problem, seed), ""), "mus": (mus_sample(problem, seed), "")}
    try:
        out["ilp"] = (solve_ilp(problem, time_limit_s=ILP_TIME_LIMIT), "")
    except InfeasibleError:
        out["ilp"] = (None, "ilp_infeasible")
    except RuntimeError as e:
        out["ilp"] = (None, f"ilp_not_optimal: {e}")
    if with_qaoa:
        from revenue_audit.sampling.qaoa import QubitLimitError, solve_qaoa
        try:
            out["qaoa"] = (solve_qaoa(problem, reps=QAOA_P, penalty=QAOA_PENALTY, maxiter=QAOA_MAXITER,
                                      max_qubits=QAOA_MAX_QUBITS, seed=seed, simulator="aer"), "")
        except QubitLimitError as e:
            out["qaoa"] = (None, f"skipped: {e}")
    return out


def _row(base: dict, problem: SamplingProblem, total_errors: int, res, note: str,
         ilp_obj: float | None) -> dict:
    if res is None or not res.candidate_ids:
        return {**base, "feasible": False if res is not None else np.nan, "status": note or "failed"}
    idx = problem.indices_of(res.candidate_ids)
    errors = sum(1 for i in idx if problem.error_code[i] is not None)
    gap = optimality_gap(res.objective, ilp_obj) if (ilp_obj is not None and res.feasible) else np.nan
    # Nghiệm vi phạm ràng buộc (vd. QAOA) có thể chọn khác K mẫu: precision chia cho cỡ mẫu thật.
    return {**base, "status": "ok", "feasible": bool(res.feasible), "n_violations": len(res.violations),
            "sample_size": len(idx), "errors_in_sample": errors, "precision": errors / len(idx),
            "recall": errors / total_errors if total_errors else np.nan,
            "objective": res.objective, "ilp_objective": ilp_obj, "optimality_gap": gap,
            "runtime_s": res.runtime_s, "n_qubits": res.info.get("n_qubits", np.nan)}


def run(bench: Path = BENCH, seeds=SEEDS, sizes=SIZES, scorers=SCORERS, qaoa: bool = True,
        log=print) -> pd.DataFrame:
    frame = load_population(bench)
    rows = []
    for seed in seeds:
        t0 = time.perf_counter()
        scores = all_scores(frame, seed)
        score_s = time.perf_counter() - t0
        pop = frame["split"].isin(EVAL_SPLITS).to_numpy()
        sub_idx = frame.index[pop].to_series().sample(frac=SUBSAMPLE, random_state=seed).sort_values().to_numpy()
        sub = frame.loc[sub_idx].reset_index(drop=True)
        total_errors = int(sub["y"].sum())
        for scorer in scorers:
            rank = to_rank(scores[scorer][sub_idx])
            for n, k in sizes:
                problem = build_problem(sub, rank, n, k)
                with_qaoa = qaoa and problem.n <= QAOA_MAX_N
                results = run_selectors(problem, seed, with_qaoa)
                ilp_res = results["ilp"][0]
                ilp_obj = ilp_res.objective if ilp_res is not None else None
                base = {"seed": seed, "scorer": scorer, "n": problem.n, "pool": "all" if n is None else n,
                        "K": k, "m": M, "pool_errors": sum(e is not None for e in problem.error_code),
                        "subsample_errors": total_errors, "subsample_size": len(sub),
                        "scoring_s": score_s}
                for selector, (res, note) in results.items():
                    rows.append(_row({**base, "selector": selector}, problem, total_errors, res, note, ilp_obj))
                q = results.get("qaoa", (None, ""))[0]
                log(f"[e2e] seed={seed} scorer={scorer} n={problem.n} K={k} pool_errors={base['pool_errors']}"
                    + (f" qaoa {q.runtime_s:.1f}s {q.info.get('n_qubits')}q feasible={q.feasible}" if q else ""))
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    """Bảng tổng hợp và phép tách: biến động do cách chấm (ML) và do cách chọn (tối ưu)."""
    df = df[df["status"] == "ok"].copy()
    df["feasible"] = df["feasible"].astype(bool)
    grid = (df.groupby(["pool", "scorer", "selector"], sort=False)
              .agg(runs=("seed", "size"), precision=("precision", "mean"), recall=("recall", "mean"),
                   feasible_rate=("feasible", "mean"), gap_pct=("optimality_gap", lambda x: 100 * x.mean()),
                   runtime_s=("runtime_s", "mean"), n_qubits=("n_qubits", "max"))
              .reset_index())
    # Tách hiệu ứng trên các nghiệm thỏa ràng buộc: cố định cách chọn, đổi cách chấm (và ngược lại).
    usable = [s for s in SCORERS if s not in ("random", "oracle")]
    feas = df[df["feasible"] & df["scorer"].isin(usable) & df["selector"].isin(["greedy", "ilp", "qaoa"])]
    effects = []
    for pool, g in feas.groupby("pool", sort=False):
        means = g.groupby(["scorer", "selector"])["precision"].mean().unstack()
        effects.append({"pool": pool,
                        "scorer_effect_pp": 100 * float((means.max(axis=0) - means.min(axis=0)).mean()),
                        "selector_effect_pp": 100 * float((means.max(axis=1) - means.min(axis=1)).mean()),
                        "selectors": list(means.columns)})
    cost = (df[df["selector"].isin(["greedy", "ilp", "qaoa"])]
              .groupby(["pool", "selector"], sort=False)
              .agg(runtime_s=("runtime_s", "mean"), runtime_max_s=("runtime_s", "max"),
                   n_qubits=("n_qubits", "max"), feasible_rate=("feasible", "mean"),
                   gap_pct=("optimality_gap", lambda x: 100 * x.mean()))
              .reset_index())
    return {"grid": grid.to_dict("records"), "effects": effects, "cost": cost.to_dict("records"),
            "scoring_s_mean": float(df.drop_duplicates("seed")["scoring_s"].mean())}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--bench", default=str(BENCH))
    p.add_argument("--out", type=Path, help="CSV kết quả từng lần chạy (kèm .summary.json)")
    p.add_argument("--seeds", type=int, default=len(SEEDS))
    p.add_argument("--no-qaoa", action="store_true")
    p.add_argument("--summarize", type=Path, help="chỉ tổng hợp lại một CSV đã có")
    a = p.parse_args()
    if a.summarize:
        df = pd.read_csv(a.summarize)
        out = a.summarize
    else:
        if a.out is None:
            p.error("cần --out hoặc --summarize")
        df = run(Path(a.bench), seeds=tuple(range(a.seeds)), qaoa=not a.no_qaoa,
                 log=lambda s: print(s, flush=True))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out, index=False)
        out = a.out
    summary = summarize(df)
    out.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float),
                                                encoding="utf-8")
    print(json.dumps(summary["effects"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
