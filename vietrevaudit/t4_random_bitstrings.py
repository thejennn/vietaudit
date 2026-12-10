"""Đối chứng cho QAOA ở T4: rút bitstring ngẫu nhiên đều với cùng số mẫu rồi hậu chọn như QAOA.

Cùng bài toán (LightGBM, cùng seed, cùng danh sách ngắn top/random như t4_sampling). Với mỗi bài toán,
rút S chuỗi x đều trên {0,1}^n, giữ chuỗi khả thi có tổng rủi ro lớn nhất. S = 1.024 (bằng số shot của
lần đo cuối của QAOA) và S = 102.400 (bằng tổng số shot của 100 lần đánh giá COBYLA).

    ~/.venvs/revenue-audit/Scripts/python -m vietrevaudit.t4_random_bitstrings
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from revenue_audit.benchmark import e2e_tradeoff as E
from revenue_audit.sampling import solve_ilp
from revenue_audit.sampling.metrics import optimality_gap

from .t4_sampling import RANDOM_POOL_SIZES, SEEDS, SUBSAMPLE, scores_for

TOP_SIZES = [(8, 4), (12, 6), (16, 8)]
BUDGETS = (1024, 102_400)


def best_random(problem, n_samples, rng):
    best = None
    left = n_samples
    while left > 0:
        b = min(left, 8192)
        xs = rng.integers(0, 2, size=(b, problem.n), dtype=np.int8)
        xs = xs[xs.sum(1) == problem.k]          # bỏ nhanh các chuỗi sai số lượng K
        for x in xs:
            sel = np.flatnonzero(x).tolist()
            if problem.violations(sel):
                continue
            v = problem.objective(sel)
            if best is None or v > best:
                best = v
        left -= b
    return best


def main():
    rows = []
    for seed in SEEDS:
        frame, scores = scores_for(Path("data/vietrevaudit_v3_S"), seed)
        pop = ((frame["split"] == "test_temporal") & ~frame["retail"] & (frame["amount_vnd"] > 0)).to_numpy()
        idx = frame.index[pop].to_series().sample(frac=SUBSAMPLE, random_state=seed).sort_values().to_numpy()
        sub = frame.loc[idx].reset_index(drop=True)
        rank = E.to_rank(scores["lgbm"][idx])
        insts = [("top", n, k, E.build_problem(sub, rank, n, k)) for n, k in TOP_SIZES]
        for n, k in RANDOM_POOL_SIZES:
            pick = np.random.default_rng(seed * 100 + n).choice(len(sub), size=n, replace=False)
            insts.append(("random", n, k, E.build_problem(sub.iloc[pick].reset_index(drop=True), rank[pick], None, k)))
        for variant, n, k, problem in insts:
            ilp = solve_ilp(problem, time_limit_s=120).objective
            for S in BUDGETS:
                v = best_random(problem, S, np.random.default_rng(seed * 7 + n + S))
                rows.append(dict(seed=seed, variant=variant, n=n, K=k, shots=S, feasible=v is not None,
                                 gap=None if v is None else optimality_gap(v, ilp)))
            print(variant, n, seed, rows[-2]["gap"], rows[-1]["gap"], flush=True)
    df = pd.DataFrame(rows)
    out = Path("docs/paper/results/t4_random_bitstrings")
    df.to_csv(str(out) + ".csv", index=False)
    summ = (df.groupby(["variant", "n", "shots"])
              .agg(runs=("feasible", "size"), feasible=("feasible", "sum"), mean_gap=("gap", "mean"), max_gap=("gap", "max"))
              .reset_index())
    Path(str(out) + ".summary.json").write_text(summ.to_json(orient="records", indent=1), encoding="utf-8")
    print(summ.to_string())


if __name__ == "__main__":
    main()
