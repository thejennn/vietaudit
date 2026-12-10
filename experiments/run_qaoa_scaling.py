"""Xu hướng QAOA theo quy mô n (8, 12, 16, 20), 10 seed mỗi n, so với ILP cùng dữ liệu.

Cấu hình penalty / p lấy từ results/penalty_sweep.csv (xem --penalty, --p). Giới hạn qubit
là MAX_QUBITS; ứng viên vượt giới hạn được ghi thành dòng "skipped" với lý do, KHÔNG tự
giảm n. Mọi seed có cùng dữ liệu với ILP (make_instance(n, seed)).

Ghi: results/qaoa_scaling.csv (từng seed) và results/qaoa_scaling_summary.csv (mean ± std).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from _instances import make_instance  # noqa: E402
from revenue_audit.sampling import InfeasibleError, solve_ilp  # noqa: E402
from revenue_audit.sampling.metrics import optimality_gap  # noqa: E402
from revenue_audit.sampling.qaoa import solve_qaoa  # noqa: E402
from revenue_audit.sampling.qubo import build_qubo  # noqa: E402

N_LIST = [8, 12, 16, 20]
SEEDS = list(range(10))
MAXITER = 100
MAX_QUBITS = 26  # đo trên máy: 25 qubit chạy ~150 s; 28+ qubit vượt RAM 7.3 GiB của máy


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--penalty", type=float, required=True)
    parser.add_argument("--p", type=int, required=True)
    parser.add_argument("--n", type=int, nargs="+", default=N_LIST)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "qaoa_scaling.csv"
    # Giữ dòng của các n không chạy lần này (cho phép chạy từng n riêng, ví dụ khi thiếu RAM).
    rows = []
    if csv_path.exists():
        prev = pd.read_csv(csv_path)
        rows = prev[~prev["n"].isin(args.n)].to_dict("records")
    for n in args.n:
        # Đúng 10 seed đã định trước (SEEDS) cho mỗi n, không thay thế seed nào.
        # Seed mà ILP báo không khả thi được ghi với ilp_feasible=False và bị loại khỏi
        # thống kê gap; QAOA không chạy trên các seed này.
        for seed in SEEDS:
            problem = make_instance(n, seed)
            _, qubo = build_qubo(problem, args.penalty)
            n_qubits = qubo.get_num_binary_vars()
            base = {
                "n": n, "seed": seed, "penalty": args.penalty, "p": args.p, "qubits": n_qubits,
                "ilp_feasible": np.nan, "feasible": np.nan, "objective": np.nan,
                "ilp_objective": np.nan, "optimality_gap": np.nan, "depth": np.nan,
                "runtime_s": np.nan, "n_optimizer_calls": np.nan,
            }
            if n_qubits > MAX_QUBITS:
                print(f"n={n} seed={seed}: SKIP, {n_qubits} qubit > {MAX_QUBITS}", flush=True)
                rows.append({**base, "status": f"skipped: {n_qubits} qubit > giới hạn {MAX_QUBITS}"})
            else:
                try:
                    ilp = solve_ilp(problem)
                except InfeasibleError:
                    print(f"n={n} seed={seed}: ILP không khả thi, loại khỏi thống kê gap", flush=True)
                    rows.append({**base, "ilp_feasible": False, "status": "excluded: ILP infeasible"})
                else:
                    res = solve_qaoa(
                        problem, reps=args.p, penalty=args.penalty, maxiter=MAXITER,
                        max_qubits=MAX_QUBITS, seed=seed,
                    )
                    gap = optimality_gap(res.objective, ilp.objective)
                    rows.append({
                        **base, "ilp_feasible": True, "feasible": res.feasible,
                        "objective": res.objective, "ilp_objective": ilp.objective,
                        "optimality_gap": gap, "qubits": res.info["n_qubits"],
                        "depth": res.info["depth"], "runtime_s": res.runtime_s,
                        "n_optimizer_calls": res.info["optimizer_evals"], "status": "ok",
                    })
                    print(f"n={n} seed={seed} feas={res.feasible} gap={gap:.4f} qubits={res.info['n_qubits']} "
                          f"depth={res.info['depth']} t={res.runtime_s:.1f}s", flush=True)
            pd.DataFrame(rows).sort_values(["n", "seed"]).to_csv(csv_path, index=False, float_format="%.6f")

    df = pd.DataFrame(rows).sort_values(['n', 'seed'])
    summary = []
    for n, g in df.groupby("n", sort=True):
        ok = g[g["status"] == "ok"]
        n_seeds = len(g)
        n_ilp_infeas = int((g["status"] == "excluded: ILP infeasible").sum())
        n_skipped = int(g["status"].astype(str).str.startswith("skipped").sum())
        if ok.empty:
            summary.append({
                "n": n, "seeds": n_seeds, "valid_instances": 0, "ilp_infeasible": n_ilp_infeas,
                "skipped_qubit_limit": n_skipped, "feasibility_rate": np.nan,
                "gap_mean_pm_std": "n/a", "gap_feasible_only_mean_pm_std": "n/a",
                "qubits": int(g["qubits"].min()) if n_skipped else np.nan,
                "depth_mean_pm_std": "n/a", "runtime_s_mean_pm_std": "n/a",
            })
            continue

        def ms(s):
            s = s.astype(float)
            return f"{s.mean():.4f} ± {s.std(ddof=1):.4f}" if len(s) > 1 else f"{s.mean():.4f}"

        feas = ok[ok["feasible"].astype(bool)]
        summary.append({
            "n": n, "seeds": n_seeds, "valid_instances": len(ok), "ilp_infeasible": n_ilp_infeas,
            "skipped_qubit_limit": n_skipped,
            "feasibility_rate": float(ok["feasible"].astype(bool).mean()),
            "gap_mean_pm_std": ms(ok["optimality_gap"]),
            "gap_feasible_only_mean_pm_std": ms(feas["optimality_gap"]) if len(feas) else "no feasible run",
            "qubits": f"{int(ok['qubits'].min())}-{int(ok['qubits'].max())}",
            "depth_mean_pm_std": ms(ok["depth"]),
            "runtime_s_mean_pm_std": ms(ok["runtime_s"]),
        })
    sdf = pd.DataFrame(summary)
    sdf.to_csv(args.out_dir / "qaoa_scaling_summary.csv", index=False)
    print(sdf.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()