"""Quét penalty x p cho QAOA (mô phỏng cổ điển, Aer) so với ILP trên cùng một bài toán.

Cố định: data seed = solver seed = 0, maxiter = 100. Mỗi dòng của results/penalty_sweep.csv
là một lần chạy QAOA. Gap = (ILP - QAOA) / ILP trên hàm mục tiêu gốc; với nghiệm
không khả thi, gap chỉ để tham khảo vì nghiệm đó vi phạm ràng buộc.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from _instances import make_instance  # noqa: E402
from revenue_audit.sampling import solve_ilp  # noqa: E402
from revenue_audit.sampling.metrics import optimality_gap  # noqa: E402
from revenue_audit.sampling.qaoa import solve_qaoa  # noqa: E402

PENALTIES = [0.5, 1, 2, 5, 10, 20]
REPS = [1, 2, 3]
N_LIST = [8, 12]
SEED = 0
MAXITER = 100
MAX_QUBITS = 26  # n=12 có 21-25 qubit tùy seed; xem README trong báo cáo về giới hạn RAM


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, nargs="+", default=N_LIST)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "penalty_sweep.csv")
    args = parser.parse_args()

    rows = []
    for n in args.n:
        problem = make_instance(n, SEED)
        ilp = solve_ilp(problem)
        print(f"n={n} ILP obj={ilp.objective:.4f} ({ilp.runtime_s:.2f}s)", flush=True)
        for penalty in PENALTIES:
            for p in REPS:
                res = solve_qaoa(
                    problem, reps=p, penalty=float(penalty), maxiter=MAXITER,
                    max_qubits=MAX_QUBITS, seed=SEED,
                )
                gap = optimality_gap(res.objective, ilp.objective)
                row = {
                    "n": n,
                    "penalty": penalty,
                    "p": p,
                    "seed": SEED,
                    "feasible": res.feasible,
                    "objective": res.objective,
                    "ilp_objective": ilp.objective,
                    "optimality_gap": gap,
                    "qubits": res.info["n_qubits"],
                    "depth": res.info["depth"],
                    "runtime_s": res.runtime_s,
                    "n_optimizer_calls": res.info["optimizer_evals"],
                }
                rows.append(row)
                print(
                    f"n={n} pen={penalty} p={p} feas={res.feasible} obj={res.objective:.4f} "
                    f"gap={gap:.4f} depth={row['depth']} t={res.runtime_s:.1f}s "
                    f"evals={row['n_optimizer_calls']} viol={res.violations[:2]}",
                    flush=True,
                )
        # Ghi tiến độ sau mỗi n để không mất kết quả nếu tiến trình bị dừng.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.6f")

    print(f"Đã ghi {len(rows)} dòng vào {args.out}", flush=True)


if __name__ == "__main__":
    main()