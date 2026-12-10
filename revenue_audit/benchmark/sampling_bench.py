"""Phase 5: benchmark chọn mẫu kiểm toán trên RevenueAudit-Bench v2 (Master Doc mục 7).

Lớp 1 (nghiệp vụ): random, MUS (đơn giản), top_value, top_risk.
Lớp 2 (thuật toán): greedy_by_risk, ILP (CP-SAT, nghiệm tham chiếu), QAOA (mô phỏng).

Pool ứng viên lấy từ scoring.risk (điểm rủi ro không dùng nhãn). Nhãn lỗi chỉ dùng ở đây để
tính recall lỗi (metrics.recall_at_k), không đưa vào chọn mẫu.

Hai thí nghiệm:
- large: pool ngẫu nhiên n = 200, 1000, 4000 (chỉ phương pháp cổ điển). Đo quy mô CP-SAT.
- qaoa:  pool ngẫu nhiên trong top-300 theo rủi ro, n = 8, 12, 16, 20, K = n//2, m = 2.
         Cùng cấu hình penalty/p với run_qaoa_scaling. Bài cần nhiều qubit hơn giới hạn của bộ
         mô phỏng bị ghi "skipped". --simulator chọn bộ mô phỏng QAOA: "aer" (mặc định) hoặc
         "diag" (statevector đường chéo trên GPU, xem sampling/qaoa_diag.py). Aer không chạy nổi
         26 qubit trên máy 7.3 GiB RAM trong thời gian hợp lý, nên n = 20 dùng "diag".

Cách dùng:
    python -m revenue_audit.benchmark.sampling_bench --exp large --out data/processed/sampling_large.csv
    python -m revenue_audit.benchmark.sampling_bench --exp qaoa  --out data/processed/sampling_qaoa.csv
    python -m revenue_audit.benchmark.sampling_bench --exp qaoa --simulator diag --seeds 10 --out data/processed/sampling_qaoa_diag.csv
    (thêm --resume vào lệnh trên nếu lần chạy trước bị ngắt: chỉ chạy các (n, seed) còn thiếu;
     --time-budget 300 chia lần chạy thành các lượt ngắn; --penalty và --pool đổi cấu hình,
     mỗi cấu hình dùng một --out riêng và được ghi lại trong file .config.json cạnh kết quả)
    python -m revenue_audit.benchmark.sampling_bench --summarize data/processed/sampling_large.csv data/processed/sampling_qaoa.csv

Không gộp file Aer và file diag vào cùng một lệnh --summarize: dòng của các phương pháp cổ điển
trùng nhau giữa hai file và sẽ bị đếm hai lần.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revenue_audit.sampling import InfeasibleError, SamplingProblem, solve_ilp
from revenue_audit.sampling.baselines import mus_sample, random_sample, top_risk, top_value
from revenue_audit.sampling.greedy import greedy_by_risk
from revenue_audit.sampling.metrics import optimality_gap, recall_at_k
from revenue_audit.sampling.qubo import build_qubo
from revenue_audit.scoring.risk import load_and_build

BENCH = Path("data/bench_v2")
LARGE_CFG = [  # (n, K, m, số seed pool)
    (200, 30, 3, 5),
    (1000, 50, 3, 5),
    (4000, 100, 3, 1),  # toàn bộ bộ bench, không có tính ngẫu nhiên ở pool
]
QAOA_N = [8, 12, 16, 20]
QAOA_SEEDS = {8: 10, 12: 5, 16: 3, 20: 3}  # ít seed ở n lớn vì Aer chậm; --seeds ghi đè
QAOA_PENALTY = 1.0
QAOA_P = 3
QAOA_MAXITER = 100
MAX_QUBITS = 26  # giới hạn mô phỏng Aer đo trên máy (xem run_qaoa_scaling)
# diag: 27 qubit cần ~2.2 GiB, vừa GPU 4 GiB của máy; 28 qubit (~4.4 GiB) thì không.
MAX_QUBITS_BY_SIMULATOR = {"aer": MAX_QUBITS, "diag": 27, "diag_fixed": 27}
TOP_POOL = 300
# Nguồn ứng viên của thí nghiệm qaoa: "top" = top-300 theo rủi ro (rủi ro gần như bằng nhau,
# 0.945-1.0); "all" = toàn bộ bộ bench như thí nghiệm large (dải rủi ro rộng).
POOL_MODES = ("top", "all")
ILP_TIME_LIMIT = 120.0
METHODS = ["random", "mus", "top_value", "top_risk", "greedy", "ilp", "qaoa"]


def _pool(report: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa report thành bảng ứng viên cho SamplingProblem (risk về [0,1], month YYYY-MM)."""
    df = report.merge(gt[["txn_id", "error_code"]], on="txn_id", how="left", validate="one_to_one")
    df["candidate_id"] = df["txn_id"]
    df["month"] = df["invoice_date"].astype(str).str[:7]
    df["risk_score"] = df["risk_score"].astype(float) / 100.0
    df["customer_id"] = df["customer_id"].astype(str)
    df["amount_vnd"] = df["amount_vnd"].astype(float)
    return df[["candidate_id", "customer_id", "month", "risk_score", "amount_vnd", "error_code"]]


def _run_classical(problem: SamplingProblem, seed: int) -> dict:
    """Trả về {method: (result|None, note)} cho các phương pháp cổ điển."""
    out: dict = {}
    out["random"] = (random_sample(problem, seed), "")
    out["mus"] = (mus_sample(problem, seed), "")
    out["top_value"] = (top_value(problem), "")
    out["top_risk"] = (top_risk(problem), "")
    out["greedy"] = (greedy_by_risk(problem), "")
    try:
        out["ilp"] = (solve_ilp(problem, time_limit_s=ILP_TIME_LIMIT), "")
    except InfeasibleError:
        out["ilp"] = (None, "ilp_infeasible")
    except RuntimeError as e:
        out["ilp"] = (None, f"ilp_not_optimal: {e}")
    return out


def _row(exp: str, n: int, K: int, m: int, seed: int, problem: SamplingProblem,
         method: str, res, note: str, ilp_obj: float | None) -> dict:
    base = {"exp": exp, "n": n, "K": K, "m": m, "seed": seed, "method": method}
    if res is None:
        return {**base, "feasible": np.nan, "objective": np.nan, "ilp_objective": ilp_obj,
                "optimality_gap": np.nan, "runtime_s": np.nan, "error_recall": np.nan,
                "errors_in_sample": np.nan, "months_covered": np.nan, "customers_covered": np.nan,
                "n_violations": np.nan, "status": note or "not run", "note": note,
                "violations": "", "n_qubits": np.nan, "simulator": "",
                "selection": "", "feasible_shot_fraction": np.nan,
                "minqubo_feasible": np.nan, "minqubo_gap": np.nan, "qaoa_params": ""}
    ids = res.candidate_ids
    recall = recall_at_k(problem, ids) if ids else np.nan
    idx = problem.indices_of(ids) if ids else []
    errs = int(sum(1 for i in idx if problem.error_code[i] is not None))
    gap = optimality_gap(res.objective, ilp_obj) if (ilp_obj is not None and res.feasible) else np.nan
    # Chỉ QAOA: kết quả của cách chọn "giá trị QUBO thấp nhất" trên cùng lần chạy, để so sánh.
    info = res.info
    minqubo_feasible = info.get("min_qubo_feasible", np.nan)
    minqubo_gap = (optimality_gap(info["min_qubo_objective"], ilp_obj)
                   if (ilp_obj is not None and minqubo_feasible is True) else np.nan)
    params = info.get("optimal_point")
    return {**base, "feasible": bool(res.feasible), "objective": res.objective,
            "ilp_objective": ilp_obj if ilp_obj is not None else np.nan,
            "optimality_gap": gap, "runtime_s": res.runtime_s, "error_recall": recall,
            "errors_in_sample": errs,
            "months_covered": len({problem.months[i] for i in idx}) if idx else 0,
            "customers_covered": len({problem.customer_ids[i] for i in idx}) if idx else 0,
            "n_violations": len(res.violations), "status": "ok", "note": note,
            "violations": "; ".join(res.violations),
            # Chỉ QAOA có hai trường này (số qubit của QUBO và bộ mô phỏng đã dùng).
            "n_qubits": info.get("n_qubits", np.nan), "simulator": info.get("simulator", ""),
            "selection": info.get("selection", ""),
            "feasible_shot_fraction": info.get("feasible_shot_fraction", np.nan),
            "minqubo_feasible": minqubo_feasible, "minqubo_gap": minqubo_gap,
            "qaoa_params": json.dumps(params) if params is not None else ""}


def run_large(pool: pd.DataFrame) -> list[dict]:
    rows = []
    for n, K, m, n_seeds in LARGE_CFG:
        for seed in range(n_seeds):
            sub = pool if n == len(pool) else pool.sample(n=n, random_state=seed).reset_index(drop=True)
            problem = SamplingProblem.from_frame(sub, k=K, m=m)
            print(f"[large] n={n} K={K} seed={seed}", flush=True)
            results = _run_classical(problem, seed)
            ilp_res = results["ilp"][0]
            ilp_obj = ilp_res.objective if ilp_res is not None else None
            for method in METHODS[:-1]:  # qaoa không chạy ở thí nghiệm large
                res, note = results[method]
                rows.append(_row("large", n, K, m, seed, problem, method, res, note, ilp_obj))
    return rows


_SIMULATOR_LABEL_PREFIX = {"aer": "qiskit-aer", "diag": "diagonal statevector",
                           "diag_fixed": "diagonal statevector"}


def _check_config(path: Path, config: dict, resume: bool) -> None:
    """Ghi cấu hình của lần chạy cạnh file tạm; khi resume thì từ chối nếu cấu hình đã khác.

    File tạm sinh trước khi có cơ chế này không có file cấu hình: khi đó chỉ ghi mới.
    """
    if resume and path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old != config:
            raise SystemExit(f"--resume với cấu hình khác lần chạy trước.\n  cũ:  {old}\n  mới: {config}")
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_partial(partial_path: str, simulator: str) -> tuple[list[dict], set]:
    """Đọc file tạm của lần chạy bị ngắt: trả về (các dòng đã có, tập (n, seed) đã xong)."""
    path = Path(partial_path)
    if not path.exists():
        return [], set()
    prev = pd.read_csv(path)
    labels = prev.loc[prev["method"] == "qaoa", "simulator"].dropna() if "simulator" in prev.columns else []
    for label in set(labels):
        same_family = label.startswith(_SIMULATOR_LABEL_PREFIX[simulator])
        same_noise = ("fixed shot noise" in label) == (simulator == "diag_fixed")
        if not (same_family and same_noise):
            raise ValueError(
                f"{path} chứa kết quả của bộ mô phỏng khác ({label!r}); không nối với "
                f"--simulator {simulator}. Dùng --out khác hoặc bỏ --resume."
            )
    done = set(zip(prev["n"].astype(int), prev["seed"].astype(int)))
    print(f"[qaoa] resume: giữ {len(done)} bài đã có trong {path}", flush=True)
    return prev.to_dict("records"), done


def run_qaoa(pool: pd.DataFrame, ns: list[int] | None = None,
             partial_path: str = "data/processed/_sampling_qaoa_partial.csv",
             simulator: str = "aer", n_seeds: int | None = None,
             penalty: float = QAOA_PENALTY, resume: bool = False,
             pool_mode: str = "top", time_budget_s: float | None = None,
             selection: str = "feasible_first") -> list[dict]:
    """`n_seeds` ghi đè QAOA_SEEDS (cùng số seed cho mọi n). Seed s luôn cho cùng một bài.

    `penalty` không đổi dữ liệu của bài hay số qubit, chỉ đổi hệ số phạt trong QUBO.
    `resume=True` giữ các dòng đã có trong `partial_path` và chỉ chạy các (n, seed) còn thiếu;
    dùng khi lần chạy trước bị ngắt giữa chừng. Phải gọi lại với đúng cấu hình cũ.
    `pool_mode` chọn nguồn ứng viên (xem POOL_MODES).
    `time_budget_s`: không bắt đầu bài mới khi đã chạy quá ngần này giây; trả về phần đã xong
    để lần gọi sau (resume=True) chạy tiếp. Bài đang chạy dở vẫn được chạy hết.
    `selection`: cách chọn nghiệm QAOA từ các shot cuối (xem solve_qaoa).
    """
    from revenue_audit.sampling.qaoa import solve_qaoa

    if pool_mode not in POOL_MODES:
        raise ValueError(f"pool_mode phải thuộc {POOL_MODES}, nhận được {pool_mode!r}")
    max_qubits = MAX_QUBITS_BY_SIMULATOR[simulator]
    if pool_mode == "top":
        base = pool.sort_values("risk_score", ascending=False).head(TOP_POOL).reset_index(drop=True)
    else:
        base = pool.reset_index(drop=True)
    print(f"[qaoa] simulator={simulator} penalty={penalty} p={QAOA_P} maxiter={QAOA_MAXITER} "
          f"pool={pool_mode} selection={selection} seeds={n_seeds or QAOA_SEEDS}", flush=True)
    rows, done = _load_partial(partial_path, simulator) if resume else ([], set())
    t_start = time.perf_counter()
    for n in (ns or QAOA_N):
        K, m = n // 2, 2
        for seed in range(n_seeds or QAOA_SEEDS[n]):
            if (n, seed) in done:
                continue
            if time_budget_s is not None and time.perf_counter() - t_start > time_budget_s:
                print(f"[qaoa] hết {time_budget_s:.0f} giây của lượt này, dừng trước n={n} seed={seed}",
                      flush=True)
                return rows
            sub = base.sample(n=n, random_state=seed).reset_index(drop=True)
            problem = SamplingProblem.from_frame(sub, k=K, m=m)
            _, qubo = build_qubo(problem, penalty)
            nq = qubo.get_num_binary_vars()
            if nq > max_qubits:
                print(f"[qaoa] n={n} seed={seed}: SKIP {nq} qubit > {max_qubits}", flush=True)
                note = f"skipped: {nq} qubit > giới hạn {max_qubits}"
                for method in METHODS:
                    rows.append(_row("qaoa", n, K, m, seed, problem, method, None, note, None))
                continue
            print(f"[qaoa] n={n} seed={seed} qubits={nq}", flush=True)
            results = _run_classical(problem, seed)
            ilp_res = results["ilp"][0]
            ilp_obj = ilp_res.objective if ilp_res is not None else None
            try:
                q = solve_qaoa(problem, reps=QAOA_P, penalty=penalty, maxiter=QAOA_MAXITER,
                               max_qubits=max_qubits, seed=seed, simulator=simulator,
                               selection=selection)
                results["qaoa"] = (q, "")
            except MemoryError as e:
                # Thiếu bộ nhớ ở một bài không làm hỏng các seed khác; ghi rõ lý do.
                print(f"[qaoa] n={n} seed={seed}: thiếu bộ nhớ: {e}", flush=True)
                results["qaoa"] = (None, f"qaoa_out_of_memory: {e}")
            for method in METHODS:
                res, note = results[method]
                rows.append(_row("qaoa", n, K, m, seed, problem, method, res, note, ilp_obj))
            pd.DataFrame(rows).to_csv(partial_path, index=False)
    return rows


def summarize(paths: list[Path]) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    # File cũ (trước khi có --simulator) không có hai cột này.
    if "simulator" not in df.columns:
        df["simulator"] = ""
    for col in ("n_qubits", "feasible_shot_fraction", "minqubo_feasible", "minqubo_gap"):
        if col not in df.columns:
            df[col] = np.nan
    df["simulator"] = df["simulator"].fillna("")
    rows = []
    # Tách theo bộ mô phỏng để không bao giờ trộn kết quả QAOA của hai bộ vào một dòng.
    for (exp, n, method, simulator), g in df.groupby(["exp", "n", "method", "simulator"], sort=True):
        ok = g[g["status"] == "ok"]
        feas = ok[ok["feasible"].astype(bool)]
        qubits = pd.to_numeric(ok["n_qubits"], errors="coerce").dropna()
        minqubo = ok["minqubo_feasible"].dropna()

        def ms(s):
            s = pd.to_numeric(s, errors="coerce").dropna()
            if s.empty:
                return "n/a"
            return f"{s.mean():.4f} ± {s.std(ddof=1):.4f}" if len(s) > 1 else f"{s.mean():.4f}"

        rows.append({
            "exp": exp, "n": n, "method": method, "runs": len(g), "ok": len(ok),
            "not_ok": len(g) - len(ok),
            "feasibility": round(float(ok["feasible"].astype(bool).mean()), 3) if len(ok) else np.nan,
            "gap_feasible": ms(feas["optimality_gap"]),
            "error_recall": ms(ok["error_recall"]),
            "months_covered": ms(ok["months_covered"]),
            "customers_covered": ms(ok["customers_covered"]),
            "runtime_s": ms(ok["runtime_s"]),
            "qubits": f"{int(qubits.min())}-{int(qubits.max())}" if len(qubits) else "",
            # Ba cột dưới chỉ có ở QAOA: tỉ lệ shot khả thi, và kết quả của cách chọn
            # "giá trị QUBO thấp nhất" trên cùng các lần chạy (tỉ lệ khả thi, gap khi khả thi).
            "feasible_shots": ms(ok["feasible_shot_fraction"]),
            "minqubo_feasibility": (round(float(minqubo.astype(bool).mean()), 3) if len(minqubo) else np.nan),
            "minqubo_gap": ms(ok["minqubo_gap"]),
            "simulator": simulator,
        })
    return pd.DataFrame(rows)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=["large", "qaoa"])
    p.add_argument("--bench", default=str(BENCH))
    p.add_argument("--out", type=Path)
    p.add_argument("--summarize", nargs="+", type=Path)
    p.add_argument("--n", nargs="+", type=int, help="chỉ chạy các n này (mặc định QAOA_N)")
    p.add_argument("--simulator", choices=sorted(MAX_QUBITS_BY_SIMULATOR), default="aer",
                   help="bộ mô phỏng QAOA (mặc định aer)")
    p.add_argument("--seeds", type=int, help="số seed cho mỗi n ở thí nghiệm qaoa (mặc định QAOA_SEEDS)")
    p.add_argument("--penalty", type=float, default=QAOA_PENALTY,
                   help=f"hệ số phạt QUBO ở thí nghiệm qaoa (mặc định {QAOA_PENALTY})")
    p.add_argument("--resume", action="store_true",
                   help="tiếp tục lần chạy qaoa bị ngắt: giữ các (n, seed) đã có trong file tạm của --out")
    p.add_argument("--pool", choices=POOL_MODES, default="top",
                   help="nguồn ứng viên của thí nghiệm qaoa: top-300 theo rủi ro (mặc định) hoặc toàn bộ bench")
    p.add_argument("--time-budget", type=float,
                   help="số giây tối đa trước khi ngừng nhận bài mới ở thí nghiệm qaoa; chạy tiếp bằng --resume")
    p.add_argument("--selection", choices=["feasible_first", "min_qubo"], default="feasible_first",
                   help="cách chọn nghiệm QAOA từ các shot cuối (mặc định: tập khả thi tốt nhất, "
                        "không có thì lấy giá trị QUBO thấp nhất)")
    args = p.parse_args()

    if args.summarize:
        print(summarize(args.summarize).to_string(index=False))
        return
    if not args.exp or not args.out:
        p.error("cần --exp và --out, hoặc --summarize")

    bench = Path(args.bench)
    report = load_and_build(bench)
    gt = pd.read_csv(bench / "ground_truth.csv", dtype=str)
    gt["error_code"] = gt["error_code"].where(gt["is_error"].str.lower().eq("true"))
    pool = _pool(report, gt)
    if args.exp == "large":
        rows = run_large(pool)
    else:
        # File tạm đặt theo tên --out, để hai lần chạy với --out khác nhau không ghi đè nhau.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        partial = args.out.with_name(f"_{args.out.stem}_partial.csv")
        config = {"exp": "qaoa", "simulator": args.simulator, "penalty": args.penalty, "p": QAOA_P,
                  "maxiter": QAOA_MAXITER, "pool": args.pool, "selection": args.selection,
                  "bench": bench.as_posix()}
        _check_config(partial.with_suffix(".config.json"), config, args.resume)
        rows = run_qaoa(pool, args.n, str(partial), args.simulator, args.seeds, args.penalty,
                        resume=args.resume, pool_mode=args.pool, time_budget_s=args.time_budget,
                        selection=args.selection)
        expected = {(n, s) for n in (args.n or QAOA_N) for s in range(args.seeds or QAOA_SEEDS[n])}
        rows = [r for r in rows if (int(r["n"]), int(r["seed"])) in expected]
        missing = expected - {(int(r["n"]), int(r["seed"])) for r in rows}
        if missing:
            print(f"CHƯA XONG: còn {len(missing)} bài chưa chạy {sorted(missing)}. "
                  f"Chạy lại lệnh này với --resume; kết quả tạm ở {partial}.")
            return
        args.out.with_suffix(".config.json").write_text(
            json.dumps({**config, "instances": len(expected)}, ensure_ascii=False, indent=2), encoding="utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False, float_format="%.6f")
    print(f"ok: {args.out} ({len(rows)} dòng)")


if __name__ == "__main__":
    main()
