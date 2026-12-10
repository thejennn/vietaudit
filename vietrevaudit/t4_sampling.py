"""T4: chọn mẫu kiểm toán có ràng buộc trên VietRevAudit (tham lam, ILP, QAOA mô phỏng, ngẫu nhiên, MUS).

Dùng lại nguyên các bộ chọn của bài trọn luồng (revenue_audit.benchmark.e2e_tradeoff.run_selectors) và
bài toán SamplingProblem: chọn K giao dịch, tối đa m = 2 mỗi khách hàng, mỗi tháng có ứng viên phải có ít
nhất một mẫu, cực đại tổng điểm rủi ro. Điểm rủi ro là hạng phần trăm của từng bộ chấm điểm.

Quần thể: hóa đơn bán hàng có tên khách, số tiền dương, tập test_temporal (năm 2025 của công ty đã thấy).
Mỗi seed lấy ngẫu nhiên 70% quần thể, xếp theo điểm rủi ro, lấy danh sách ngắn n ứng viên đầu.

    ~/.venvs/revenue-audit/Scripts/python -m vietrevaudit.t4_sampling --data data/vietrevaudit_v3_S
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from revenue_audit.benchmark import e2e_tradeoff as E
from revenue_audit.sampling.metrics import optimality_gap

from .benchmark import rules
from .features import ALL, build, load

SIZES = [(8, 4), (12, 6), (16, 8), (50, 20), (200, 30), (None, 50)]
RANDOM_POOL_SIZES = [(8, 4), (12, 6), (16, 8), (20, 10)]
SCORERS = ("random", "rules", "iforest", "lgbm", "oracle")
QAOA_SCORERS = ("lgbm",)          # QAOA chỉ chạy với điểm của mô hình chính để giữ thời gian/bộ nhớ
QAOA_MAX_QUBITS = 24              # máy 7,3 GiB RAM; statevector 24 qubit khoảng 256 MB
SEEDS = (0, 1, 2, 3, 4)
SUBSAMPLE = 0.7


def scores_for(data: Path, seed: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    import lightgbm as lgb

    t = load(data)
    f = build(t)
    g = t["ground_truth"].set_index("invoice_id").loc[f["invoice_id"]].reset_index()
    inv = t["invoices"].set_index("invoice_id").loc[f["invoice_id"]].reset_index()
    y = g["is_error"].astype(str).str.lower().eq("true").to_numpy()
    split = g["split"].to_numpy()
    X = f[ALL].astype(float)
    tr, va = split == "train", split == "val"
    m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=10,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                           scale_pos_weight=float((~y[tr]).sum() / max(1, y[tr].sum())),
                           random_state=seed, verbose=-1)
    m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="average_precision",
          callbacks=[lgb.early_stopping(100, verbose=False)])
    rng = np.random.default_rng(10_000 + seed)
    sc = {
        "lgbm": m.predict_proba(X)[:, 1],
        "rules": rules(f).sum(axis=1).to_numpy() + 1e-3 * rng.random(len(f)),
        "iforest": -IsolationForest(n_estimators=300, random_state=seed).fit(X[tr]).score_samples(X),
        "random": rng.random(len(f)),
        "oracle": y + 0.01 * rng.random(len(f)),
    }
    frame = pd.DataFrame({
        "txn_id": f["invoice_id"], "customer_id": inv["customer_id"].astype(str),
        "month": inv["invoice_date"].str[:7], "amount_vnd": inv["amount_vnd"].astype(float),
        "y": y.astype(int), "error_code": g["code"], "split": split,
        "misstatement": g["misstatement_vnd"].astype(float).abs().fillna(0.0).to_numpy(),
        "retail": inv["retail"].astype(str).str.lower().eq("true"),
    })
    return frame, sc


def run(data: Path, seeds=SEEDS, qaoa: bool = True, log=print, sizes=None, random_pools=True) -> pd.DataFrame:
    sizes = SIZES if sizes is None else sizes
    E.QAOA_MAX_QUBITS = QAOA_MAX_QUBITS
    E.QAOA_MAX_N = 20  # cho phép thử n = 20; vượt QAOA_MAX_QUBITS thì bị bỏ qua và ghi lại
    rows = []
    for seed in seeds:
        frame, scores = scores_for(data, seed)
        pop = ((frame["split"] == "test_temporal") & ~frame["retail"] & (frame["amount_vnd"] > 0)).to_numpy()
        idx = frame.index[pop].to_series().sample(frac=SUBSAMPLE, random_state=seed).sort_values().to_numpy()
        sub = frame.loc[idx].reset_index(drop=True)
        total_errors = int(sub["y"].sum())
        for scorer in SCORERS:
            rank = E.to_rank(scores[scorer][idx])
            variants = [("top", n, k) for n, k in sizes]
            if scorer in QAOA_SCORERS and random_pools:  # danh sách ngắn ngẫu nhiên: ràng buộc khách/tháng thực sự ràng buộc
                variants += [("random", n, k) for n, k in RANDOM_POOL_SIZES]
            for variant, n, k in variants:
                if variant == "top":
                    problem = E.build_problem(sub, rank, n, k)
                else:
                    pick = np.random.default_rng(seed * 100 + n).choice(len(sub), size=n, replace=False)
                    problem = E.build_problem(sub.iloc[pick].reset_index(drop=True), rank[pick], None, k)
                with_q = qaoa and scorer in QAOA_SCORERS and problem.n <= E.QAOA_MAX_N
                res = E.run_selectors(problem, seed, with_q)
                ilp = res["ilp"][0]
                ilp_obj = ilp.objective if ilp is not None else None
                for sel, (r, note) in res.items():
                    row = dict(seed=seed, scorer=scorer, variant=variant, pool="all" if n is None else n, n=problem.n, K=k,
                               selector=sel, note=note, subsample_size=len(sub), subsample_errors=total_errors)
                    if r is not None:
                        chosen = set(r.candidate_ids)
                        row.update(feasible=r.feasible, objective=r.objective, runtime_s=r.runtime_s,
                                   gap=optimality_gap(r.objective, ilp_obj) if (ilp_obj and r.feasible) else None,
                                   errors_found=int(sub.loc[sub["txn_id"].isin(chosen), "y"].sum()),
                                   misstatement_share=float(sub.loc[sub["txn_id"].isin(chosen), "misstatement"].sum()
                                                            / max(1.0, sub["misstatement"].sum())),
                                   n_qubits=r.info.get("n_qubits"))
                    rows.append(row)
                q = res.get("qaoa", (None, ""))[0]
                log(f"[t4] seed={seed} scorer={scorer} {variant} n={problem.n} K={k}"
                    + (f" qaoa {q.runtime_s:.1f}s {q.info.get('n_qubits')}q feasible={q.feasible} "
                       f"gap={optimality_gap(q.objective, ilp_obj) if q.feasible and ilp_obj else None}" if q else ""),
                    flush=True)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> dict:
    ok = df.dropna(subset=["objective"])
    cells = []
    for (s, v, p, k, sel), x in ok.groupby(["scorer", "variant", "pool", "K", "selector"]):
        cells.append(dict(
            scorer=s, variant=v, pool=str(p), K=int(k), selector=sel, runs=int(len(x)),
            feasible_rate=round(float(x["feasible"].astype(bool).mean()), 3),
            mean_gap=None if x["gap"].isna().all() else round(float(x["gap"].mean()), 4),
            mean_errors_found=round(float(x["errors_found"].mean()), 2),
            mean_misstatement_share=round(float(x["misstatement_share"].mean()), 4),
            mean_runtime_s=round(float(x["runtime_s"].mean()), 3),
            qubits=None if x["n_qubits"].isna().all() else sorted({int(v) for v in x["n_qubits"].dropna()})))
    skipped = df[df["note"].astype(str).str.startswith("skipped")]
    return {"by_cell": cells,
            "qaoa_skipped": skipped[["seed", "scorer", "variant", "pool", "note"]].to_dict("records")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vietrevaudit_v3_S")
    ap.add_argument("--seeds", type=int, default=len(SEEDS))
    ap.add_argument("--no-qaoa", action="store_true")
    ap.add_argument("--large-k", action="store_true", help="chỉ cả quần thể với K = 50, 100, 200 (không QAOA)")
    ap.add_argument("--out", default="docs/paper/results/t4_sampling")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    if a.large_k:
        df = run(Path(a.data), SEEDS[: a.seeds], qaoa=False, sizes=[(None, 50), (None, 100), (None, 200)],
                 random_pools=False)
    else:
        df = run(Path(a.data), SEEDS[: a.seeds], qaoa=not a.no_qaoa)
    df.to_csv(a.out + ".csv", index=False)
    s = summarize(df)
    s["wall_s"] = round(time.perf_counter() - t0, 1)
    Path(a.out + ".summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wall_s", s["wall_s"])


if __name__ == "__main__":
    main()
