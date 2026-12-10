"""Hiệu chỉnh trọng số Risk Score trên RevenueAudit-Bench v2 (Master Doc mục 5.5).

Quy trình:
1. Tính 7 tín hiệu (không nhãn) bằng scoring.risk.build_features.
2. Học hệ số logistic CHỈ trên split 'train'.
3. Đánh giá trên 'val', 'test', 'yearend' (không dùng để chỉnh trọng số).
4. Ghi scoring/weights.json và data/processed/risk_calibration_bench_v2.json.

Module này đọc nhãn nên nằm trong benchmark/, không nằm trong scoring/.

Cách dùng:
    python -m revenue_audit.benchmark.calibrate_risk --bench data/bench_v2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from revenue_audit.scoring.risk import FEATURES, MODEL_VERSION, WEIGHTS_PATH, build_features

TOP_K = 100  # số giao dịch ưu tiên để đo precision@K


def _load(bench_dir: Path) -> pd.DataFrame:
    t = pd.read_csv(bench_dir / "transactions.csv", dtype=str)
    t["amount_vnd"] = t["amount_vnd"].astype(float)
    dn = pd.read_csv(bench_dir / "delivery_notes.csv", dtype=str)
    led = pd.read_csv(bench_dir / "ledger_entries.csv", dtype=str)
    feats = build_features(t, dn, led)
    gt = pd.read_csv(bench_dir / "ground_truth.csv", dtype=str)
    gt["y"] = gt["is_error"].str.lower().eq("true").astype(int)
    return feats.merge(gt[["txn_id", "y", "split"]], on="txn_id", validate="one_to_one")


def _metrics(y: np.ndarray, score: np.ndarray) -> dict:
    out = {"n": int(len(y)), "errors": int(y.sum())}
    if 0 < y.sum() < len(y):
        out["auc"] = round(float(roc_auc_score(y, score)), 4)
    k = min(TOP_K, len(y))
    top = y[np.argsort(-score)[:k]]
    out[f"precision@{k}"] = round(float(top.mean()), 4) if k else None
    out[f"errors_in_top{k}"] = int(top.sum())
    # Recall@K: số lỗi bắt được trong K ưu tiên trên tổng số lỗi. Đọc chỉ số này cùng precision@K,
    # vì precision@K bị chặn bởi số lỗi thật khi split có ít lỗi hơn K.
    out[f"recall@{k}"] = round(float(top.sum() / y.sum()), 4) if y.sum() else None
    return out


def calibrate(bench_dir: Path) -> tuple[dict, dict]:
    m = _load(Path(bench_dir))
    x = m[FEATURES].to_numpy()
    train = (m["split"] == "train").to_numpy()

    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000)
    clf.fit(x[train], m.loc[train, "y"].to_numpy())
    weights = {
        "model_version": MODEL_VERSION,
        "fit_split": "train",
        "intercept": round(float(clf.intercept_[0]), 6),
        "weights": {k: round(float(c), 6) for k, c in zip(FEATURES, clf.coef_[0])},
        "note": "Hệ số logistic trên tín hiệu [0,1]. Fit trên train, không dùng nhãn val/test/yearend.",
    }

    z = clf.decision_function(x)
    score = 100.0 / (1.0 + np.exp(-z))
    report = {"weights": weights, "by_split": {}}
    for split in ["train", "val", "test", "yearend"]:
        mask = (m["split"] == split).to_numpy()
        report["by_split"][split] = _metrics(m.loc[mask, "y"].to_numpy(), score[mask])
    return report, weights


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bench", default="data/bench_v2")
    p.add_argument("--out", default="data/processed/risk_calibration_bench_v2.json")
    args = p.parse_args()

    report, weights = calibrate(Path(args.bench))
    WEIGHTS_PATH.write_text(json.dumps(weights, ensure_ascii=False, indent=2), encoding="utf-8")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
