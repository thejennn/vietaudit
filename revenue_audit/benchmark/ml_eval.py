"""Chấm mô hình học máy trên RevenueAudit-Bench v2 và so với rule (EXP-ML).

Câu hỏi chính: mô hình học trên biến thể lỗi A (tập train) có bắt được biến thể B chưa từng thấy
(tập test và year-end) không?

Năm phương án, chấm trên cùng các tập:
- rule:          có ít nhất một tín hiệu của rule engine (không học gì).
- risk_score:    điểm rủi ro hiện có (logistic trên 7 tín hiệu, gồm cả rule), trọng số học trên train.
- iforest:       Isolation Forest không nhãn trên đặc trưng thô, fit trên train ("chỉ ML, không nhãn").
- lgbm_raw:      LightGBM có nhãn trên đặc trưng thô ("chỉ ML, có nhãn").
- lgbm_raw_rule: LightGBM trên đặc trưng thô cộng 3 cờ rule ("rule + ML").

Chỉ số theo từng tập (val = biến thể A đã thấy; test, yearend = biến thể B chưa thấy):
AUROC, average precision, precision@K và recall@K (K = 100 hoặc cỡ tập nếu nhỏ hơn), và
precision / recall / F1 tại ngưỡng chọn trên val (ngưỡng cho F1 cao nhất trên val, áp nguyên cho
các tập khác). Recall theo từng kiểu lỗi con lấy tại cùng ngưỡng đó.

Module này đọc nhãn nên nằm trong benchmark/.

Cách dùng:
    python -m revenue_audit.benchmark.ml_eval --bench data/bench_v2 --out data/processed/ml_eval_bench_v2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from revenue_audit.ml.features import ML_FEATURES, build_ml_features
from revenue_audit.rules.engine import SIGNAL_CATALOG, run_rules
from revenue_audit.scoring.risk import build_report, load_weights

SEEDS = (0, 1, 2, 3, 4)
TOP_K = 100
EVAL_SPLITS = ("val", "test", "yearend")
RULE_FAMILIES = {"rule_exi": "REV-EXI-01", "rule_cut": "REV-CUT-01", "rule_dup": "REV-DUP-01"}
MODELS = ("rule", "risk_score", "iforest", "lgbm_raw", "lgbm_raw_rule")
LGBM_PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=5,
                   subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                   verbose=-1)


def load_frame(bench_dir: Path) -> pd.DataFrame:
    """Một dòng mỗi giao dịch: đặc trưng thô, cờ rule, điểm rủi ro, nhãn, tập và kiểu lỗi con."""
    bench_dir = Path(bench_dir)
    t = pd.read_csv(bench_dir / "transactions.csv", dtype=str)
    t["amount_vnd"] = t["amount_vnd"].astype(float)
    dn = pd.read_csv(bench_dir / "delivery_notes.csv", dtype=str)
    led = pd.read_csv(bench_dir / "ledger_entries.csv", dtype=str)

    frame = build_ml_features(t, dn, led)
    flags = run_rules(t, dn, led)
    for family, code in RULE_FAMILIES.items():
        cols = [s for s, c in SIGNAL_CATALOG.items() if c == code]
        frame[family] = flags[cols].any(axis=1).astype(float).to_numpy()
    frame["rule"] = frame[list(RULE_FAMILIES)].max(axis=1)
    risk = build_report(t, dn, led, load_weights())[["txn_id", "risk_score"]]
    frame = frame.merge(risk, on="txn_id", how="left", validate="one_to_one")

    gt = pd.read_csv(bench_dir / "ground_truth.csv", dtype=str)
    gt["y"] = gt["is_error"].str.lower().eq("true").astype(int)
    frame = frame.merge(gt[["txn_id", "y", "split", "error_code", "variant"]], on="txn_id", validate="one_to_one")
    manifest = json.loads((bench_dir / "manifest.json").read_text(encoding="utf-8"))
    frame["subtype"] = frame["txn_id"].map(manifest.get("error_subtypes", {}))
    return frame


def ranking_metrics(y: np.ndarray, score: np.ndarray, k: int = TOP_K) -> dict:
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    out = {"n": int(len(y)), "errors": int(y.sum())}
    if 0 < y.sum() < len(y):
        out["auc"] = float(roc_auc_score(y, score))
        out["average_precision"] = float(average_precision_score(y, score))
    k = min(k, len(y))
    top = y[np.argsort(-score, kind="stable")[:k]]
    out["k"] = int(k)
    out["precision_at_k"] = float(top.mean()) if k else float("nan")
    out["recall_at_k"] = float(top.sum() / y.sum()) if y.sum() else float("nan")
    return out


def prf(y: np.ndarray, pred: np.ndarray) -> dict:
    y = np.asarray(y).astype(bool)
    pred = np.asarray(pred).astype(bool)
    tp = int((y & pred).sum())
    precision = tp / int(pred.sum()) if pred.sum() else float("nan")
    recall = tp / int(y.sum()) if y.sum() else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "flagged": int(pred.sum())}


def best_f1_threshold(y: np.ndarray, score: np.ndarray) -> float:
    """Ngưỡng (score >= ngưỡng là cảnh báo) cho F1 cao nhất; hòa thì lấy ngưỡng cao hơn."""
    best_t, best_f = float(np.max(score)), -1.0
    for t in np.unique(score)[::-1]:
        f = prf(y, score >= t)["f1"]
        if f > best_f:
            best_t, best_f = float(t), f
    return best_t


def model_scores(frame: pd.DataFrame, seed: int) -> dict[str, np.ndarray]:
    """Điểm của từng phương án cho mọi dòng. Mô hình chỉ được fit trên tập train."""
    from lightgbm import LGBMClassifier

    train = (frame["split"] == "train").to_numpy()
    y = frame["y"].to_numpy()
    raw = frame[ML_FEATURES]
    raw_rule = frame[ML_FEATURES + list(RULE_FAMILIES)]
    scores = {"rule": frame["rule"].to_numpy(), "risk_score": frame["risk_score"].to_numpy()}

    iso = IsolationForest(n_estimators=200, random_state=seed).fit(raw[train])
    scores["iforest"] = -iso.score_samples(raw)

    for name, x in (("lgbm_raw", raw), ("lgbm_raw_rule", raw_rule)):
        clf = LGBMClassifier(random_state=seed, **LGBM_PARAMS).fit(x[train], y[train])
        scores[name] = clf.predict_proba(x)[:, 1]
        if name == "lgbm_raw":
            gain = clf.booster_.feature_importance(importance_type="gain")
            scores["_importance"] = dict(zip(ML_FEATURES, (gain / gain.sum()).tolist()))
    return scores


def evaluate(frame: pd.DataFrame, seeds=SEEDS) -> dict:
    y = frame["y"].to_numpy()
    masks = {s: (frame["split"] == s).to_numpy() for s in EVAL_SPLITS}
    unseen = masks["test"] | masks["yearend"]
    subtypes = sorted(frame.loc[unseen & (y == 1), "subtype"].dropna().unique())

    per_seed = []
    for seed in seeds:
        scores = model_scores(frame, seed)
        run = {"importance": scores.pop("_importance")}
        for name, score in scores.items():
            threshold = best_f1_threshold(y[masks["val"]], score[masks["val"]])
            pred = score >= threshold
            entry = {"threshold": threshold}
            for split, m in masks.items():
                entry[split] = {**ranking_metrics(y[m], score[m]), **prf(y[m], pred[m])}
            entry["subtype_recall"] = {
                st: float(pred[(frame["subtype"] == st).to_numpy() & unseen].mean()) for st in subtypes
            }
            run[name] = entry
        per_seed.append(run)

    report = {"seeds": list(seeds), "features": ML_FEATURES, "lgbm_params": LGBM_PARAMS,
              "splits": {s: {"n": int(m.sum()), "errors": int(y[m].sum())} for s, m in masks.items()},
              "train": {"n": int((frame["split"] == "train").sum()),
                        "errors": int(y[(frame["split"] == "train").to_numpy()].sum())},
              "subtype_counts": {st: int(((frame["subtype"] == st).to_numpy() & unseen).sum()) for st in subtypes},
              "models": {}}
    keys = ("auc", "average_precision", "precision_at_k", "recall_at_k", "precision", "recall", "f1", "flagged")
    for name in MODELS:
        agg = {}
        for split in EVAL_SPLITS:
            agg[split] = {"k": per_seed[0][name][split]["k"]}
            for key in keys:
                vals = np.array([r[name][split].get(key, np.nan) for r in per_seed], dtype=float)
                agg[split][key] = {"mean": float(np.nanmean(vals)), "sd": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0}
        agg["subtype_recall"] = {
            st: {"mean": float(np.mean([r[name]["subtype_recall"][st] for r in per_seed])),
                 "min": float(np.min([r[name]["subtype_recall"][st] for r in per_seed])),
                 "max": float(np.max([r[name]["subtype_recall"][st] for r in per_seed]))}
            for st in subtypes
        }
        report["models"][name] = agg
    imp = pd.DataFrame([r["importance"] for r in per_seed]).mean().sort_values(ascending=False)
    report["lgbm_raw_feature_importance"] = {k: float(v) for k, v in imp.items()}
    return report


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", default="data/bench_v2")
    p.add_argument("--out", default="data/processed/ml_eval_bench_v2.json")
    args = p.parse_args()

    report = evaluate(load_frame(Path(args.bench)))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("train:", report["train"], "| tập chấm:", report["splits"])
    for split in EVAL_SPLITS:
        k = report["models"]["rule"][split]["k"]
        print(f"== {split}  (trung bình {len(report['seeds'])} seed; P@{k}, R@{k})")
        print(f"{'phương án':<14} {'AUROC':>7} {'AP':>7} {'P@K':>6} {'R@K':>6} {'prec':>6} {'recall':>7} {'F1':>6} {'sd(F1)':>7}")
        for name in MODELS:
            m = report["models"][name][split]
            print(f"{name:<14} {m['auc']['mean']:>7.3f} {m['average_precision']['mean']:>7.3f} "
                  f"{m['precision_at_k']['mean']:>6.3f} {m['recall_at_k']['mean']:>6.3f} "
                  f"{m['precision']['mean']:>6.3f} {m['recall']['mean']:>7.3f} {m['f1']['mean']:>6.3f} {m['f1']['sd']:>7.3f}")
    print("== recall theo kiểu lỗi con chưa thấy (trung bình [nhỏ nhất–lớn nhất] qua các seed)")
    for st, n in report["subtype_counts"].items():
        row = "  ".join(f"{name} {report['models'][name]['subtype_recall'][st]['mean']:.2f}"
                        f"[{report['models'][name]['subtype_recall'][st]['min']:.2f}-"
                        f"{report['models'][name]['subtype_recall'][st]['max']:.2f}]" for name in MODELS)
        print(f"  {st} (n={n}): {row}")
    top = list(report["lgbm_raw_feature_importance"].items())[:6]
    print("== đặc trưng quan trọng nhất của lgbm_raw (tỷ trọng gain):", ", ".join(f"{k} {v:.2f}" for k, v in top))
    print(f"ok: {out}")


if __name__ == "__main__":
    main()
