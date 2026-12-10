"""T3: baseline phát hiện sai sót trên VietRevAudit v3.

Phương pháp:
  RULES       bộ luật kiểm toán viết tay (10 luật, ngưỡng cố định), điểm = số luật kích hoạt
  IFOREST     Isolation Forest không giám sát trên toàn bộ đặc trưng
  LGBM[...]   LightGBM có giám sát, huấn luyện trên `train`, dừng sớm trên `val`; ablation cộng dồn
              theo phương thức chứng cứ: LEDGER -> +EINV -> +DOCS -> +POST -> +MASTER

Chỉ số trên mỗi tập kiểm tra (val, test_temporal, test_company):
  AUPRC, ROC-AUC, Recall@B và Precision@B với ngân sách B = 3% số hóa đơn (mức kiểm toán viên
  xem xét được), recall@B theo mã lỗi và theo mức khó, tỷ lệ báo động nhầm trên ca khó hợp lệ.

    python -m vietrevaudit.benchmark --data data/vietrevaudit_v3_S --out docs/paper/results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score

from .features import ALL, GROUPS, build, load

BUDGET = 0.03
SPLITS = ("val", "test_temporal", "test_company")
ABLATION = [("LEDGER",), ("LEDGER", "EINV"), ("LEDGER", "EINV", "DOCS"), ("LEDGER", "EINV", "DOCS", "POST"),
            ("LEDGER", "EINV", "DOCS", "POST", "MASTER")]


def rules(f: pd.DataFrame) -> pd.DataFrame:
    r = pd.DataFrame(index=f.index)
    r["R_CUT01"] = (f["dlv_cross_year"] + f["confirm_cross_year"]) > 0
    r["R_CUT02_ROT"] = (f["year_end"] > 0) & (f["credit_next_year"] > 0) & (f["credit_frac"] > 0.3)
    r["R_EXI01"] = (f["is_retail"] == 0) & (f["is_credit"] == 0) & (
        (f["has_delivery"] == 0) | (f["dlv_confirmed"] == 0) | (f["receiver_mismatch"] > 0))
    r["R_EXI02"] = (f["mst_invalid"] > 0) | ((f["cust_age_days"] < 60) & (f["cust_paid_ratio"] < 0.2))
    r["R_DUP"] = (f["n_rev_entries"] > 1) | (f["same_lines_10d"] > 0)
    r["R_ACC01"] = f["ledger_dev_rel"] > 0.001
    r["R_ACC02"] = (f["line_incons"] > 0.01) | (f["unit_price_dev"].abs() > 0.2)
    r["R_ACC03"] = (f["tax_incons"] > 0.005) | (f["vat_rate_dev"] > 0)
    r["R_CLS"] = (f["has_711"] > 0) | (f["kw_disposal"] > 0) | (f["kw_advance"] > 0)
    r["R_REL"] = (f["related_party"] > 0) & (f["unit_price_dev"] < -0.08)
    return r


def metrics(y, s, g: pd.DataFrame) -> dict:
    y = np.asarray(y, bool)
    k = max(1, int(round(BUDGET * len(y))))
    top = np.zeros(len(y), bool)
    top[np.argsort(-s, kind="stable")[:k]] = True
    out = dict(n=int(len(y)), n_err=int(y.sum()),
               auprc=round(float(average_precision_score(y, s)), 4) if y.any() else None,
               auroc=round(float(roc_auc_score(y, s)), 4) if 0 < y.sum() < len(y) else None,
               recall_at_B=round(float(top[y].mean()), 4), precision_at_B=round(float(y[top].mean()), 4))
    hn = g["hard_negative"].astype(str).str.lower().eq("true").to_numpy()
    out["hard_neg_flag_rate"] = round(float(top[hn].mean()), 4) if hn.any() else None
    out["by_code"] = {c: round(float(top[(g["code"] == c).to_numpy()].mean()), 3)
                      for c in sorted(g["code"].dropna().unique())}
    out["by_level"] = {l: round(float(top[(g["level"] == l).to_numpy()].mean()), 3)
                       for l in ("L1", "L2", "L3")}
    return out


def run(data: Path, seed: int = 0) -> dict:
    import lightgbm as lgb

    t = load(data)
    f = build(t)
    g = t["ground_truth"].set_index("invoice_id").loc[f["invoice_id"]].reset_index()
    y = g["is_error"].astype(str).str.lower().eq("true").to_numpy()
    split = g["split"].to_numpy()
    X = f[ALL].astype(float)
    res = {}

    R = rules(f)
    score_rules = R.sum(axis=1).to_numpy() + 1e-3 * f["log_amount"].to_numpy()
    tr = split == "train"
    iso = IsolationForest(n_estimators=300, random_state=seed).fit(X[tr])
    score_iso = -iso.score_samples(X)

    scores = {"RULES": score_rules, "IFOREST": score_iso}
    importances = {}
    for groups in ABLATION:
        cols = [c for gname in groups for c in GROUPS[gname]]
        name = "LGBM[" + "+".join(groups) + "]"
        m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=10,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                               scale_pos_weight=float((~y[tr]).sum() / max(1, y[tr].sum())),
                               random_state=seed, verbose=-1)
        va = split == "val"
        m.fit(X.loc[tr, cols], y[tr], eval_set=[(X.loc[va, cols], y[va])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        scores[name] = m.predict_proba(X[cols])[:, 1]
        importances[name] = dict(sorted(zip(cols, m.booster_.feature_importance("gain").round(1).tolist()),
                                        key=lambda kv: -kv[1])[:12])
    for name, s in scores.items():
        res[name] = {sp: metrics(y[split == sp], s[split == sp], g[split == sp].reset_index(drop=True))
                     for sp in SPLITS}
    rule_hits = {c: {sp: dict(fire_rate=round(float(R.loc[split == sp, c].mean()), 4),
                              precision=round(float(y[(split == sp) & R[c].to_numpy()].mean()), 4)
                              if R.loc[split == sp, c].any() else None) for sp in SPLITS} for c in R.columns}
    return dict(results=res, importances=importances, rule_hits=rule_hits, budget=BUDGET)


def to_markdown(out: dict) -> str:
    lines = ["| Method | Split | AUPRC | AUROC | Recall@3% | Precision@3% | HardNeg flag |", "|---|---|---|---|---|---|---|"]
    for m, by in out["results"].items():
        for sp, r in by.items():
            lines.append(f"| {m} | {sp} | {r['auprc']} | {r['auroc']} | {r['recall_at_B']} | {r['precision_at_B']} | {r['hard_neg_flag_rate']} |")
    best = "LGBM[LEDGER+EINV+DOCS+POST+MASTER]"
    lines += ["", "Recall@3% by error code (test_temporal / test_company):", "",
              "| Code | " + " | ".join(out["results"]) + " |", "|---|" + "---|" * len(out["results"])]
    codes = out["results"][best]["test_temporal"]["by_code"]
    for c in codes:
        row = [f"{out['results'][m]['test_temporal']['by_code'].get(c)}/{out['results'][m]['test_company']['by_code'].get(c)}"
               for m in out["results"]]
        lines.append(f"| {c} | " + " | ".join(row) + " |")
    lines += ["", "Recall@3% by level (test_temporal):", "", "| Method | L1 | L2 | L3 |", "|---|---|---|---|"]
    for m in out["results"]:
        lv = out["results"][m]["test_temporal"]["by_level"]
        lines.append(f"| {m} | {lv['L1']} | {lv['L2']} | {lv['L3']} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vietrevaudit_v3_S")
    ap.add_argument("--out", default="docs/paper/results")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = run(Path(a.data), a.seed)
    o = Path(a.out)
    o.mkdir(parents=True, exist_ok=True)
    tag = Path(a.data).name
    (o / f"t3_{tag}_seed{a.seed}.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    md = to_markdown(out)
    (o / f"t3_{tag}_seed{a.seed}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
