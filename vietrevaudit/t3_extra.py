"""Kiểm tra bổ sung cho T3 theo góp ý phản biện (không thay thế benchmark.py).

1. LEDGER thuần: chỉ đặc trưng tính từ sổ cái, không dùng số tiền hay ngày của hóa đơn.
2. Bỏ từng nhóm chứng cứ (leave-one-group-out) với LightGBM.
3. Mô hình học khác trên toàn bộ đặc trưng: hồi quy logistic, rừng ngẫu nhiên.
4. Tỷ lệ lỗi thấp: lấy mẫu con lỗi trong tập kiểm tra về 0,5%, đo recall ở ngân sách 1% và 3% (20 lần rút).
5. Kiểm tra lối tắt: với mỗi mã lỗi, AUROC tốt nhất của một đặc trưng đơn lẻ (lỗi mã đó so với hóa đơn đúng).

    ~/.venvs/revenue-audit/Scripts/python -m vietrevaudit.t3_extra --data data/vietrevaudit_v3_S
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .benchmark import rules
from .features import ALL, GROUPS, build, load

LEDGER_PURE = ["n_rev_entries", "has_711", "posting_spread", "ledger_has_ref", "n_entries"]
TESTS = ("test_temporal", "test_company")


def at_budget(y, s, b):
    k = max(1, int(round(b * len(y))))
    top = np.zeros(len(y), bool)
    top[np.argsort(-s, kind="stable")[:k]] = True
    return float(top[y].mean()), float(y[top].mean())


def summary(y, s):
    r, p = at_budget(y, s, 0.03)
    return dict(recall3=round(r, 4), prec3=round(p, 4), auprc=round(float(average_precision_score(y, s)), 4))


def run(data: Path, seed: int = 0) -> dict:
    import lightgbm as lgb
    t = load(data)
    f = build(t)
    g = t["ground_truth"].set_index("invoice_id").loc[f["invoice_id"]].reset_index()
    y = g["is_error"].astype(str).str.lower().eq("true").to_numpy()
    split = g["split"].to_numpy()
    X = f[ALL].astype(float)
    tr, va = split == "train", split == "val"
    spw = float((~y[tr]).sum() / max(1, y[tr].sum()))
    scores = {}

    def fit_lgbm(cols):
        m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=10,
                               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=spw,
                               random_state=seed, verbose=-1)
        m.fit(X.loc[tr, cols], y[tr], eval_set=[(X.loc[va, cols], y[va])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(100, verbose=False)])
        return m.predict_proba(X[cols])[:, 1]

    scores["LGBM[LEDGER-pure]"] = fit_lgbm(LEDGER_PURE)
    scores["LGBM[ALL]"] = fit_lgbm(ALL)
    for gname in GROUPS:
        cols = [c for k, v in GROUPS.items() if k != gname for c in v]
        scores[f"LGBM[ALL-{gname}]"] = fit_lgbm(cols)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0))
    lr.fit(X[tr], y[tr])
    scores["Logistic[ALL]"] = lr.predict_proba(X)[:, 1]
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
                                n_jobs=4, random_state=seed)
    rf.fit(X[tr], y[tr])
    scores["RandomForest[ALL]"] = rf.predict_proba(X)[:, 1]
    scores["RULES"] = rules(f).sum(axis=1).to_numpy() + 1e-3 * f["log_amount"].to_numpy()

    out = {"models": {}, "low_prevalence": {}, "shortcut": {}}
    for name, s in scores.items():
        out["models"][name] = {sp: summary(y[split == sp], s[split == sp]) for sp in TESTS}

    # 4. Tỷ lệ lỗi thấp (0,5%): giữ mọi hóa đơn đúng, rút ngẫu nhiên một phần lỗi, 20 lần.
    for name in ("LGBM[ALL]", "RULES", "LGBM[LEDGER-pure]"):
        s = scores[name]
        res = {}
        for sp in TESTS:
            m = split == sp
            ys, ss = y[m], s[m]
            neg, pos = np.where(~ys)[0], np.where(ys)[0]
            n_pos = max(1, int(round(0.005 * len(neg) / 0.995)))
            rr = []
            for d in range(20):
                pick = np.random.default_rng(1000 * seed + d).choice(pos, size=min(n_pos, len(pos)), replace=False)
                idx = np.concatenate([neg, pick])
                r1, p1 = at_budget(ys[idx], ss[idx], 0.01)
                r3, p3 = at_budget(ys[idx], ss[idx], 0.03)
                rr.append((r1, p1, r3, p3, average_precision_score(ys[idx], ss[idx])))
            a = np.array(rr).mean(0)
            res[sp] = dict(recall1=round(a[0], 4), prec1=round(a[1], 4), recall3=round(a[2], 4),
                           prec3=round(a[3], 4), auprc=round(a[4], 4), n_pos=int(n_pos))
        out["low_prevalence"][name] = res

    # 5. Lối tắt: AUROC tốt nhất của một đặc trưng (lỗi mã c so với hóa đơn đúng), trên test_temporal.
    m = split == "test_temporal"
    clean = m & ~y
    codes = g["code"].to_numpy()
    for code in sorted(g["code"].dropna().unique()):
        pos = m & (codes == code)
        if pos.sum() < 5:
            continue
        yy = np.concatenate([np.ones(pos.sum()), np.zeros(clean.sum())])
        best = (0.5, None)
        for c in ALL:
            v = np.nan_to_num(np.concatenate([X.loc[pos, c].to_numpy(), X.loc[clean, c].to_numpy()]))
            if v.std() == 0:
                continue
            a = roc_auc_score(yy, v)
            a = max(a, 1 - a)
            if a > best[0]:
                best = (a, c)
        out["shortcut"][code] = dict(n=int(pos.sum()), best_single_feature_auroc=round(best[0], 4), feature=best[1])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vietrevaudit_v3_S")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/paper/results")
    a = ap.parse_args(argv)
    out = run(Path(a.data), a.seed)
    p = Path(a.out) / f"t3extra_{Path(a.data).name}_seed{a.seed}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out["models"], indent=1))


if __name__ == "__main__":
    main()
