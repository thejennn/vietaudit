"""P5: đo độ giống thật và rủi ro riêng tư của dữ liệu tổng hợp so với dữ liệu thật (chỉ chạy cục bộ).

So sánh: (a) VietRevAudit v3 công ty C01 (ngành fuel, neo vào hồ sơ), (b) bench v2 (nền WWI),
(c) baseline ngây thơ (số tiền log-đều, ngày đều). Đầu ra chỉ là chỉ số tổng hợp.

Chỉ số:
- JSD (log2, [0,1]) giữa histogram log10 số tiền, tháng, thứ trong tuần.
- MAD chữ số đầu (Benford) so với dữ liệu thật.
- Sai lệch tỷ trọng doanh thu top 5/10/20% khách hàng.
- C2ST: AUC của LightGBM phân biệt thật/tổng hợp (0,5 = không phân biệt được), 5-fold.
- DCR: khoảng cách tới bản ghi thật gần nhất (đặc trưng chuẩn hóa), so với khoảng cách thật-thật
  (holdout); tỷ lệ bản sao gần như y hệt (DCR < 1e-6).

    python -m vietrevaudit.fidelity --synth data/vietrevaudit_v3_S --out docs/paper/results/fidelity.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

BINS = np.arange(3.0, 11.01, 0.1)
FEATS = ["log_amount", "negative", "month", "weekday", "day", "retail", "tax_ratio", "log_cust_count"]


def frame(inv: pd.DataFrame, retail_mask: np.ndarray) -> pd.DataFrame:
    d = pd.to_datetime(inv["invoice_date"])
    amt = inv["amount_vnd"].astype(float).to_numpy()
    cust = inv["customer_id"].fillna("__retail__").astype(str)
    f = pd.DataFrame({
        "log_amount": np.log10(np.abs(amt) + 1), "negative": (amt < 0).astype(float),
        "month": d.dt.month.to_numpy(), "weekday": d.dt.weekday.to_numpy(), "day": d.dt.day.to_numpy(),
        "retail": retail_mask.astype(float),
        "tax_ratio": np.where(amt != 0, inv["tax_vnd"].astype(float) / np.where(amt == 0, 1, amt), 0).round(3),
        "log_cust_count": np.log2(cust.map(cust.value_counts()).to_numpy() / len(cust)),  # tỷ lệ, không phụ thuộc quy mô
    })
    f["_amount"] = amt
    f["_cust"] = cust.to_numpy()
    return f


def load_real(real: Path) -> pd.DataFrame:
    inv = pd.read_csv(real / "invoices.csv", dtype={"invoice_no": str})
    retail = (inv["customer_id"] == "BÁN LẺ").to_numpy()
    inv.loc[retail, "customer_id"] = None
    return frame(inv, retail)


def load_v3(path: Path, company: str = "C01") -> pd.DataFrame:
    inv = pd.read_csv(path / "invoices.csv", dtype={"invoice_no": str})
    inv = inv[(inv["company"] == company) & (inv["year"] == 2025)]
    return frame(inv.reset_index(drop=True), inv["retail"].astype(bool).to_numpy())


def load_v2(path: Path) -> pd.DataFrame:
    inv = pd.read_csv(path / "invoices.csv", dtype={"invoice_no": str})
    return frame(inv, np.zeros(len(inv), bool))


def naive(n: int, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    amt = (10 ** rng.uniform(5, 9, n)).round(-3)
    inv = pd.DataFrame({"invoice_date": days.strftime("%Y-%m-%d"), "amount_vnd": amt, "tax_vnd": amt * 0.1,
                        "customer_id": [f"K{k}" for k in rng.integers(0, 200, n)]})
    return frame(inv, np.zeros(n, bool))


def _hist(x, bins):
    h = np.histogram(x, bins=bins)[0].astype(float) + 1e-9
    return h / h.sum()


def jsd(a, b, bins):
    return float(jensenshannon(_hist(a, bins), _hist(b, bins), base=2) ** 2)


def benford(amt):
    a = np.abs(amt[np.abs(amt) >= 10])
    d = (a / 10 ** np.floor(np.log10(a))).astype(int)
    c = np.bincount(d, minlength=10)[1:10]
    return c / c.sum()


def top_share(f, p):
    s = f[(f["retail"] == 0) & (f["_amount"] > 0)].groupby("_cust")["_amount"].sum().sort_values(ascending=False)
    k = max(1, int(np.ceil(len(s) * p / 100)))
    return float(s.iloc[:k].sum() / s.sum())


RECORD_FEATS = [f for f in FEATS if f != "log_cust_count"]


def c2st(real: pd.DataFrame, syn: pd.DataFrame, seed=0, feats=FEATS) -> float:
    import lightgbm as lgb
    n = min(len(real), len(syn))
    rs = real.sample(n, random_state=seed)[feats]
    ss = syn.sample(n, random_state=seed)[feats]
    X = pd.concat([rs, ss]).to_numpy()
    y = np.r_[np.ones(n), np.zeros(n)]
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed + 12345).split(X, y):
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1, verbose=-1)
        m.fit(X[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
    return float(np.mean(aucs))


def c2st_lr(real: pd.DataFrame, syn: pd.DataFrame, seed=0, feats=FEATS) -> float:
    """C2ST bằng hồi quy logistic trên đặc trưng chuẩn hóa + one-hot tháng/thứ (không học thuộc ô)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    n = min(len(real), len(syn))
    X = pd.concat([real.sample(n, random_state=seed)[feats], syn.sample(n, random_state=seed)[feats]])
    X = pd.get_dummies(X, columns=[c for c in ("month", "weekday") if c in feats], dtype=float).to_numpy()
    y = np.r_[np.ones(n), np.zeros(n)]
    aucs = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed + 12345).split(X, y):
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(sc.transform(X[te]))[:, 1]))
    return float(np.mean(aucs))


def dcr(real: pd.DataFrame, syn: pd.DataFrame, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    R = real[FEATS].to_numpy(float)
    mu, sd = R.mean(0), R.std(0) + 1e-9
    idx = rng.permutation(len(R))
    half = len(R) // 2
    train, hold = (R[idx[:half]] - mu) / sd, (R[idx[half:]] - mu) / sd
    S = (syn[FEATS].to_numpy(float) - mu) / sd
    nn = NearestNeighbors(n_neighbors=1).fit(train)
    d_syn = nn.kneighbors(S[: len(hold)])[0][:, 0]
    d_hold = nn.kneighbors(hold)[0][:, 0]
    return dict(dcr_median_synth=round(float(np.median(d_syn)), 4),
                dcr_median_real_holdout=round(float(np.median(d_hold)), 4),
                exact_copy_share=round(float((d_syn < 1e-6).mean()), 4),
                dcr_p5_synth=round(float(np.quantile(d_syn, 0.05)), 4),
                dcr_p5_real_holdout=round(float(np.quantile(d_hold, 0.05)), 4))


def compare(real: pd.DataFrame, syn: pd.DataFrame, name: str) -> dict:
    pos_r, pos_s = real[real["_amount"] > 0], syn[syn["_amount"] > 0]
    out = dict(dataset=name, n=int(len(syn)),
               jsd_amount=round(jsd(pos_r["log_amount"], pos_s["log_amount"], BINS), 4),
               jsd_month=round(jsd(real["month"], syn["month"], np.arange(0.5, 13)), 4),
               jsd_weekday=round(jsd(real["weekday"], syn["weekday"], np.arange(-0.5, 7)), 4),
               benford_mad=round(float(np.abs(benford(real["_amount"].to_numpy()) -
                                              benford(syn["_amount"].to_numpy())).mean()), 4),
               credit_share_diff=round(abs(float(real["negative"].mean() - syn["negative"].mean())), 4),
               c2st_auc_record=round(c2st(real, syn, feats=RECORD_FEATS), 4),
               c2st_auc_full=round(c2st(real, syn), 4),
               c2st_lr_record=round(c2st_lr(real, syn, feats=RECORD_FEATS), 4),
               c2st_lr_full=round(c2st_lr(real, syn), 4))
    for p in (5, 10, 20):
        out[f"top{p}_share_diff"] = round(abs(top_share(real, p) - top_share(syn, p)), 4)
    out.update(dcr(real, syn))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="data/real")
    ap.add_argument("--synth", default="data/vietrevaudit_v3_S")
    ap.add_argument("--v2", default="data/bench_v2")
    ap.add_argument("--out", default="docs/paper/results/fidelity.json")
    a = ap.parse_args(argv)
    real = load_real(Path(a.real))
    rows = [compare(real, load_v3(Path(a.synth)), "VietRevAudit v3 (C01, fuel)"),
            compare(real, load_v2(Path(a.v2)), "Bench v2 (WWI base)"),
            compare(real, naive(len(real)), "Naive (log-uniform, uniform dates)")]
    # đối chứng trần: thật vs thật (hai nửa ngẫu nhiên)
    idx = np.random.default_rng(1).permutation(len(real))
    h = len(real) // 2
    rr = compare(real.iloc[idx[:h]].reset_index(drop=True), real.iloc[idx[h:]].reset_index(drop=True),
                 "Real half vs real half (reference)")
    rows.append(rr)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(pd.DataFrame(rows).set_index("dataset").T.to_string())


if __name__ == "__main__":
    main()
