"""Kiểm tra ML trên Online Retail II (dữ liệu bán lẻ thật, UCI) — bài kiểm tra bổ sung của EXP-ML.

Giới hạn quan trọng (đọc trước khi trích số):
- Bộ này KHÔNG có nhãn lỗi kiểm toán, phiếu giao hàng hay sổ cái. Không thể đo "bắt lỗi" thật.
- Nhãn thay thế (proxy): dòng thuộc hóa đơn hủy (số hóa đơn bắt đầu bằng "C"). Đây là sự kiện nghiệp vụ,
  không phải lỗi kiểm toán. Kết quả nghĩa là "đặc trưng giao dịch có tách được dòng hủy đơn khi chia theo thời gian".
- Đặc trưng không chứa dấu của số lượng (âm = hủy), tiền tố "C", hay mã khách hàng rỗng — tránh rò nhãn.
- Chia theo thời gian: train trước 2010-12-01; test từ 2010-12-01 (có cửa sổ cuối năm 2010 và cả 2011).

Cách dùng (parquet tạo từ file xlsx gốc, xem docs/results/ml_online_retail.md):
    python -m revenue_audit.benchmark.ml_online_retail --parquet data/processed/online_retail_ii.parquet
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from revenue_audit.benchmark.ml_eval import ranking_metrics

SPLIT_DATE = pd.Timestamp("2010-12-01")
SEEDS = (0, 1, 2)
TOP_K = 1000
FEATURES = [
    "log_price", "log_abs_qty", "log_amount", "price_z_stock", "customer_line_count",
    "invoice_lines", "invoice_month", "invoice_day", "year_end_window", "hour", "weekday",
    "n_same_customer_price_date",
]
# Ba đếm theo hóa đơn/khách: hóa đơn hủy có ít dòng hơn và được ghi theo cách riêng, nên chúng gần như
# mã hóa định nghĩa nhãn (AUROC đơn lẻ của invoice_lines = 0,07). Bộ "sạch" bỏ chúng để xem
# giao dịch đơn lẻ có tách được hủy đơn không.
STRUCTURE_FEATURES = ["invoice_lines", "customer_line_count", "n_same_customer_price_date"]
FEATURE_SETS = {
    "full": FEATURES,
    "sach_khong_dem_hoa_don": [c for c in FEATURES if c not in STRUCTURE_FEATURES],
    # Chỉ đơn giá và số lượng tuyệt đối: kiểm tra xem tín hiệu còn lại có đến từ giá/mã hàng không.
    "gia_va_so_luong": ["log_price", "log_abs_qty"],
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Đặc trưng cho mỗi dòng. Đếm trên toàn bảng (không dùng nhãn), giống cách làm ở ml/features.py."""
    d = df.reset_index(drop=True)
    qty = d["Quantity"].astype(float)
    price = d["Price"].astype(float)
    stock = d["StockCode"].astype(str)
    cust = d["Customer ID"].fillna(-1).astype(float)
    inv_dt = pd.to_datetime(d["InvoiceDate"])

    f = pd.DataFrame(index=d.index)
    f["log_price"] = np.log1p(price.clip(lower=0))
    f["log_abs_qty"] = np.log1p(qty.abs())
    f["log_amount"] = np.log1p((qty * price).abs())
    by_stock = price.groupby(stock)
    std = by_stock.transform("std").fillna(0.0)
    f["price_z_stock"] = np.where(std > 0, (price - by_stock.transform("mean")) / std.where(std > 0, 1.0), 0.0)
    f["customer_line_count"] = cust.map(cust.value_counts()).to_numpy()
    inv_no = d["Invoice"].astype(str)
    f["invoice_lines"] = inv_no.map(inv_no.value_counts()).to_numpy()
    f["invoice_month"] = inv_dt.dt.month.to_numpy()
    f["invoice_day"] = inv_dt.dt.day.to_numpy()
    f["year_end_window"] = (((inv_dt.dt.month == 12) & (inv_dt.dt.day >= 20))
                            | ((inv_dt.dt.month == 1) & (inv_dt.dt.day <= 10))).astype(float).to_numpy()
    f["hour"] = inv_dt.dt.hour.to_numpy()
    f["weekday"] = inv_dt.dt.weekday.to_numpy()
    key = pd.DataFrame({"c": cust, "p": price.round(4), "d": inv_dt.dt.date})
    f["n_same_customer_price_date"] = key.groupby(["c", "p", "d"])["c"].transform("size").to_numpy()
    return f[FEATURES]


def _eval_one(X: pd.DataFrame, y: np.ndarray, train: np.ndarray, seeds, top_k: int) -> dict:
    from lightgbm import LGBMClassifier

    test = ~train
    per_seed = {"iforest": [], "lgbm": []}
    for seed in seeds:
        iso = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1).fit(X[train])
        s_iso = -iso.score_samples(X)
        clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                             random_state=seed, verbose=-1).fit(X[train], y[train])
        s_lgb = clf.predict_proba(X)[:, 1]
        per_seed["iforest"].append(ranking_metrics(y[test], s_iso[test], k=top_k))
        per_seed["lgbm"].append(ranking_metrics(y[test], s_lgb[test], k=top_k))

    # Ngẫu nhiên: kỳ vọng AP = tỉ lệ dương, precision@K = tỉ lệ dương
    rng = np.random.default_rng(0)
    rand = ranking_metrics(y[test], rng.random(test.sum()), k=top_k)

    def agg(runs):
        keys = ("auc", "average_precision", "precision_at_k", "recall_at_k")
        return {k: {"mean": float(np.mean([r[k] for r in runs])),
                    "sd": float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0}
                for k in keys}

    return {"iforest": agg(per_seed["iforest"]), "lgbm": agg(per_seed["lgbm"]),
            "random": {k: rand[k] for k in ("auc", "average_precision", "precision_at_k", "recall_at_k")}}


def evaluate(df: pd.DataFrame, seeds=SEEDS, top_k: int = TOP_K) -> dict:
    y = df["Invoice"].astype(str).str.startswith("C").astype(int).to_numpy()
    X_all = build_features(df)
    train = (df["InvoiceDate"] < SPLIT_DATE).to_numpy()
    out = {
        "split_date": str(SPLIT_DATE.date()),
        "rows": {"train": int(train.sum()), "test": int((~train).sum())},
        "proxy_positives": {"train": int(y[train].sum()), "test": int(y[~train].sum())},
        "top_k": top_k,
        "seeds": list(seeds),
        "feature_sets": {},
    }
    for name, cols in FEATURE_SETS.items():
        out["feature_sets"][name] = {"features": cols,
                                     "models": _eval_one(X_all[cols], y, train, seeds, top_k)}
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--parquet", default="data/processed/online_retail_ii.parquet")
    p.add_argument("--out", default="data/processed/ml_online_retail.json")
    args = p.parse_args()

    df = pd.read_parquet(args.parquet)
    report = evaluate(df)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("train/test:", report["rows"], "| proxy dương:", report["proxy_positives"])
    for fs_name, fs in report["feature_sets"].items():
        print(f"== bộ đặc trưng: {fs_name} ({len(fs['features'])} đặc trưng)")
        print(f"{'phương án':<10} {'AUROC':>14} {'AP':>14} {'P@K':>14} {'R@K':>14}")
        for name in ("random", "iforest", "lgbm"):
            m = fs["models"][name]
            cells = []
            for k in ("auc", "average_precision", "precision_at_k", "recall_at_k"):
                v = m[k]
                cells.append(f"{v['mean']:.3f}±{v['sd']:.3f}" if isinstance(v, dict) else f"{v:.3f}")
            print(f"{name:<10} " + " ".join(f"{c:>14}" for c in cells))
    print(f"ok: {out}")


if __name__ == "__main__":
    main()
