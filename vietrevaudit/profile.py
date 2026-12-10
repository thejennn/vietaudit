"""P1: trích hồ sơ thống kê TỔNG HỢP từ dữ liệu thật (công ty C01 2025) để hiệu chỉnh bộ sinh.

Nguyên tắc riêng tư:
- Chỉ xuất histogram/phân vị/tỷ lệ, không xuất dòng dữ liệu, tên hay mã số thuế.
- Histogram được cộng nhiễu Laplace (epsilon mỗi thống kê, mặc định 1.0) rồi chuẩn hóa.
- Ô nào có ít hơn K_MIN bản ghi thì bỏ.
Đầu ra `vietrevaudit/profiles/c01_fuel.json` được phép commit.

    python -m vietrevaudit.profile --raw <thư mục sổ thật> --real data/real
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

K_MIN = 10
LOG_BINS = np.arange(3.0, 11.01, 0.1)  # log10 VNĐ: 1.000 -> 100 tỷ
OUT = Path(__file__).with_name("profiles") / "c01_fuel.json"


def _noisy_hist(counts: np.ndarray, eps: float, rng) -> list[float]:
    counts = np.asarray(counts)
    noisy = np.clip(counts.astype(float) + rng.laplace(0, 1.0 / eps, size=len(counts)), 0, None)
    noisy[counts < K_MIN] = 0.0  # ô thưa bị bỏ
    s = noisy.sum()
    return [round(float(x), 6) for x in (noisy / s if s > 0 else noisy)]


def amount_counts(amounts: np.ndarray) -> np.ndarray:
    a = amounts[amounts > 0]
    return np.histogram(np.log10(a), bins=LOG_BINS)[0]


def _rate(x: float, n: int, eps, rng) -> float:
    return round(float(np.clip((x * n + rng.laplace(0, 1.0 / eps)) / n, 0, 1)), 4)


def benford(amounts: np.ndarray) -> list[float]:
    a = amounts[amounts >= 10]
    d = (a / 10 ** np.floor(np.log10(a))).astype(int)
    c = np.bincount(d, minlength=10)[1:10]
    return [round(float(x), 5) for x in c / c.sum()]


def _round_share(df: pd.DataFrame, m: int) -> float:
    t = (df["amount_vnd"] + df["tax_vnd"]).to_numpy()
    r = np.mod(t, m)
    return float(((r <= 1) | (r >= m - 1)).mean())


def compute_profile(raw: Path, real: Path, eps: float = 1.0, seed: int = 0) -> dict:
    from revenue_audit.data.real_adapter import load_sales_register  # chỉ dùng cục bộ

    rng = np.random.default_rng(seed)
    inv = pd.read_csv(real / "invoices.csv", dtype={"invoice_no": str})
    led = pd.read_csv(real / "ledger_entries.csv", dtype={"invoice_no": str})
    pay = pd.read_csv(real / "payments.csv")
    reg = load_sales_register(raw)

    d = pd.to_datetime(inv["invoice_date"])
    amt = inv["amount_vnd"].to_numpy(float)
    retail = (inv["customer_id"] == "BÁN LẺ").to_numpy()
    named = ~retail
    pos = amt > 0

    per_cust = inv[named & pos].groupby("customer_id")["amount_vnd"].agg(["size", "sum"])
    per_cust = per_cust.sort_values("sum", ascending=False)
    share = per_cust["sum"].cumsum() / per_cust["sum"].sum()
    n_c = len(per_cust)
    top = {f"top{p}pct_revenue_share": _rate(float(share.iloc[max(0, int(np.ceil(n_c * p / 100)) - 1)]), n_c, eps, rng)
           for p in (5, 10, 20)}  # bỏ top1% vì chỉ gồm 1-2 khách
    cnt_hist = np.histogram(np.log2(per_cust["size"]), bins=np.arange(0, 12))[0]

    rate = pd.to_numeric(reg["Thuế suất"].astype(str).str.strip().str.rstrip("%"), errors="coerce")
    vat = rate.value_counts(normalize=True)

    n = len(inv)
    return {
        "name": "c01_fuel",
        "industry": "bán lẻ/bán buôn xăng dầu",
        "year": 2025,
        "privacy": {"epsilon_per_statistic": eps, "k_min": K_MIN,
                    "note": "chỉ thống kê tổng hợp có nhiễu Laplace; không có bản ghi, tên hay MST"},
        "n_invoices_approx": int(round(n, -2)),
        "n_named_customers_approx": int(round(n_c, -1)),
        "retail_share": _rate(retail.mean(), n, eps, rng),
        "credit_note_share": _rate((amt < 0).mean(), n, eps, rng),
        "zero_amount_share": _rate((amt == 0).mean(), n, eps, rng),
        "log10_amount_bins": [round(float(x), 2) for x in LOG_BINS],
        "amount_hist_named": _noisy_hist(amount_counts(amt[named]), eps, rng),
        "amount_hist_retail": _noisy_hist(amount_counts(amt[retail]), eps, rng),
        "amount_hist_credit": _noisy_hist(amount_counts(-amt[amt < 0]), eps, rng),
        "month_share": _noisy_hist(np.bincount(d.dt.month, minlength=13)[1:], eps, rng),
        "weekday_share": _noisy_hist(np.bincount(d.dt.weekday, minlength=7), eps, rng),
        "customer_concentration": top,
        "log2_invoices_per_customer_hist": _noisy_hist(cnt_hist, eps, rng),
        "vat_rate_share": {str(int(k)): round(float(v), 3) for k, v in vat.items() if v * len(rate) >= K_MIN},
        "round_thousand_share": _rate((np.mod(amt[pos], 1000) == 0).mean(), int(pos.sum()), eps, rng),
        "ledger_invoice_ref_share": _rate(led["invoice_no"].notna().mean(), len(led), eps, rng),
        "ledger_reversal_share": _rate((led["amount_vnd"] < 0).mean(), len(led), eps, rng),
        "payments_per_named_customer_mean": round(float(len(pay) / max(n_c, 1)), 2),
        "payment_amount_hist": _noisy_hist(amount_counts(pay["amount_vnd"].to_numpy(float)), eps, rng),
        "benford_first_digit": benford(amt[pos]),
        "total_round_100k_share_named": _rate(_round_share(inv[named & pos], 100_000), int((named & pos).sum()), eps, rng),
        "total_round_10k_share_named": _rate(_round_share(inv[named & pos], 10_000), int((named & pos).sum()), eps, rng),
        "lines_per_invoice_mean": round(float(len(reg) / n), 2),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="thư mục sổ bán hàng thật (không phát hành)")
    ap.add_argument("--real", default="data/real")
    ap.add_argument("--eps", type=float, default=1.0)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    prof = compute_profile(Path(a.raw), Path(a.real), a.eps)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
    print("profile ->", a.out)


if __name__ == "__main__":
    main()
