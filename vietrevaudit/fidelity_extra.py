"""Độ giống thật đo ở cùng cỡ mẫu và theo từng trường (bổ sung cho fidelity.py, chỉ ghi số tổng hợp).

- Mức sàn thật-thật và so sánh thật-tổng hợp đều dùng cùng cỡ n = nửa sổ thật, lặp 20 lần, báo trung bình và độ lệch.
- C2ST cho từng trường đơn lẻ (LightGBM), để biết trường nào làm lộ dữ liệu tổng hợp.

    ~/.venvs/revenue-audit/Scripts/python -m vietrevaudit.fidelity_extra
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .fidelity import BINS, RECORD_FEATS, benford, c2st, jsd, load_real, load_v3, top_share

REPS = 20


def stats(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    pa, pb = a[a["_amount"] > 0], b[b["_amount"] > 0]
    return dict(jsd_amount=jsd(pa["log_amount"], pb["log_amount"], BINS),
                jsd_month=jsd(a["month"], b["month"], np.arange(0.5, 13)),
                jsd_weekday=jsd(a["weekday"], b["weekday"], np.arange(-0.5, 7)),
                benford_mad=float(np.abs(benford(a["_amount"].to_numpy()) - benford(b["_amount"].to_numpy())).mean()),
                top10_diff=abs(top_share(a, 10) - top_share(b, 10)))


def main():
    real = load_real(Path("data/real"))
    syn = load_v3(Path("data/vietrevaudit_v3_S"))
    h = len(real) // 2
    rr, rs = [], []
    for r in range(REPS):
        idx = np.random.default_rng(100 + r).permutation(len(real))
        a, b = real.iloc[idx[:h]].reset_index(drop=True), real.iloc[idx[h:2 * h]].reset_index(drop=True)
        s = syn.sample(n=h, random_state=200 + r).reset_index(drop=True)
        rr.append(stats(a, b))
        rs.append(stats(a, s))

    def agg(rows):
        return {k: dict(mean=round(float(np.mean([x[k] for x in rows])), 4),
                        sd=round(float(np.std([x[k] for x in rows], ddof=1)), 4)) for k in rows[0]}

    out = dict(n_each=int(h), reps=REPS, real_vs_real=agg(rr), real_vs_synthetic=agg(rs))
    out["c2st_single_field_lgbm"] = {f: round(c2st(real, syn, feats=[f]), 4) for f in RECORD_FEATS}
    p = Path("docs/paper/results/fidelity_extra.json")
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
