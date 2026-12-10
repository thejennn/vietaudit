"""Dữ liệu ứng viên ngẫu nhiên tái lập theo seed, dùng chung cho ILP và QAOA trong experiments/.

Mỗi (n, seed) cho đúng một bài toán: K = n // 2, m = 2, số khách ~ n // 3, 3 tháng.
Hàm này không đọc dữ liệu từ data/ để tránh phụ thuộc vào generator của module data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from revenue_audit.sampling import SamplingProblem

MONTHS = ["2026-01", "2026-02", "2026-03"]
M_PER_CUSTOMER = 2


def make_instance(n: int, seed: int) -> SamplingProblem:
    rng = np.random.default_rng(seed)
    n_customers = max(2, n // 3)
    df = pd.DataFrame({
        "candidate_id": [f"C{i:03d}" for i in range(n)],
        "txn_id": [f"T{i:03d}" for i in range(n)],
        "customer_id": rng.integers(0, n_customers, n).astype(str),
        "month": rng.choice(MONTHS, n),
        "risk_score": rng.random(n).round(4),
        "amount_vnd": rng.integers(1, 500, n) * 1000,
    })
    return SamplingProblem.from_frame(df, k=n // 2, m=M_PER_CUSTOMER)
