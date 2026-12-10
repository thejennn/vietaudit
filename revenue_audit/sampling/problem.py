"""Bài toán chọn mẫu kiểm toán: dữ liệu ứng viên, ràng buộc và hàm mục tiêu gốc.

Mọi phương pháp (baseline, greedy, ILP, QAOA) đều được chấm bằng cùng
`SamplingProblem.objective` và `SamplingProblem.violations`.

Bài toán: chọn đúng K ứng viên, tối đa m mẫu cho mỗi customer_id, và (khi K đủ
lớn) mỗi tháng có ứng viên phải có ít nhất 1 mẫu. Mục tiêu: max Σ risk_score_i·x_i.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("candidate_id", "customer_id", "month", "risk_score", "amount_vnd")


class InfeasibleError(RuntimeError):
    """Bài toán không có nghiệm khả thi."""


@dataclass(frozen=True)
class SamplingProblem:
    candidate_ids: tuple
    customer_ids: tuple
    months: tuple
    risk: np.ndarray
    amount: np.ndarray
    k: int
    m: int
    error_code: Optional[tuple] = None
    month_constraint: bool = True
    notes: tuple = field(default=())

    @property
    def n(self) -> int:
        return len(self.candidate_ids)

    @property
    def distinct_customers(self) -> list:
        return sorted(set(self.customer_ids))

    @property
    def distinct_months(self) -> list:
        return sorted(set(self.months))

    @classmethod
    def from_frame(cls, df: pd.DataFrame, k: int, m: int) -> "SamplingProblem":
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Thiếu cột bắt buộc: {missing}")
        df = df.reset_index(drop=True)
        if df["candidate_id"].duplicated().any():
            raise ValueError("candidate_id bị trùng")
        risk = df["risk_score"].to_numpy(dtype=float)
        if not np.all((risk >= 0) & (risk <= 1)):
            raise ValueError("risk_score phải nằm trong [0, 1]")
        if not 1 <= k <= len(df):
            raise ValueError(f"K={k} phải nằm trong [1, n={len(df)}]")
        if m < 1:
            raise ValueError("m phải >= 1")

        notes = []
        month_constraint = True
        n_months = df["month"].nunique()
        if k < n_months:
            month_constraint = False
            notes.append(
                f"K={k} < số tháng có ứng viên ({n_months}): bỏ ràng buộc phủ tháng."
            )

        error_code = None
        if "error_code" in df.columns:
            error_code = tuple(None if pd.isna(x) else x for x in df["error_code"])

        return cls(
            candidate_ids=tuple(df["candidate_id"].astype(str)),
            customer_ids=tuple(df["customer_id"].astype(str)),
            months=tuple(df["month"].astype(str)),
            risk=risk,
            amount=df["amount_vnd"].to_numpy(dtype=float),
            k=int(k),
            m=int(m),
            error_code=error_code,
            month_constraint=month_constraint,
            notes=tuple(notes),
        )

    def violations(self, sel: Iterable[int]) -> list:
        """Danh sách mô tả vi phạm ràng buộc của tập chỉ số `sel` (rỗng = khả thi)."""
        idx = list(sel)
        out = []
        if len(idx) != self.k:
            out.append(f"số mẫu {len(idx)} != K={self.k}")
        if len(set(idx)) != len(idx):
            out.append("chọn trùng ứng viên")
        counts = {}
        for i in idx:
            counts[self.customer_ids[i]] = counts.get(self.customer_ids[i], 0) + 1
        for cust, c in counts.items():
            if c > self.m:
                out.append(f"khách {cust} có {c} mẫu > m={self.m}")
        if self.month_constraint:
            covered = {self.months[i] for i in idx}
            for t in self.distinct_months:
                if t not in covered:
                    out.append(f"tháng {t} không có mẫu")
        return out

    def is_feasible(self, sel: Iterable[int]) -> bool:
        return not self.violations(sel)

    def objective(self, sel: Iterable[int]) -> float:
        idx = list(sel)
        return float(self.risk[idx].sum()) if idx else 0.0

    def ids(self, sel: Iterable[int]) -> list:
        return [self.candidate_ids[i] for i in sorted(sel)]

    def indices_of(self, candidate_ids: Iterable[str]) -> list:
        pos = {cid: i for i, cid in enumerate(self.candidate_ids)}
        return [pos[c] for c in candidate_ids]


@dataclass
class SampleResult:
    method: str
    candidate_ids: list
    feasible: bool
    objective: float
    violations: list = field(default_factory=list)
    runtime_s: float = 0.0
    info: dict = field(default_factory=dict)


def make_result(problem: SamplingProblem, method: str, sel: Iterable[int],
                runtime_s: float = 0.0, info: Optional[dict] = None) -> SampleResult:
    sel = list(sel)
    viol = problem.violations(sel)
    return SampleResult(
        method=method,
        candidate_ids=problem.ids(sel),
        feasible=not viol,
        objective=problem.objective(sel),
        violations=viol,
        runtime_s=runtime_s,
        info=dict(info or {}),
    )
