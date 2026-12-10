"""Ánh xạ bài toán chọn mẫu sang QuadraticProgram (qiskit-optimization) rồi sang QUBO.

Biến x0..x{n-1} nhị phân, objective tuyến tính âm (đưa về minimize). Ràng buộc tuyến tính:
số mẫu == K, mỗi khách <= m, mỗi tháng >= 1 (khi bật). QuadraticProgramToQubo đổi bất đẳng
thức thành số hạng phạt với biến slack; hệ số phạt `penalty` là tham số.
"""

from __future__ import annotations

from qiskit_optimization import QuadraticProgram
from qiskit_optimization.converters import QuadraticProgramToQubo

from .problem import SamplingProblem

DEFAULT_PENALTY = 2.0  # > 1 vì mỗi ứng viên thêm vào chỉ tăng tối đa 1 đơn vị risk


def var_name(i: int) -> str:
    return f"x{i}"


def build_quadratic_program(problem: SamplingProblem) -> QuadraticProgram:
    n = problem.n
    qp = QuadraticProgram("revenue_sampling")
    for i in range(n):
        qp.binary_var(name=var_name(i))

    qp.linear_constraint({var_name(i): 1 for i in range(n)}, "==", problem.k, name="cardinality")

    by_customer: dict = {}
    by_month: dict = {}
    for i in range(n):
        by_customer.setdefault(problem.customer_ids[i], []).append(i)
        by_month.setdefault(problem.months[i], []).append(i)

    # Ràng buộc thừa không đưa vào QUBO: khách có <= m ứng viên luôn thỏa; tháng chỉ có
    # 1 ứng viên thì ràng buộc >= 1 thành đẳng thức (không sinh biến slack).
    # Mục đích: giảm số qubit (mỗi bất đẳng thức thêm ~log2 bit slack).
    for j, idx in enumerate(by_customer.values()):
        if len(idx) > problem.m:
            qp.linear_constraint({var_name(i): 1 for i in idx}, "<=", problem.m, name=f"cust_{j}")

    if problem.month_constraint:
        for j, idx in enumerate(by_month.values()):
            sense = "==" if len(idx) == 1 else ">="
            qp.linear_constraint({var_name(i): 1 for i in idx}, sense, 1, name=f"month_{j}")

    qp.minimize(linear={var_name(i): -float(problem.risk[i]) for i in range(n)})
    return qp


def build_qubo(problem: SamplingProblem, penalty: float = DEFAULT_PENALTY):
    """Trả về (QuadraticProgram gốc, QUBO không ràng buộc)."""
    qp = build_quadratic_program(problem)
    qubo = QuadraticProgramToQubo(penalty=penalty).convert(qp)
    return qp, qubo
