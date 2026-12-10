"""Test bộ mô phỏng QAOA đường chéo: đối chiếu với QUBO gốc và với Statevector của qiskit."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from qiskit.circuit.library import QAOAAnsatz  # noqa: E402
from qiskit.quantum_info import SparsePauliOp, Statevector  # noqa: E402
from qiskit.transpiler import generate_preset_pass_manager  # noqa: E402

from revenue_audit.sampling import SamplingProblem  # noqa: E402
from revenue_audit.sampling.qaoa import (  # noqa: E402
    _FlattenAndTranspile,
    _QAOAWithProbabilities,
    solve_qaoa,
)
from revenue_audit.sampling.qaoa_diag import (  # noqa: E402
    DiagonalQAOASimulator,
    ising_coefficients,
)
from revenue_audit.sampling.qubo import build_qubo  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _problem(n: int = 6, seed: int = 0, k: int = 3, m: int = 1) -> SamplingProblem:
    """Bài toán nhỏ có cả ràng buộc khách (sinh slack) và ràng buộc phủ tháng."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "candidate_id": [f"C{i}" for i in range(n)],
        "customer_id": [str(i % 3) for i in range(n)],
        "month": [f"2026-0{1 + i % 2}" for i in range(n)],
        "risk_score": rng.random(n).round(4),
        "amount_vnd": rng.integers(1, 500, n) * 1000,
    })
    return SamplingProblem.from_frame(df, k=k, m=m)


def _ising(problem: SamplingProblem, penalty: float = 1.0):
    _, qubo = build_qubo(problem, penalty)
    cost_op, offset = qubo.to_ising()
    return qubo, cost_op, offset


@pytest.mark.parametrize("device", DEVICES)
def test_energies_equal_qubo_objective_for_every_bitstring(device):
    qubo, cost_op, offset = _ising(_problem())
    n = cost_op.num_qubits
    assert n > 6  # có biến slack, nên kiểm tra được cả số hạng ZZ giữa x và slack
    sim = DiagonalQAOASimulator(cost_op, reps=1, device=device)
    energies = sim.energies.cpu().numpy()
    assert energies.shape == (1 << n,)
    expected = np.array([
        qubo.objective.evaluate([(z >> i) & 1 for i in range(n)]) for z in range(1 << n)
    ])
    np.testing.assert_allclose(energies + offset, expected, atol=1e-9)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reps", [1, 3])
def test_probabilities_match_qiskit_statevector(device, reps):
    _, cost_op, _ = _ising(_problem())
    params = np.random.default_rng(100 + reps).uniform(-2 * np.pi, 2 * np.pi, 2 * reps)

    # Cùng mạch mà đường chạy Aer mô phỏng: QAOAAnsatz, gán tham số theo ansatz.parameters.
    ansatz = QAOAAnsatz(cost_op, reps=reps)
    flatten = _FlattenAndTranspile(generate_preset_pass_manager(optimization_level=1, seed_transpiler=0))
    reference = Statevector(flatten.run(ansatz.assign_parameters(params))).probabilities()

    got = DiagonalQAOASimulator(cost_op, reps=reps, device=device).probabilities(params)
    assert got.sum() == pytest.approx(1.0, abs=1e-5)
    np.testing.assert_allclose(got, reference, atol=2e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_sampling_follows_state_probabilities(device):
    _, cost_op, _ = _ising(_problem())
    sim = DiagonalQAOASimulator(cost_op, reps=2, device=device)
    params = np.array([0.4, -1.1, 0.03, 0.02])
    probs = sim.probabilities(params)

    shots = 200_000
    idx = sim.sample(params, shots, np.random.default_rng(5))
    assert idx.shape == (shots,) and idx.min() >= 0 and idx.max() < sim.dim
    freq = np.bincount(idx, minlength=sim.dim) / shots
    # Sai số lấy mẫu kỳ vọng của khoảng cách biến phân ở cỡ này là ~0.02; lấy mẫu sai khối
    # hoặc sai chỉ số cho giá trị gần 1.
    assert 0.5 * np.abs(freq - probs).sum() < 0.04
    assert sim.energies_at(idx).mean() == pytest.approx(float(probs @ sim.energies.cpu().numpy()), abs=0.05)


def test_ising_coefficients_rejects_non_diagonal_operator():
    with pytest.raises(ValueError):
        ising_coefficients(SparsePauliOp(["XZ"], [1.0]))
    h, J, const = ising_coefficients(SparsePauliOp(["IZ", "ZZ", "II"], [0.5, -2.0, 3.0]))
    np.testing.assert_allclose(h, [0.5, 0.0])
    assert J[0, 1] == -2.0 and const == 3.0


def test_solve_qaoa_diag_is_valid_and_reproducible():
    df = pd.DataFrame({
        "candidate_id": ["c0", "c1", "c2", "c3"],
        "customer_id": ["A", "A", "B", "B"],
        "month": ["2026-01", "2026-02", "2026-01", "2026-02"],
        "risk_score": [0.9, 0.2, 0.5, 0.7],
        "amount_vnd": [10, 20, 30, 40],
    })
    problem = SamplingProblem.from_frame(df, k=2, m=1)
    a = solve_qaoa(problem, reps=1, maxiter=60, seed=7, simulator="diag", device="cpu")
    b = solve_qaoa(problem, reps=1, maxiter=60, seed=7, simulator="diag", device="cpu")

    assert a.method == "qaoa"
    assert a.candidate_ids == b.candidate_ids
    assert set(a.candidate_ids) <= set(df["candidate_id"])
    assert a.feasible == (len(a.candidate_ids) == 2 and not a.violations)
    assert a.objective == pytest.approx(problem.objective(problem.indices_of(a.candidate_ids)))
    assert a.info["simulator"].startswith("diagonal statevector on cpu")
    assert a.info["n_qubits"] >= 4 and a.info["depth"] > 0
    assert 0 < a.info["optimizer_evals"] <= 60


class _TwoEvaluations:
    """Optimizer giả: đánh giá hàm mục tiêu hai lần tại cùng một điểm."""

    def minimize(self, fun, x0):
        self.values = [fun(x0), fun(x0)]
        return SimpleNamespace(x=x0, fun=self.values[-1])


@pytest.mark.parametrize("fixed, expect_equal", [(True, True), (False, False)])
def test_fixed_shot_noise_reuses_the_same_random_numbers(fixed, expect_equal):
    from revenue_audit.sampling.qaoa_diag import DiagonalQAOA

    _, cost_op, _ = _ising(_problem())
    optimizer = _TwoEvaluations()
    solver = DiagonalQAOA(optimizer, reps=1, initial_point=np.array([0.3, 0.2]), shots=256,
                          seed=3, device="cpu", fixed_shot_noise=fixed)
    result = solver.compute_minimum_eigenvalue(cost_op)
    assert (optimizer.values[0] == optimizer.values[1]) is expect_equal
    probs = result.eigenstate.binary_probabilities()
    assert sum(probs.values()) == pytest.approx(1.0)
    assert all(len(bits) == cost_op.num_qubits for bits in probs)


def test_solve_qaoa_diag_fixed_is_labelled():
    res = solve_qaoa(_problem(), reps=1, penalty=1.0, maxiter=20, seed=1, simulator="diag_fixed", device="cpu")
    assert "fixed shot noise" in res.info["simulator"]


def test_feasible_shots_ignore_slack_and_use_original_constraints():
    from revenue_audit.sampling.qaoa import _feasible_shots

    df = pd.DataFrame({
        "candidate_id": ["c0", "c1", "c2", "c3"],
        "customer_id": ["A", "A", "B", "B"],
        "month": ["2026-01", "2026-02", "2026-01", "2026-02"],
        "risk_score": [0.9, 0.2, 0.5, 0.7],
        "amount_vnd": [10, 20, 30, 40],
    })
    problem = SamplingProblem.from_frame(df, k=2, m=1)
    pos = [0, 1, 2, 3]  # biến thứ 5 trong mỗi mẫu là slack
    samples = [
        SimpleNamespace(x=[0, 1, 1, 0, 0], probability=0.25),  # c1 + c2: khả thi, mục tiêu 0.7
        SimpleNamespace(x=[1, 0, 0, 1, 1], probability=0.25),  # c0 + c3: khả thi, mục tiêu 1.6
        SimpleNamespace(x=[1, 1, 0, 0, 0], probability=0.5),   # c0 + c1: cùng khách A
    ]
    fraction, best = _feasible_shots(problem, samples, pos)
    assert fraction == pytest.approx(0.5) and best == [0, 3]
    assert _feasible_shots(problem, samples[2:], pos) == (0.0, None)
    assert _feasible_shots(problem, None, pos) == (0.0, None)


def test_selection_rule_prefers_feasible_shots_and_records_the_min_qubo_outcome():
    """Hai cách chọn chạy trên cùng seed nên có cùng các shot cuối; chỉ khác nghiệm được lấy ra."""
    problem = _problem(n=8, seed=0, k=4, m=2)
    kwargs = dict(reps=1, penalty=0.2, maxiter=25, seed=0, simulator="diag", device="cpu")
    new = solve_qaoa(problem, selection="feasible_first", **kwargs)
    old = solve_qaoa(problem, selection="min_qubo", **kwargs)

    assert new.info["selection"] == "feasible_first" and old.info["selection"] == "min_qubo"
    assert new.info["optimal_point"] == old.info["optimal_point"] and len(new.info["optimal_point"]) == 2
    assert new.info["feasible_shot_fraction"] == old.info["feasible_shot_fraction"]
    # Kết quả "min_qubo" được ghi kèm trong lần chạy mới đúng bằng lần chạy theo cách cũ.
    assert new.info["min_qubo_feasible"] == old.feasible
    assert new.info["min_qubo_objective"] == pytest.approx(old.objective)
    # Cách mới khả thi khi và chỉ khi có ít nhất một shot khả thi, và không bao giờ kém cách cũ.
    assert new.feasible == (new.info["feasible_shot_fraction"] > 0)
    if old.feasible:
        assert new.feasible and new.objective >= old.objective - 1e-9
    # Penalty 0.2 nhỏ hơn mức rủi ro, nên cực tiểu QUBO chọn thừa mẫu: hai cách phải cho kết quả khác nhau.
    assert new.feasible and not old.feasible


def test_solve_qaoa_rejects_unknown_selection():
    with pytest.raises(ValueError):
        solve_qaoa(_problem(), selection="khac")


def test_solve_qaoa_rejects_unknown_simulator():
    with pytest.raises(ValueError):
        solve_qaoa(_problem(), simulator="khong-co")


def test_aer_eigenstate_keeps_full_bit_width(monkeypatch):
    """Các qubit cao nhất bằng 0 trong mọi mẫu vẫn phải cho bitstring đủ độ rộng."""
    from qiskit_algorithms.minimum_eigensolvers import QAOA

    monkeypatch.setattr(
        QAOA, "compute_minimum_eigenvalue",
        lambda self, operator, aux_operators=None: SimpleNamespace(eigenstate={"0011": 0.75, "0001": 0.25}),
    )
    solver = _QAOAWithProbabilities.__new__(_QAOAWithProbabilities)
    res = solver.compute_minimum_eigenvalue(None)
    assert res.eigenstate.binary_probabilities() == {"0011": 0.75, "0001": 0.25}
