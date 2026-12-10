"""QAOA chạy bằng mô phỏng cổ điển, qua MinimumEigenOptimizer.

Đây là mô phỏng mạch lượng tử trên CPU, không chạy trên phần cứng lượng tử. Thời gian
đo được là chi phí mô phỏng, không phải tốc độ phần cứng.

Ba bộ mô phỏng:
- "aer" (mặc định): qiskit-aer SamplerV2, lấy mẫu 1024 shot; dùng được tới ~24 qubit trên máy thường.
- "statevector": StatevectorSampler của qiskit; tốn RAM hơn nhiều với cùng số qubit.
- "diag": statevector tận dụng Hamiltonian chi phí đường chéo (qaoa_diag.py), chạy trên GPU nếu
  có CUDA. Cùng mạch và cùng thuật toán, 1024 shot; dùng cho số qubit lớn (26 qubit cần ~1 GiB).
  Mỗi lần đánh giá rút mẫu độc lập.
- "diag_fixed": như "diag" nhưng mọi lần đánh giá dùng lại cùng dãy số ngẫu nhiên, giống cách
  AerSamplerV2(seed=...) hoạt động ở "aer". Dùng để đối chứng với kết quả Aer.
"""

from __future__ import annotations

import time

import numpy as np
from qiskit.circuit.library import QAOAAnsatz
from qiskit.result import QuasiDistribution
from qiskit.primitives import StatevectorSampler
from qiskit.transpiler import generate_preset_pass_manager
from qiskit_algorithms.minimum_eigensolvers import QAOA
from qiskit_algorithms.optimizers import COBYLA
from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
from qiskit_optimization.algorithms import MinimumEigenOptimizer

from .problem import SampleResult, SamplingProblem, make_result
from .qubo import DEFAULT_PENALTY, build_qubo, var_name

SIMULATORS = ("aer", "statevector", "diag", "diag_fixed")
SELECTIONS = ("feasible_first", "min_qubo")


class QubitLimitError(RuntimeError):
    """Số qubit vượt giới hạn mô phỏng (statevector tăng theo 2^qubit)."""


class _FlattenAndTranspile:
    """Phân rã mạch QAOA (PauliEvolution) rồi dịch sang cổng cơ sở trước khi mô phỏng.

    Nếu không làm vậy, StatevectorSampler gọi PauliEvolutionGate.to_matrix() và cấp phát
    ma trận dày 2^n x 2^n (n=8 đã cần 16 GiB). Aer cũng không nhận cổng QAOA/PauliEvolution.
    """

    def __init__(self, pass_manager):
        self.pass_manager = pass_manager

    def run(self, circuit, **_kwargs):
        return self.pass_manager.run(circuit.decompose(reps=4))


class _QAOAWithProbabilities(QAOA):
    """QAOA trả eigenstate dạng dict xác suất (đã chia số shot).

    qiskit-optimization coi dict là biên độ và bình phương lại, nên xác suất 1/1024 thành
    ~1e-6 bị lọc hết và MinimumEigenOptimizer ném IndexError. Ở đây đổi sang
    QuasiDistribution để giữ nguyên xác suất.

    Khóa giữ nguyên dạng chuỗi bit: nếu đổi sang số nguyên, QuasiDistribution suy độ rộng từ
    khóa lớn nhất, và khi các qubit cao nhất bằng 0 trong mọi mẫu thì nghiệm bị thiếu biến.
    """

    def compute_minimum_eigenvalue(self, operator, aux_operators=None):
        res = super().compute_minimum_eigenvalue(operator, aux_operators)
        if isinstance(res.eigenstate, dict):
            probs = {str(bits): float(p) for bits, p in res.eigenstate.items()}
            res.eigenstate = QuasiDistribution(probs)
        return res


def _make_sampler(simulator: str, seed: int | None):
    if simulator == "aer":
        return AerSamplerV2(seed=seed) if seed is not None else AerSamplerV2()
    if simulator == "statevector":
        return StatevectorSampler(seed=seed) if seed is not None else StatevectorSampler()
    raise ValueError(f"simulator phải thuộc {SIMULATORS}, nhận được {simulator!r}")


def solve_qaoa(
    problem: SamplingProblem,
    reps: int = 1,
    penalty: float = DEFAULT_PENALTY,
    maxiter: int = 200,
    max_qubits: int = 24,
    seed: int | None = None,
    simulator: str = "aer",
    device: str | None = None,
    selection: str = "feasible_first",
) -> SampleResult:
    """Giải bài toán chọn mẫu bằng QAOA mô phỏng.

    `device` chỉ dùng cho simulator "diag" / "diag_fixed" ("cuda", "cpu"; mặc định tự chọn).

    `selection` quyết định nghiệm lấy từ các shot của lần đo cuối:
    - "feasible_first" (mặc định): trong các shot có tập chọn thỏa ràng buộc gốc, lấy tập có
      tổng rủi ro lớn nhất; nếu không shot nào khả thi thì lấy bitstring có giá trị QUBO thấp nhất.
    - "min_qubo": luôn lấy bitstring có giá trị QUBO thấp nhất, kể cả khi nó vi phạm ràng buộc
      (cách chọn dùng trước ngày 2026-11-12).
    Kết quả của cách "min_qubo" luôn được ghi kèm trong info (min_qubo_feasible,
    min_qubo_objective) để so sánh hai cách trên cùng một lần chạy.
    """
    if simulator not in SIMULATORS:
        raise ValueError(f"simulator phải thuộc {SIMULATORS}, nhận được {simulator!r}")
    if selection not in SELECTIONS:
        raise ValueError(f"selection phải thuộc {SELECTIONS}, nhận được {selection!r}")
    qp, qubo = build_qubo(problem, penalty)
    n_qubits = qubo.get_num_binary_vars()
    if n_qubits > max_qubits:
        raise QubitLimitError(
            f"QUBO cần {n_qubits} qubit > giới hạn mô phỏng {max_qubits}"
        )

    cost_op, _ = qubo.to_ising()
    transpiler = _FlattenAndTranspile(generate_preset_pass_manager(optimization_level=1, seed_transpiler=0))
    depth = transpiler.run(QAOAAnsatz(cost_op, reps=reps)).depth()

    counter = {"evals": 0}

    def _callback(eval_count, params, mean, metadata):  # noqa: ARG001
        counter["evals"] = max(counter["evals"], int(eval_count))

    # Điểm khởi tạo mặc định của qiskit-algorithms lấy từ RNG toàn cục không cố định, nên
    # phải truyền điểm khởi tạo theo seed để kết quả tái lập được.
    initial_point = None
    if seed is not None:
        initial_point = np.random.default_rng(seed).uniform(-2 * np.pi, 2 * np.pi, 2 * reps)

    use_diag = simulator in ("diag", "diag_fixed")
    if use_diag:
        from .qaoa_diag import DiagonalQAOA

        qaoa = DiagonalQAOA(
            optimizer=COBYLA(maxiter=maxiter),
            reps=reps,
            initial_point=initial_point,
            seed=seed,
            device=device,
            callback=_callback,
            fixed_shot_noise=(simulator == "diag_fixed"),
        )
    else:
        qaoa = _QAOAWithProbabilities(
            sampler=_make_sampler(simulator, seed),
            optimizer=COBYLA(maxiter=maxiter),
            reps=reps,
            initial_point=initial_point,
            callback=_callback,
            transpiler=transpiler,
        )

    t0 = time.perf_counter()
    res = MinimumEigenOptimizer(qaoa).solve(qubo)
    runtime = time.perf_counter() - t0

    # Vị trí của các biến ứng viên x0..x{n-1} trong vector nghiệm QUBO (phần còn lại là slack).
    names = [v.name for v in res.variables]
    pos = [names.index(var_name(i)) for i in range(problem.n)]
    min_qubo_sel = [i for i in range(problem.n) if res.x[pos[i]] > 0.5]
    feasible_fraction, best_feasible_sel = _feasible_shots(problem, res.samples, pos)
    use_feasible = selection == "feasible_first" and best_feasible_sel is not None
    sel = best_feasible_sel if use_feasible else min_qubo_sel
    optimal_point = getattr(res.min_eigen_solver_result, "optimal_point", None)

    if use_diag:
        noise = ", fixed shot noise" if simulator == "diag_fixed" else ""
        simulator_label = f"diagonal statevector on {qaoa.device_used} (classical simulation, shots{noise})"
    else:
        simulator_label = {
            "aer": "qiskit-aer SamplerV2 (classical simulation, shots)",
            "statevector": "StatevectorSampler (classical simulation)",
        }[simulator]
    return make_result(
        problem,
        "qaoa",
        sel,
        runtime,
        {
            "reps": reps,
            "penalty": penalty,
            "n_qubits": n_qubits,
            "depth": depth,
            "optimizer_evals": counter["evals"],
            "maxiter": maxiter,
            "seed": seed,
            "simulator": simulator_label,
            "selection": selection,
            # Tỉ lệ shot của lần đo cuối cho tập chọn thỏa ràng buộc gốc.
            "feasible_shot_fraction": feasible_fraction,
            # Kết quả nếu chọn theo giá trị QUBO thấp nhất, ghi lại để so sánh hai cách chọn.
            "min_qubo_feasible": problem.is_feasible(min_qubo_sel),
            "min_qubo_objective": problem.objective(min_qubo_sel),
            # Tham số [β_0.., γ_0..] sau tối ưu: đủ để dựng lại trạng thái cuối mà không tối ưu lại.
            "optimal_point": None if optimal_point is None else [float(v) for v in optimal_point],
        },
    )


def _feasible_shots(problem: SamplingProblem, samples, pos: list[int]) -> tuple[float, list[int] | None]:
    """Xét phần biến ứng viên (bỏ biến slack) của từng bitstring đo được ở lần đo cuối.

    Trả về (tỉ lệ shot cho tập chọn khả thi theo ràng buộc gốc, tập khả thi có tổng rủi ro lớn
    nhất hoặc None nếu không shot nào khả thi). `samples` đã xếp theo giá trị QUBO tăng dần, nên
    khi hai tập khả thi bằng điểm thì giữ tập có giá trị QUBO thấp hơn.
    """
    fraction, best_sel, best_value = 0.0, None, None
    for sample in samples or []:
        chosen = [i for i in range(problem.n) if sample.x[pos[i]] > 0.5]
        if problem.is_feasible(chosen):
            fraction += float(sample.probability)
            value = problem.objective(chosen)
            if best_value is None or value > best_value + 1e-12:
                best_sel, best_value = chosen, value
    return fraction, best_sel
