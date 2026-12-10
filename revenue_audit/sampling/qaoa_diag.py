"""Mô phỏng QAOA bằng statevector, tận dụng việc Hamiltonian chi phí là ma trận đường chéo.

Vẫn là mô phỏng cổ điển, không phải phần cứng lượng tử, và vẫn là đúng mạch QAOA mà qiskit
dựng (QAOAAnsatz): |+>^n rồi p lớp exp(-i·γ_k·H_C) · exp(-i·β_k·ΣX). Chỉ khác cách tính trạng thái:

- H_C (Ising sinh từ QUBO) chỉ gồm Z và ZZ nên là đường chéo. Năng lượng E(z) của cả 2^n
  bitstring được tính trước một lần; lớp chi phí là phép nhân từng phần tử với exp(-i·γ·E(z)).
- Lớp mixer là RX(2β) trên từng qubit, áp dụng tại chỗ.

Nhờ vậy không phải dịch mạch thành hàng nghìn cổng như khi chạy Aer, và bộ nhớ chỉ gồm một
statevector complex64 (2^n · 8 byte) cộng mảng năng lượng float64 (2^n · 8 byte), các mảng tạm
đều xử lý theo từng phần nhỏ: 26 qubit cần khoảng 1 GiB, 27 qubit khoảng 2 GiB, đặt trên GPU nếu
có CUDA. Tính trước đường chéo chi phí là kỹ thuật quen thuộc khi mô phỏng QAOA (ví dụ thư viện
QOKit).

Phần thuật toán giữ nguyên như đường chạy Aer trong qaoa.py: mỗi lần đánh giá lấy `shots` mẫu,
năng lượng là trung bình E(z) trên các mẫu, COBYLA tối ưu tham số, cuối cùng lấy `shots` mẫu ở
tham số tối ưu; việc chọn nghiệm từ các mẫu đó nằm ở solve_qaoa (qaoa.py). Dãy số ngẫu
nhiên khi lấy mẫu khác với Aer, nên kết quả từng seed không trùng từng bit với Aer.
tests/test_qaoa_diag.py đối chiếu phân phối xác suất với Statevector của qiskit.

Nhiễu lấy mẫu có hai chế độ (tham số `fixed_shot_noise` của DiagonalQAOA):
- False (mặc định): mỗi lần đánh giá rút mẫu độc lập, như nhiễu shot trên thiết bị thật.
- True: mọi lần đánh giá dùng lại cùng một dãy số ngẫu nhiên. Đây là hành vi của đường chạy
  Aer, vì AerSamplerV2(seed=s) đặt seed_simulator = s cho từng lần chạy mạch; COBYLA khi đó
  tối ưu một hàm tất định. Dùng chế độ này khi cần đối chứng với kết quả Aer.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from qiskit.quantum_info import SparsePauliOp
from qiskit.result import QuasiDistribution
from qiskit_algorithms.minimum_eigensolvers import (
    SamplingMinimumEigensolver,
    SamplingMinimumEigensolverResult,
)

DEFAULT_SHOTS = 1024  # bằng default_shots của AerSamplerV2 dùng ở đường chạy Aer
# Các phép tính trên statevector chia thành phần nhỏ để mảng tạm không đáng kể so với 2^n:
_PHASE_CHUNK = 1 << 21  # số phần tử mỗi lượt khi nhân pha
_PARTS = 16  # số phần khi áp mixer và khi cộng xác suất theo khối
_SAMPLE_BATCH_ELEMS = 1 << 21  # số phần tử float64 mỗi lượt khi chọn mẫu trong khối
_MEMORY_MARGIN = 1.12  # hệ số dự phòng cho mảng tạm khi kiểm tra bộ nhớ GPU


def ising_coefficients(operator: SparsePauliOp) -> tuple[np.ndarray, np.ndarray, float]:
    """Tách toán tử Ising đường chéo thành (h, J, c): E = c + Σ h_i·s_i + Σ_{i<j} J_ij·s_i·s_j.

    s_i = +1 khi bit i bằng 0 và -1 khi bit i bằng 1 (trị riêng của Z_i). J là tam giác trên.
    """
    paulis = operator.paulis
    if np.any(paulis.x):
        raise ValueError("Toán tử chi phí phải là đường chéo (chỉ gồm I và Z).")
    if np.any(paulis.phase):
        raise ValueError("Toán tử chi phí có pha Pauli khác 0, không hỗ trợ.")
    coeffs = np.asarray(operator.coeffs)
    if coeffs.size and np.max(np.abs(coeffs.imag)) > 1e-9:
        raise ValueError("Hệ số của toán tử chi phí phải là số thực.")

    n = operator.num_qubits
    h = np.zeros(n)
    J = np.zeros((n, n))
    const = 0.0
    for z_row, c in zip(paulis.z, coeffs.real):
        idx = np.flatnonzero(z_row)
        if len(idx) == 0:
            const += float(c)
        elif len(idx) == 1:
            h[idx[0]] += c
        elif len(idx) == 2:
            J[idx[0], idx[1]] += c
        else:
            raise ValueError("Chỉ hỗ trợ số hạng có tối đa 2 toán tử Z (Ising sinh từ QUBO).")
    return h, J, const


class DiagonalQAOASimulator:
    """Statevector của mạch QAOA chuẩn (mixer ΣX) cho một toán tử chi phí đường chéo.

    Thứ tự tham số giống QAOAAnsatz: [β_0..β_{p-1}, γ_0..γ_{p-1}]. Bit i của chỉ số trạng thái
    là qubit i (little-endian như qiskit).
    """

    def __init__(self, operator: SparsePauliOp, reps: int, device: str | None = None):
        import torch  # import trễ: chỉ cần torch khi dùng bộ mô phỏng này

        self._torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.num_qubits = int(operator.num_qubits)
        self.reps = int(reps)
        self.dim = 1 << self.num_qubits
        self._check_memory()
        h, J, const = ising_coefficients(operator)
        self.energies = self._build_energies(h, J, const)

    def _check_memory(self) -> None:
        """Báo lỗi sớm nếu GPU không đủ chỗ, thay vì để driver tràn sang RAM và chạy rất chậm."""
        if self.device.type != "cuda":
            return
        torch = self._torch
        free, _total = torch.cuda.mem_get_info(self.device)
        free += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
        need = int(16 * self.dim * _MEMORY_MARGIN)  # statevector complex64 + năng lượng float64
        if need > free:
            raise MemoryError(
                f"{self.num_qubits} qubit cần ~{need / 2**30:.1f} GiB trên GPU, "
                f"chỉ còn {free / 2**30:.1f} GiB trống."
            )

    def _build_energies(self, h: np.ndarray, J: np.ndarray, const: float):
        """E(z) cho mọi z, dựng bằng cách nhân đôi: thêm lần lượt từng bit k."""
        torch = self._torch
        n = self.num_qubits
        energies = torch.empty(self.dim, dtype=torch.float64, device=self.device)
        energies[0] = const + float(h.sum()) + float(J.sum())  # z = 0: mọi spin bằng +1
        buf = torch.empty(max(self.dim // 2, 1), dtype=torch.float64, device=self.device)
        for k in range(n):
            size = 1 << k
            # buf[z] = Σ_{j<k} J_jk · s_j(z) với z < 2^k
            buf[0] = 0.0
            for j in range(k):
                half = 1 << j
                c = float(J[j, k])
                buf[half:2 * half] = buf[:half]
                buf[half:2 * half].sub_(c)
                buf[:half].add_(c)
            # Bật bit k đổi s_k từ +1 thành -1; các bit cao hơn k vẫn bằng 0 (spin +1).
            shift = float(h[k] + J[k, k + 1:].sum())
            energies[size:2 * size] = buf[:size]
            energies[size:2 * size].add_(shift).mul_(-2.0).add_(energies[:size])
        del buf
        if self.device.type == "cuda":
            torch.cuda.empty_cache()  # trả vùng nhớ của buf để statevector dùng
        return energies

    def _apply_cost(self, psi, gamma: float) -> None:
        torch = self._torch
        for start in range(0, self.dim, _PHASE_CHUNK):
            stop = start + _PHASE_CHUNK
            # Rút pha về [0, 2π) ở float64 trước khi hạ xuống float32 để không mất độ chính xác.
            theta = torch.remainder(self.energies[start:stop] * (-gamma), 2.0 * math.pi)
            theta = theta.to(torch.float32)
            psi[start:stop] *= torch.complex(torch.cos(theta), torch.sin(theta))

    def _apply_mixer(self, psi, beta: float) -> None:
        # exp(-i·β·X) = cos β · I - i · sin β · X trên từng qubit
        c, neg_is = math.cos(beta), -1j * math.sin(beta)
        for q in range(self.num_qubits):
            pair = psi.view(-1, 2, 1 << q)  # [các bit cao, bit q, các bit thấp]
            n_high, _, n_low = pair.shape
            # Cắt theo chiều dài hơn để mỗi phần (và bản sao tạm của nó) đều nhỏ.
            if n_high >= n_low:
                step = max(n_high // _PARTS, 1)
                parts = (pair[r:r + step] for r in range(0, n_high, step))
            else:
                step = max(n_low // _PARTS, 1)
                parts = (pair[:, :, r:r + step] for r in range(0, n_low, step))
            for part in parts:
                a, b = part[:, 0, :], part[:, 1, :]
                a_old = a.clone()
                a.mul_(c).add_(b, alpha=neg_is)
                b.mul_(c).add_(a_old, alpha=neg_is)

    def statevector(self, params):
        """Trạng thái sau mạch QAOA, tensor complex64 trên self.device."""
        torch = self._torch
        params = np.asarray(params, dtype=float).ravel()
        if params.size != 2 * self.reps:
            raise ValueError(f"Cần {2 * self.reps} tham số (β rồi γ), nhận được {params.size}.")
        betas, gammas = params[:self.reps], params[self.reps:]
        psi = torch.full((self.dim,), self.dim ** -0.5, dtype=torch.complex64, device=self.device)
        for beta, gamma in zip(betas, gammas):
            self._apply_cost(psi, float(gamma))
            self._apply_mixer(psi, float(beta))
        return psi

    @staticmethod
    def _abs2(amplitudes):
        """|ψ|² ở float64 cho một phần nhỏ của statevector."""
        re, im = amplitudes.real.double(), amplitudes.imag.double()
        return re.square_().add_(im.square_())

    def probabilities(self, params) -> np.ndarray:
        """Xác suất của mọi bitstring (dùng cho kiểm thử với số qubit nhỏ)."""
        return self._abs2(self.statevector(params)).cpu().numpy()

    def sample(self, params, shots: int, rng: np.random.Generator) -> np.ndarray:
        """Lấy `shots` chỉ số trạng thái theo |ψ|², bằng CDF nghịch đảo hai tầng.

        Chia 2^n biên độ thành các khối; chọn khối theo tổng xác suất của khối, rồi chọn phần
        tử trong khối. CDF tính ở float64 nhưng chỉ trên tổng khối và trên các khối được chọn,
        nên không cần mảng xác suất nào dài 2^n.
        """
        torch = self._torch
        psi = self.statevector(params)
        rows = 1 << (self.num_qubits // 2)
        cols = self.dim // rows
        blocks = psi.view(rows, cols)

        block_sum = torch.empty(rows, dtype=torch.float64, device=self.device)
        step = max(rows // _PARTS, 1)
        for r in range(0, rows, step):
            block_sum[r:r + step] = self._abs2(blocks[r:r + step]).sum(dim=1)
        block_cdf = torch.cumsum(block_sum, dim=0)

        u = torch.as_tensor(rng.random((2, shots)), dtype=torch.float64, device=self.device)
        bi = torch.searchsorted(block_cdf, u[0] * block_cdf[-1], right=True).clamp_(max=rows - 1)
        ci = torch.empty(shots, dtype=torch.long, device=self.device)
        batch = max(_SAMPLE_BATCH_ELEMS // cols, 1)
        for start in range(0, shots, batch):
            sel = slice(start, start + batch)
            inner_cdf = torch.cumsum(self._abs2(blocks[bi[sel]]), dim=1)
            target = (u[1, sel] * inner_cdf[:, -1]).unsqueeze(1)
            ci[sel] = torch.searchsorted(inner_cdf, target, right=True).squeeze(1)
        ci.clamp_(max=cols - 1)
        return (bi * cols + ci).cpu().numpy()

    def energies_at(self, indices: np.ndarray) -> np.ndarray:
        torch = self._torch
        idx = torch.as_tensor(np.asarray(indices), dtype=torch.long, device=self.device)
        return self.energies[idx].cpu().numpy()


class DiagonalQAOA(SamplingMinimumEigensolver):
    """QAOA dùng DiagonalQAOASimulator, cắm được vào MinimumEigenOptimizer như QAOA của qiskit."""

    def __init__(
        self,
        optimizer,
        reps: int = 1,
        initial_point: np.ndarray | None = None,
        shots: int = DEFAULT_SHOTS,
        seed: int | None = None,
        device: str | None = None,
        callback: Callable[[int, list, float, dict[str, Any]], None] | None = None,
        fixed_shot_noise: bool = False,
    ):
        if fixed_shot_noise and seed is None:
            raise ValueError("fixed_shot_noise=True cần seed.")
        self.optimizer = optimizer
        self.reps = int(reps)
        self.initial_point = initial_point
        self.shots = int(shots)
        self.seed = seed
        self.device = device
        self.callback = callback
        self.fixed_shot_noise = bool(fixed_shot_noise)
        self.device_used: str | None = None

    @classmethod
    def supports_aux_operators(cls) -> bool:
        # MinimumEigenOptimizer chỉ nhận solver trả lời True ở đây; aux_operators thật sự
        # không được hỗ trợ (xem compute_minimum_eigenvalue).
        return True

    def compute_minimum_eigenvalue(self, operator, aux_operators=None):
        if aux_operators is not None:
            raise ValueError("DiagonalQAOA không hỗ trợ aux_operators.")

        sim = DiagonalQAOASimulator(operator, self.reps, self.device)
        self.device_used = str(sim.device)
        # Luồng ngẫu nhiên lấy mẫu tách khỏi luồng sinh điểm khởi tạo (cùng seed, khác nhánh).
        stream = None if self.seed is None else [int(self.seed), 1]
        rng = np.random.default_rng(stream)
        x0 = self.initial_point
        if x0 is None:
            x0 = rng.uniform(-2 * np.pi, 2 * np.pi, 2 * self.reps)
        x0 = np.asarray(x0, dtype=float)

        def sampling_rng() -> np.random.Generator:
            # Nhiễu cố định: mỗi lần lấy mẫu bắt đầu lại từ cùng một trạng thái ngẫu nhiên.
            return np.random.default_rng(stream) if self.fixed_shot_noise else rng

        n_evals = 0

        def energy(params) -> float:
            nonlocal n_evals
            idx = sim.sample(params, self.shots, sampling_rng())
            value = float(sim.energies_at(idx).mean())
            n_evals += 1
            if self.callback is not None:
                self.callback(n_evals, list(np.asarray(params, dtype=float)), value, {})
            return value

        opt = self.optimizer.minimize(fun=energy, x0=x0)
        final = sim.sample(opt.x, self.shots, sampling_rng())
        states, counts = np.unique(final, return_counts=True)
        width = sim.num_qubits
        # Khóa là chuỗi bit đủ độ rộng: QuasiDistribution giữ đúng số qubit kể cả khi các
        # qubit cao nhất đều bằng 0 trong mọi mẫu.
        eigenstate = QuasiDistribution(
            {format(int(s), f"0{width}b"): int(c) / self.shots for s, c in zip(states, counts)},
            shots=self.shots,
        )
        final_energies = sim.energies_at(states)
        best = int(np.argmin(final_energies))

        result = SamplingMinimumEigensolverResult()
        result.eigenvalue = complex(float(opt.fun))
        result.eigenstate = eigenstate
        result.optimal_point = np.asarray(opt.x, dtype=float)  # cùng tên với kết quả của qiskit QAOA
        result.best_measurement = {
            "state": int(states[best]),
            "bitstring": format(int(states[best]), f"0{width}b"),
            "value": complex(float(final_energies[best])),
            "probability": int(counts[best]) / self.shots,
        }

        del sim
        if self.device_used.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()
        return result
