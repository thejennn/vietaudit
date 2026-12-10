"""Kiểm thử hiệu chỉnh bộ sinh theo dữ liệu thật (revenue_audit/data/calibrate.py, generator.py).

Module under test: calibrate.load_calibration, generator._sample_amount và phần chọn thuế suất.
Test cũ liên quan: tests/test_generator.py (cấu trúc, tỷ lệ lỗi), tests/test_matching.py (confidence).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from revenue_audit.data import generator as gen  # noqa: E402
from revenue_audit.data.calibrate import load_calibration  # noqa: E402


@pytest.fixture(scope="module")
def cal():
    return load_calibration()


@pytest.fixture(scope="module")
def bundle():
    return gen.generate(seed=42, n=4000)


def test_calibration_file_is_aggregate_only(cal):
    assert cal["n_named_invoices"] > 3000
    assert len(cal["amount_quantiles_vnd"]) == 101
    assert all(a <= b for a, b in zip(cal["amount_quantiles_vnd"], cal["amount_quantiles_vnd"][1:]))
    assert 0 < cal["vat_8_share"] < 1
    assert set(cal) == {"source", "amount_grid", "amount_quantiles_vnd", "n_named_invoices", "vat_8_share"}


def test_sampled_amounts_follow_real_quantiles(cal):
    rng = np.random.default_rng(0)
    sample = np.array([gen._sample_amount(rng) for _ in range(20000)])
    # Kiểm tra theo xác suất tích lũy: tỷ lệ mẫu nhỏ hơn phân vị thật phải xấp xỉ p/100.
    # (So theo giá trị không ổn định ở đuôi dài: p90 ~ 36 triệu, p99 ~ 1 tỷ.)
    for p in (10, 50, 90):
        frac = float((sample <= cal["amount_quantiles_vnd"][p]).mean())
        assert abs(frac - p / 100) < 0.01, (p, frac)


def test_bench_vat_mix_follows_real_share(bundle, cal):
    inv = bundle["tables"]["invoices"]
    rates = inv["tax_vnd"] / inv["amount_vnd"]
    share_8 = float(np.isclose(rates, 0.08, atol=0.001).mean())
    assert abs(share_8 - cal["vat_8_share"]) <= 0.03


def test_bench_has_no_random_confidence(bundle):
    assert set(bundle["transactions"]["match_confidence"].unique()) <= {1.0, 0.5}


def test_manifest_documents_calibration_and_gaps(bundle):
    m = bundle["manifest"]
    assert m["generator_version"] == "v1.1"
    assert m["calibration"]["n_named_invoices"] > 0
    assert m["not_calibrated"]
    assert m["removed_v1_1"]
