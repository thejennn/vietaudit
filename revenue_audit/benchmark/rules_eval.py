"""Chấm rule engine trên RevenueAudit-Bench v2 bằng ground truth.

Chỉ module này đọc ground_truth.csv. Rule (engine.py) không import file này.

Cách dùng:
    python -m revenue_audit.benchmark.rules_eval --bench data/bench_v2 --out data/processed/rules_eval_bench_v2.json

Các chỉ số (theo dòng giao dịch):
- detect_rate[mã lỗi][split]: tỷ lệ giao dịch lỗi bị ít nhất một tín hiệu thuộc mã đó bắt được.
- fp_clean: số giao dịch sạch bị bất kỳ tín hiệu nào gắn cờ, trên tổng giao dịch sạch.
- Ghi chú: lỗi trùng (REV-DUP) tạo cặp, nên giao dịch "donor" hợp lệ cùng số hóa đơn cũng bị gắn cờ.
  Cặp này được đếm là FP ở mức dòng, cần đọc cùng cột donor khi báo cáo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from revenue_audit.rules.engine import SIGNAL_CATALOG, load_and_run

ERROR_CODES = ["REV-CUT-01", "REV-DUP-01", "REV-EXI-01"]


def evaluate(bench_dir: Path) -> dict:
    bench_dir = Path(bench_dir)
    flags = load_and_run(bench_dir)
    gt = pd.read_csv(bench_dir / "ground_truth.csv", dtype=str)
    gt["is_error"] = gt["is_error"].str.lower().eq("true")
    m = gt.merge(flags, on="txn_id", how="left", validate="one_to_one")
    signals = list(SIGNAL_CATALOG)
    m[signals] = m[signals].fillna(False).astype(bool)

    fam_cols = {
        code: [s for s, c in SIGNAL_CATALOG.items() if c == code] for code in ERROR_CODES
    }
    any_fire = m[signals].any(axis=1)

    result: dict = {"n_transactions": int(len(m)), "n_errors": int(m["is_error"].sum())}

    detect: dict[str, dict[str, float]] = {}
    for code in ERROR_CODES:
        fam = m[fam_cols[code]].any(axis=1)
        per_split = {}
        for split, grp in m[m["error_code"] == code].groupby("split"):
            per_split[split] = {
                "detected": int(fam[grp.index].sum()),
                "total": int(len(grp)),
                "recall": round(float(fam[grp.index].mean()), 4),
            }
        overall_mask = m["error_code"] == code
        per_split["overall"] = {
            "detected": int(fam[overall_mask].sum()),
            "total": int(overall_mask.sum()),
            "recall": round(float(fam[overall_mask].mean()), 4),
        }
        detect[code] = per_split
    result["detect"] = detect

    clean = ~m["is_error"]
    result["fp_clean"] = {
        "flagged": int(any_fire[clean].sum()),
        "clean_total": int(clean.sum()),
        "rate": round(float(any_fire[clean].mean()), 4),
    }

    # Từng tín hiệu: bắt được bao nhiêu lỗi đúng mã, và bao nhiêu dòng sạch bị bắt.
    per_signal = {}
    for s, code in SIGNAL_CATALOG.items():
        hit_err = int((m[s] & (m["error_code"] == code)).sum())
        hit_clean = int((m[s] & clean).sum())
        per_signal[s] = {"code": code, "true_hits": hit_err, "clean_hits": hit_clean}
    result["per_signal"] = per_signal
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", default="data/bench_v2", help="thư mục bộ benchmark")
    p.add_argument("--out", default="data/processed/rules_eval_bench_v2.json", help="file JSON kết quả")
    args = p.parse_args()

    res = evaluate(Path(args.bench))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
