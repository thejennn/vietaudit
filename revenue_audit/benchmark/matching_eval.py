"""Chấm bước ghép hóa đơn với bút toán 511 khi sổ cái có nhiễu (EXP-MATCH).

Trên RevenueAudit-Bench v2 gốc, khóa (số hóa đơn, khách hàng, số tiền) của hóa đơn và bút toán
trùng nhau, nên ghép exact đúng 100% và không thử thách gì. Thí nghiệm này làm nhiễu sổ cái có
kiểm soát rồi chạy lại matching/entity_resolution.py, so với liên kết đúng đã biết trước.

Liên kết đúng lấy từ cách bộ dữ liệu được sinh: dòng i của invoices ứng với dòng i của
ledger_entries (hàm truth_links kiểm tra điều này); bút toán ghi trùng có entry_id thêm hậu tố "D".

Bốn kiểu nhiễu, mỗi bút toán bị nhiễu nhận đúng một kiểu, chia đều:
- invoice_typo: sai một chữ số trong số hóa đơn (cả cột invoice_no và phần mô tả).
- amount_small: số tiền lệch 0,1–0,3%.
- amount_large: số tiền lệch 0,5–0,9% (vẫn trong cửa sổ 1% của ghép mờ).
- missing_ref: bút toán không ghi số hóa đơn.

Ngoài ra thêm bút toán gây nhầm ("decoy") cho một phần hóa đơn: cùng khách hàng, cùng số tiền,
ngày ghi sổ lệch 1–3 ngày, số hóa đơn liền kề. Đây là bút toán của giao dịch khác.

Chỉ số (tính theo hóa đơn):
- precision = số liên kết đúng / số liên kết được tạo.
- recall = số liên kết đúng / số hóa đơn có bút toán thật.
- wrong_auto_accepted: liên kết sai mà không bị gắn cờ needs_review.

Cách dùng:
    python -m revenue_audit.benchmark.matching_eval --bench data/bench_v2 --out data/processed/matching_eval_bench_v2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from revenue_audit.data.loader import load_source_tables
from revenue_audit.matching.entity_resolution import build_transactions

NOISE_KINDS = ("invoice_typo", "amount_small", "amount_large", "missing_ref")
NOISE_LEVELS = (0.0, 0.05, 0.15, 0.30)
DECOY_RATE = 0.10
SEEDS = (0, 1, 2, 3, 4)


def _txn_ids(invoices: pd.DataFrame) -> pd.Series:
    return "TX" + invoices["order_id"].str[2:]


def truth_links(tables: dict[str, pd.DataFrame]) -> dict[str, set[str]]:
    """txn_id -> tập entry_id đúng (hai phần tử nếu bút toán bị ghi trùng)."""
    inv = tables["invoices"].reset_index(drop=True)
    led = tables["ledger_entries"].reset_index(drop=True)
    n = len(inv)
    base = led.iloc[:n].reset_index(drop=True)
    extra = led.iloc[n:]
    same = ((base["invoice_no"].to_numpy() == inv["invoice_no"].to_numpy())
            & (base["customer_id"].to_numpy() == inv["customer_id"].to_numpy())
            & (base["amount_vnd"].to_numpy() == inv["amount_vnd"].to_numpy()))
    if len(base) != n or not same.all():
        raise ValueError("Bảng invoices và ledger_entries không thẳng hàng theo dòng; "
                         "không suy ra được liên kết đúng.")
    if not extra["entry_id"].str.endswith("D").all():
        raise ValueError("Các bút toán thừa phải là bút toán ghi trùng (entry_id kết thúc bằng 'D').")
    truth = {t: {e} for t, e in zip(_txn_ids(inv), base["entry_id"])}
    by_entry = dict(zip(base["entry_id"], _txn_ids(inv)))
    for dup in extra["entry_id"]:
        truth[by_entry[dup[:-1]]].add(dup)
    return truth


def _typo(invoice_no: str, rng: np.random.Generator) -> str:
    """Thay một chữ số bằng chữ số khác."""
    digits = [i for i, ch in enumerate(invoice_no) if ch.isdigit()]
    pos = int(rng.choice(digits))
    new = str((int(invoice_no[pos]) + int(rng.integers(1, 10))) % 10)
    return invoice_no[:pos] + new + invoice_no[pos + 1:]


def _neighbour(invoice_no: str) -> str:
    """Số hóa đơn liền kề (phần số cộng 1, giữ nguyên độ rộng)."""
    head = invoice_no.rstrip("0123456789")
    num = invoice_no[len(head):]
    return head + str(int(num) + 1).zfill(len(num))


def perturb_ledger(tables: dict[str, pd.DataFrame], noise_rate: float, decoy_rate: float,
                   seed: int) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """Trả về (bản sao các bảng với sổ cái đã làm nhiễu, txn_id -> kiểu nhiễu).

    Chỉ làm nhiễu bút toán không bị ghi trùng, để liên kết đúng của mỗi hóa đơn bị nhiễu là duy nhất.
    """
    rng = np.random.default_rng(seed)
    inv = tables["invoices"].reset_index(drop=True)
    led = tables["ledger_entries"].reset_index(drop=True).copy()
    n = len(inv)
    txn = _txn_ids(inv).to_numpy()
    has_twin = led["entry_id"].iloc[:n].isin(led["entry_id"].iloc[n:].str[:-1]).to_numpy()
    eligible = np.flatnonzero(~has_twin)

    kinds: dict[str, str] = {}
    chosen = rng.choice(eligible, size=int(round(noise_rate * len(eligible))), replace=False)
    for j, i in enumerate(chosen):
        kind = NOISE_KINDS[j % len(NOISE_KINDS)]
        kinds[txn[i]] = kind
        if kind == "invoice_typo":
            bad = _typo(led.at[i, "invoice_no"], rng)
            led.at[i, "description"] = led.at[i, "description"].replace(led.at[i, "invoice_no"], bad)
            led.at[i, "invoice_no"] = bad
        elif kind in ("amount_small", "amount_large"):
            lo, hi = (0.001, 0.003) if kind == "amount_small" else (0.005, 0.009)
            factor = 1 + float(rng.choice([-1, 1])) * float(rng.uniform(lo, hi))
            led.at[i, "amount_vnd"] = int(round(int(led.at[i, "amount_vnd"]) * factor))
        else:  # missing_ref
            led.at[i, "invoice_no"] = ""
            led.at[i, "description"] = "Bán hàng"

    decoy_rows = []
    for k, i in enumerate(rng.choice(n, size=int(round(decoy_rate * n)), replace=False)):
        near = _neighbour(inv.at[i, "invoice_no"])
        shift = int(rng.choice([-1, 1])) * int(rng.integers(1, 4))
        posting = (pd.Timestamp(inv.at[i, "invoice_date"]) + pd.Timedelta(days=shift)).strftime("%Y-%m-%d")
        decoy_rows.append({
            "entry_id": f"DECOY{k:05d}", "account": led.at[i, "account"], "invoice_no": near,
            "customer_id": inv.at[i, "customer_id"], "posting_date": posting,
            "amount_vnd": int(inv.at[i, "amount_vnd"]),
            "description": f"Bán hàng theo hóa đơn {near}",
        })
    if decoy_rows:
        led = pd.concat([led, pd.DataFrame(decoy_rows)[led.columns]], ignore_index=True)

    out = dict(tables)
    out["ledger_entries"] = led
    return out, kinds


def score_links(transactions: pd.DataFrame, truth: dict[str, set[str]],
                kinds: dict[str, str] | None = None) -> dict:
    """So liên kết hóa đơn - bút toán do matching tạo ra với liên kết đúng."""
    kinds = kinds or {}
    t = transactions.set_index("txn_id")
    linked = t["entry_id"].notna()
    correct = pd.Series([bool(linked[x]) and t.at[x, "entry_id"] in truth[x] for x in t.index], index=t.index)
    wrong = linked & ~correct
    review = t["needs_review"].astype(str).str.lower().eq("true")
    n_links, n_correct, n_truth = int(linked.sum()), int(correct.sum()), len(truth)
    precision = n_correct / n_links if n_links else float("nan")
    recall = n_correct / n_truth if n_truth else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if n_correct else 0.0
    fuzzy = t["match_method"].eq("fuzzy")
    res = {
        "invoices": n_truth, "links": n_links, "correct": n_correct, "wrong": int(wrong.sum()),
        "unmatched": int((~linked).sum()),
        "precision": precision, "recall": recall, "f1": f1,
        "exact_links": int(t["match_method"].eq("exact").sum()),
        "fuzzy_links": int(fuzzy.sum()), "fuzzy_correct": int((fuzzy & correct).sum()),
        "needs_review": int(review.sum()),
        "wrong_auto_accepted": int((wrong & ~review).sum()),
        "auto_accepted": int((linked & ~review).sum()),
        "auto_accepted_correct": int((correct & ~review).sum()),
    }
    by_kind = {}
    for kind in NOISE_KINDS:
        ids = [x for x, k in kinds.items() if k == kind]
        by_kind[kind] = {
            "n": len(ids), "correct": int(correct[ids].sum()), "wrong": int(wrong[ids].sum()),
            "unmatched": int((~linked[ids]).sum()),
        }
    res["by_kind"] = by_kind
    return res


def run(bench_dir: Path, levels=NOISE_LEVELS, seeds=SEEDS, decoy_rate: float = DECOY_RATE) -> dict:
    tables = load_source_tables(bench_dir)
    truth = truth_links(tables)
    report = {
        "bench": Path(bench_dir).as_posix(), "decoy_rate": decoy_rate, "seeds": list(seeds),
        "noise_kinds": list(NOISE_KINDS),
        "baseline_clean": score_links(build_transactions(tables), truth),
        "levels": [],
    }
    for level in levels:
        runs = []
        for seed in seeds:
            noisy, kinds = perturb_ledger(tables, level, decoy_rate, seed)
            runs.append(score_links(build_transactions(noisy), truth, kinds))
        summary = {"noise_rate": level, "runs": len(runs)}
        for key in ("precision", "recall", "f1"):
            vals = np.array([r[key] for r in runs], dtype=float)
            summary[key] = {"mean": float(vals.mean()), "sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0}
        for key in ("links", "correct", "wrong", "unmatched", "exact_links", "fuzzy_links", "fuzzy_correct",
                    "needs_review", "wrong_auto_accepted", "auto_accepted", "auto_accepted_correct"):
            summary[key] = float(np.mean([r[key] for r in runs]))
        summary["by_kind"] = {
            kind: {k: int(sum(r["by_kind"][kind][k] for r in runs)) for k in ("n", "correct", "wrong", "unmatched")}
            for kind in NOISE_KINDS
        }
        report["levels"].append(summary)
    return report


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", default="data/bench_v2")
    p.add_argument("--out", default="data/processed/matching_eval_bench_v2.json")
    args = p.parse_args()

    report = run(Path(args.bench))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    b = report["baseline_clean"]
    print(f"Bộ gốc, không nhiễu, không decoy: precision {b['precision']:.4f} recall {b['recall']:.4f} "
          f"({b['correct']}/{b['invoices']} đúng, {b['needs_review']} cần xem lại)")
    print(f"Có decoy {report['decoy_rate']:.0%}, trung bình {len(report['seeds'])} seed:")
    print("nhiễu  precision        recall           F1               sai  bỏ ngỏ  ghép mờ (đúng)  cần xem  sai mà tự nhận")
    for s in report["levels"]:
        print(f"{s['noise_rate']:>4.0%}   {s['precision']['mean']:.4f}±{s['precision']['sd']:.4f}   "
              f"{s['recall']['mean']:.4f}±{s['recall']['sd']:.4f}   {s['f1']['mean']:.4f}±{s['f1']['sd']:.4f}   "
              f"{s['wrong']:>5.1f}  {s['unmatched']:>6.1f}  {s['fuzzy_links']:>6.1f} ({s['fuzzy_correct']:.1f})  "
              f"{s['needs_review']:>7.1f}  {s['wrong_auto_accepted']:.1f}")
    heavy = report["levels"][-1]
    print(f"Theo kiểu nhiễu ở mức {heavy['noise_rate']:.0%} (cộng {heavy['runs']} seed):")
    for kind, c in heavy["by_kind"].items():
        print(f"  {kind:<13} n={c['n']:<5} đúng {c['correct']:<5} sai {c['wrong']:<4} bỏ ngỏ {c['unmatched']}")
    print(f"ok: {out}")


if __name__ == "__main__":
    main()
