"""Phase 6: nối toàn bộ luồng MVP thành các hàm thuần để app Streamlit (và test) gọi.

Luồng: bảng nguồn (transactions, delivery_notes, ledger_entries) -> Rule Engine + Risk Scoring
-> chuỗi bằng chứng cho từng giao dịch -> bài toán chọn mẫu -> so sánh phương pháp
(Random / MUS / Top-value / Top-risk / Greedy / ILP / QAOA mô phỏng) -> working paper Excel.

Module này KHÔNG đọc ground truth: app là công cụ cho kiểm toán viên, không phải bộ chấm điểm.

Hai điểm khác với việc gọi thẳng scoring.risk.build_report, cả hai đều do dữ liệu thật đặt ra:
- Bộ dữ liệu không có phiếu giao hàng (không giao dịch nào có delivery_id và không phiếu nào có
  ngày giao) thì các tín hiệu dựa trên phiếu giao (rule_exi, rule_cut) KHÔNG áp dụng được. Chúng
  được đặt 0 và ghi chú rõ, thay vì gắn cờ "thiếu phiếu giao" cho toàn bộ giao dịch.
- Khi bảng transactions có cột invoice_series (ký hiệu hóa đơn), một hóa đơn được định danh bằng
  (ký hiệu, số). Hai hóa đơn cùng số nhưng khác ký hiệu không phải là trùng.
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from revenue_audit.sampling import (
    InfeasibleError,
    SamplingProblem,
    greedy_by_risk,
    mus_sample,
    random_sample,
    solve_ilp,
    top_risk,
    top_value,
)
from revenue_audit.data import invoice_register
from revenue_audit.sampling.metrics import monetary_coverage, optimality_gap, risk_coverage
from revenue_audit.scoring.risk import (
    FEATURES,
    MODEL_VERSION,
    RULE_VERSION,
    build_features,
    explain,
    load_weights,
    score,
)

REQUIRED_TABLES = ("transactions", "delivery_notes", "ledger_entries")
DEMO_BENCH = Path("data/bench_v2")
QAOA_LIVE_MAX_N = 12  # chạy live trong app; n lớn hơn dùng kết quả benchmark đã cache
QAOA_LIVE_MAX_QUBITS = 24
QAOA_BENCH_GLOB = "sampling_qaoa_*.csv"
E2E_SUMMARY = "e2e_tradeoff.summary.json"  # tổng hợp của revenue_audit.benchmark.e2e_tradeoff
METHOD_LABEL = {
    "random": "Random (Lớp 1)",
    "mus": "MUS – ISA 530 (Lớp 1)",
    "top_value": "Top-value (Lớp 1)",
    "top_risk": "Top-risk",
    "greedy": "Greedy (Lớp 2)",
    "ilp": "ILP – nghiệm tối ưu (Lớp 2)",
    "qaoa": "QAOA mô phỏng (Lớp 2)",
}
# Cột tối thiểu mà rule engine, risk scoring và chuỗi bằng chứng cần ở mỗi bảng.
REQUIRED_COLUMNS = {
    "transactions": {"txn_id", "invoice_no", "delivery_id", "entry_id", "customer_id",
                     "invoice_date", "delivery_date", "posting_date", "amount_vnd",
                     "needs_review"},
    "delivery_notes": {"delivery_id", "invoice_no", "delivery_date", "confirmed"},
    "ledger_entries": {"entry_id", "account", "invoice_no", "customer_id", "posting_date",
                       "amount_vnd"},
}
REVIEW_STATUSES = ("Chưa xem", "Xác nhận ngoại lệ", "Bác bỏ cảnh báo", "Cần thêm bằng chứng")
# Tín hiệu chỉ tính được khi bộ dữ liệu có phiếu giao hàng.
DELIVERY_SIGNALS = ("rule_exi", "rule_cut")
NO_DELIVERY_REASON = ("Bộ dữ liệu không có phiếu giao hàng: không giao dịch nào có mã phiếu giao "
                      "và không phiếu nào có ngày giao.")
# risk.build_features lấy trung bình bốn thành phần thiếu chứng từ: không có phiếu giao, phiếu
# chưa xác nhận, không có bút toán, ghép chưa chắc chắn. Khi phiếu giao không áp dụng, hai thành
# phần đầu bị bỏ nhưng mẫu số giữ nguyên để điểm vẫn cùng thang với trọng số đã học
# (tests/test_app.py kiểm tra hằng số này khớp với risk.build_features).
EVIDENCE_GAP_PARTS = 4
SERIES_SEP = "/"


def read_tables(sources: dict) -> dict[str, pd.DataFrame]:
    """`sources[name]` là đường dẫn hoặc file-like (upload). Thiếu bảng/cột thì ValueError."""
    missing = [t for t in REQUIRED_TABLES if sources.get(t) is None]
    if missing:
        raise ValueError(f"Thiếu bảng: {', '.join(missing)}")
    tables = {name: pd.read_csv(sources[name], dtype=str) for name in REQUIRED_TABLES}
    errors = [f"{t}: thiếu cột {sorted(REQUIRED_COLUMNS[t] - set(tables[t].columns))}"
              for t in REQUIRED_TABLES if REQUIRED_COLUMNS[t] - set(tables[t].columns)]
    if errors:
        raise ValueError("; ".join(errors))
    amount = pd.to_numeric(tables["transactions"]["amount_vnd"], errors="coerce")
    if amount.isna().any():
        raise ValueError(f"transactions: {int(amount.isna().sum())} dòng có amount_vnd không phải số")
    tables["transactions"]["amount_vnd"] = amount.astype(float)
    if tables["transactions"]["txn_id"].duplicated().any():
        raise ValueError("transactions: txn_id bị trùng")
    return tables


def demo_sources(bench_dir: Path = DEMO_BENCH) -> dict[str, Path]:
    return {t: Path(bench_dir) / f"{t}.csv" for t in REQUIRED_TABLES}


def attach_invoice_series(tables: dict[str, pd.DataFrame], invoices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Thêm cột invoice_series vào transactions từ bảng invoices (nếu bảng đó có ký hiệu hóa đơn).

    Nối theo quy ước của matching.entity_resolution: txn_id = "TX" + phần số của order_id.
    Chỉ nối khi mọi giao dịch tìm được đúng một hóa đơn cùng số; nếu không, trả về nguyên trạng.
    """
    if "invoice_series" not in invoices.columns or "order_id" not in invoices.columns:
        return tables
    inv = invoices[["order_id", "invoice_no", "invoice_series"]].astype(str)
    inv = inv.assign(txn_id="TX" + inv["order_id"].str[2:])
    if inv["txn_id"].duplicated().any():
        return tables
    txn = tables["transactions"]
    merged = txn.merge(inv[["txn_id", "invoice_no", "invoice_series"]], on="txn_id", how="left",
                       suffixes=("", "_inv"), validate="one_to_one")
    if not (merged["invoice_no"].astype(str) == merged["invoice_no_inv"]).all():
        return tables
    return {**tables, "transactions": merged.drop(columns="invoice_no_inv")}


def describe_tables(tables: dict[str, pd.DataFrame]) -> dict:
    """Số liệu tổng quan của bộ dữ liệu đang mở (không suy diễn gì ngoài dữ liệu)."""
    t = tables["transactions"]
    dates = pd.to_datetime(t["invoice_date"], format="%Y-%m-%d", errors="coerce")
    return {
        "n_transactions": len(t),
        "n_delivery_notes": len(tables["delivery_notes"]),
        "n_ledger_entries": len(tables["ledger_entries"]),
        "n_customers": int(t["customer_id"].nunique()),
        "period_start": dates.min(),
        "period_end": dates.max(),
        "total_amount_vnd": float(t["amount_vnd"].sum()),
        "n_non_positive": int((t["amount_vnd"] <= 0).sum()),
        "n_without_ledger": int(t["entry_id"].isna().sum()),
        "n_without_delivery": int(t["delivery_id"].isna().sum()),
    }


def inapplicable_signals(tables: dict[str, pd.DataFrame]) -> dict[str, str]:
    """Tín hiệu rủi ro không tính được trên bộ dữ liệu này -> lý do. Rỗng nghĩa là tính được hết."""
    has_delivery = (tables["transactions"]["delivery_id"].notna().any()
                    or tables["delivery_notes"]["delivery_date"].notna().any())
    return {} if has_delivery else dict.fromkeys(DELIVERY_SIGNALS, NO_DELIVERY_REASON)


def _bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin({"true", "1"})


def _series_aware(txn: pd.DataFrame, ledger: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bảng đưa vào rule engine: số hóa đơn được thay bằng "ký hiệu/số" khi có invoice_series.

    Bút toán sổ cái không ghi ký hiệu, nên mỗi bút toán nhận khóa theo thứ tự ưu tiên: (1) khóa
    của giao dịch đã ghép với nó (entry_id); (2) nếu số hóa đơn chỉ thuộc một ký hiệu thì khóa đó;
    (3) nếu (số hóa đơn, khách hàng) chỉ thuộc một ký hiệu thì khóa đó; (4) giữ nguyên số gốc.
    """
    if "invoice_series" not in txn.columns or txn["invoice_series"].isna().all():
        return txn, ledger
    has = txn["invoice_series"].notna() & txn["invoice_no"].notna()
    key = txn["invoice_no"].astype(object).where(
        ~has, txn["invoice_series"].astype(str) + SERIES_SEP + txn["invoice_no"].astype(str))
    pairs = pd.DataFrame({"no": txn["invoice_no"].astype(object), "cust": txn["customer_id"].astype(object),
                          "entry": txn["entry_id"].astype(object), "key": key}).dropna(subset=["no"])
    by_entry = pairs.dropna(subset=["entry"]).set_index("entry")["key"].to_dict()
    per_no = pairs.groupby("no")["key"].agg(["nunique", "first"])
    by_no = per_no.loc[per_no["nunique"] == 1, "first"].to_dict()
    per_no_cust = pairs.groupby(["no", "cust"])["key"].agg(["nunique", "first"])
    by_no_cust = per_no_cust.loc[per_no_cust["nunique"] == 1, "first"].to_dict()

    def ledger_key(entry, no, cust):
        if pd.isna(no):
            return no
        return by_entry.get(entry) or by_no.get(no) or by_no_cust.get((no, cust)) or no

    led = ledger.copy()
    led["invoice_no"] = [ledger_key(e, n, c) for e, n, c in
                         zip(ledger["entry_id"], ledger["invoice_no"], ledger["customer_id"])]
    return txn.assign(invoice_no=key), led


def score_tables(tables: dict[str, pd.DataFrame], weights: dict | None = None) -> pd.DataFrame:
    """Rule Engine + Risk Scoring -> báo cáo rủi ro (sắp giảm dần theo điểm).

    Cùng cột với scoring.risk.build_report (thêm invoice_series nếu có). Tín hiệu trong
    `inapplicable_signals(tables)` được đặt 0 và không góp vào điểm.
    """
    weights = weights or load_weights()
    txn = tables["transactions"].reset_index(drop=True)
    rule_txn, rule_ledger = _series_aware(txn, tables["ledger_entries"])
    feats = build_features(rule_txn, tables["delivery_notes"], rule_ledger)
    skipped = inapplicable_signals(tables)
    for name in skipped:
        feats[name] = 0.0
    if set(DELIVERY_SIGNALS) & set(skipped):
        gap = txn["entry_id"].isna().astype(float) + _bool(txn["needs_review"]).astype(float)
        feats["evidence_gap"] = (gap / EVIDENCE_GAP_PARTS).to_numpy()
    feats["risk_score"] = score(feats, weights).round(1).to_numpy()
    ex = feats.apply(explain, axis=1)
    feats["reasons"] = ex.map(lambda t: "; ".join(t[0]))
    feats["procedure"] = ex.map(lambda t: " | ".join(t[1]))

    cols = ["txn_id", "invoice_no", "delivery_id", "entry_id", "customer_id", "amount_vnd",
            "invoice_date", "delivery_date", "posting_date"]
    out = txn[cols].merge(feats[["txn_id", "risk_score", "reasons", "procedure"] + FEATURES],
                          on="txn_id", how="left", validate="one_to_one")
    out["rule_version"] = RULE_VERSION
    out["model_version"] = weights.get("model_version", MODEL_VERSION)
    if "invoice_series" in txn.columns:
        out["invoice_series"] = txn["invoice_series"].to_numpy()
    return out.sort_values("risk_score", ascending=False, kind="stable").reset_index(drop=True)


def band(score: float) -> str:
    return "Cao" if score >= 70 else ("Trung bình" if score >= 40 else "Thấp")


def evidence_chain(txn_id: str, tables: dict[str, pd.DataFrame]) -> dict:
    """Chuỗi INV -> DN -> Ledger cho một giao dịch, kèm nhận xét khớp/thiếu."""
    t = tables["transactions"]
    row = t[t["txn_id"] == txn_id]
    if row.empty:
        raise KeyError(txn_id)
    r = row.iloc[0]
    dn = tables["delivery_notes"]
    led = tables["ledger_entries"]
    dn_rows = dn[dn["delivery_id"] == r["delivery_id"]] if pd.notna(r["delivery_id"]) else dn.iloc[0:0]
    led_rows = led[led["invoice_no"] == r["invoice_no"]]
    if "invoice_series" in t.columns:
        # Số hóa đơn có thể lặp giữa các ký hiệu: chỉ giữ bút toán đã ghép hoặc cùng khách hàng.
        led_rows = led_rows[(led_rows["entry_id"] == r["entry_id"])
                            | (led_rows["customer_id"] == r["customer_id"])]
    notes = []
    if set(DELIVERY_SIGNALS) & set(inapplicable_signals(tables)):
        notes.append(NO_DELIVERY_REASON + " Không đánh giá được bằng chứng giao hàng.")
    elif dn_rows.empty:
        notes.append("Không tìm thấy phiếu giao hàng cho hóa đơn.")
    elif not dn_rows["confirmed"].astype(str).str.lower().eq("true").all():
        notes.append("Phiếu giao hàng chưa có xác nhận của khách hàng.")
    if led_rows.empty:
        notes.append("Không có bút toán sổ cái tương ứng.")
    elif len(led_rows) > 1:
        notes.append(f"Có {len(led_rows)} bút toán cho cùng số hóa đơn (nghi trùng).")
    if len(notes) == 0:
        notes.append("Chuỗi chứng từ đầy đủ.")
    return {"invoice": r.to_dict(), "delivery_notes": dn_rows, "ledger": led_rows, "notes": notes}


def candidate_pool(report: pd.DataFrame, top_n: int | None = None) -> pd.DataFrame:
    """Chuẩn hóa báo cáo thành bảng ứng viên cho SamplingProblem (risk về [0,1])."""
    df = report.sort_values("risk_score", ascending=False, kind="stable")
    if top_n:
        df = df.head(top_n)
    return pd.DataFrame({
        "candidate_id": df["txn_id"].astype(str),
        "customer_id": df["customer_id"].astype(str),
        "month": df["invoice_date"].astype(str).str[:7],
        "risk_score": df["risk_score"].astype(float) / 100.0,
        "amount_vnd": df["amount_vnd"].astype(float),
    }).reset_index(drop=True)


def compare_methods(problem: SamplingProblem, methods: list[str], seed: int = 0,
                    qaoa_reps: int = 2, qaoa_penalty: float = 1.0, qaoa_maxiter: int = 100,
                    ilp_time_limit: float = 60.0) -> tuple[pd.DataFrame, dict]:
    """Chạy các phương pháp trên cùng một bài toán, chấm trên cùng hàm mục tiêu gốc."""
    runners = {
        "random": lambda: random_sample(problem, seed),
        "mus": lambda: mus_sample(problem, seed),
        "top_value": lambda: top_value(problem),
        "top_risk": lambda: top_risk(problem),
        "greedy": lambda: greedy_by_risk(problem),
        "ilp": lambda: solve_ilp(problem, time_limit_s=ilp_time_limit),
    }

    def run_qaoa():
        from revenue_audit.sampling.qaoa import solve_qaoa  # import chậm: qiskit nặng
        return solve_qaoa(problem, reps=qaoa_reps, penalty=qaoa_penalty, maxiter=qaoa_maxiter,
                          max_qubits=QAOA_LIVE_MAX_QUBITS, seed=seed)

    results, notes = {}, {}
    for m in methods:
        if m == "qaoa" and problem.n > QAOA_LIVE_MAX_N:
            notes[m] = f"bỏ qua: n={problem.n} > {QAOA_LIVE_MAX_N} (QAOA live chỉ chạy bài nhỏ)"
            continue
        try:
            results[m] = run_qaoa() if m == "qaoa" else runners[m]()
        except InfeasibleError as e:
            notes[m] = f"không khả thi: {e}"
        except RuntimeError as e:  # gồm QubitLimitError của QAOA
            notes[m] = f"lỗi: {e}"

    ilp_obj = results["ilp"].objective if "ilp" in results and results["ilp"].feasible else None
    rows = []
    for m in methods:
        res = results.get(m)
        if res is None:
            rows.append({"method": m, "label": METHOD_LABEL[m], "status": notes.get(m, "không chạy")})
            continue
        ids = res.candidate_ids
        idx = problem.indices_of(ids) if ids else []
        rows.append({
            "method": m, "label": METHOD_LABEL[m], "status": "ok",
            "feasible": bool(res.feasible), "objective": round(res.objective, 4),
            "optimality_gap_pct": (round(100 * optimality_gap(res.objective, ilp_obj), 2)
                                   if ilp_obj is not None and res.feasible else np.nan),
            "risk_coverage": round(risk_coverage(problem, ids), 4) if ids else np.nan,
            "monetary_coverage": round(monetary_coverage(problem, ids), 4) if ids else np.nan,
            "customers": len({problem.customer_ids[i] for i in idx}),
            "months": len({problem.months[i] for i in idx}),
            "violations": len(res.violations),
            "runtime_s": round(res.runtime_s, 3),
        })
    return pd.DataFrame(rows), results


def load_qaoa_benchmark(processed_dir: Path) -> pd.DataFrame:
    """Tóm tắt các lần chạy benchmark QAOA đã lưu (`sampling_qaoa_*.csv` kèm `.config.json`).

    Mỗi dòng: một file × cỡ bài n × phương pháp, với số lần chạy, số lần khả thi, gap so với ILP
    (trung bình và trung vị trên các lần khả thi) và thời gian chạy trung bình. Số liệu đọc từ
    file; thư mục không có file nào thì trả về bảng rỗng.
    """
    frames = []
    for path in sorted(Path(processed_dir).glob(QAOA_BENCH_GLOB)):
        df = pd.read_csv(path)
        if not {"n", "method", "feasible", "optimality_gap", "runtime_s"} <= set(df.columns):
            continue
        cfg_path = path.with_suffix(".config.json")
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        df = df.assign(feasible=df["feasible"].astype(str).str.lower().eq("true"))
        df["gap_pct"] = 100 * df["optimality_gap"].where(df["feasible"])
        agg = {"runs": ("feasible", "size"), "feasible_runs": ("feasible", "sum"),
               "gap_pct_mean": ("gap_pct", "mean"), "gap_pct_median": ("gap_pct", "median"),
               "runtime_s_mean": ("runtime_s", "mean")}
        if "n_qubits" in df.columns:
            agg["n_qubits_max"] = ("n_qubits", "max")
        summary = df.groupby(["n", "method"], sort=True).agg(**agg).reset_index()
        summary.insert(0, "file", path.name)
        for key in ("bench", "pool", "simulator", "penalty", "p", "maxiter", "selection"):
            summary[key] = cfg.get(key, df[key].dropna().iloc[0] if key in df.columns and df[key].notna().any() else None)
        frames.append(summary)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_e2e_summary(processed_dir: Path) -> dict | None:
    """Kết quả bài trọn luồng ML -> chọn mẫu đã đo, dạng bảng cho app.

    Trả về {"effects": bảng tách hiệu ứng ML / bộ tối ưu theo cỡ danh sách ngắn,
    "cost": bảng chi phí Greedy / ILP / QAOA, "scoring_s": thời gian chấm điểm ML}, hoặc None nếu
    chưa có file tổng hợp.
    """
    path = Path(processed_dir) / E2E_SUMMARY
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    order = {"8": 0, "12": 1, "16": 2, "50": 3, "200": 4, "all": 5}

    def by_pool(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.assign(pool=frame["pool"].astype(str))
        return frame.sort_values("pool", key=lambda s: s.map(order).fillna(99), kind="stable")

    effects = by_pool(pd.DataFrame(raw.get("effects", [])))
    cost = by_pool(pd.DataFrame(raw.get("cost", [])))
    return {"effects": effects.drop(columns=["selectors"], errors="ignore").reset_index(drop=True),
            "cost": cost.reset_index(drop=True), "scoring_s": raw.get("scoring_s_mean")}


def purchase_invoice_check(src_dir: Path, buyer_mst: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Hóa đơn đầu vào (ba file con trong src_dir): nạp, gắn cờ rủi ro, tóm tắt.

    Nguồn này không có sổ cái/phiếu giao nên không ghép được vào luồng rule/scoring của bảng
    giao dịch; kết quả đi kèm working paper ở sheet riêng.
    """
    flagged = invoice_register.flag_register(invoice_register.load_register(Path(src_dir)),
                                             buyer_mst=buyer_mst)
    return flagged, invoice_register.summarize(flagged)


def init_reviews(txn_ids: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"txn_id": txn_ids, "review_status": REVIEW_STATUSES[0], "auditor_note": ""})


def _with_reviews(rows: pd.DataFrame, reviews: pd.DataFrame) -> pd.DataFrame:
    out = rows.merge(reviews, on="txn_id", how="left")
    out["review_status"] = out["review_status"].fillna(REVIEW_STATUSES[0])
    out["auditor_note"] = out["auditor_note"].fillna("")
    return out


def working_paper(report: pd.DataFrame, sample_ids: list[str], reviews: pd.DataFrame,
                  comparison: pd.DataFrame | None, meta: dict,
                  key_items: pd.DataFrame | None = None,
                  invoice_flags: pd.DataFrame | None = None,
                  invoice_summary: dict | None = None) -> bytes:
    """Xuất working paper Excel: mẫu đã chọn + đánh giá của kiểm toán viên + so sánh phương pháp.

    `key_items`: các khoản mục trọng yếu kiểm tra 100% (tách khỏi chọn mẫu), nếu có.
    `invoice_flags` / `invoice_summary`: kết quả purchase_invoice_check, nếu có.
    """
    cols = ["txn_id", "invoice_no", "customer_id", "amount_vnd", "invoice_date", "delivery_date",
            "posting_date", "risk_score", "reasons", "procedure", "review_status", "auditor_note",
            "rule_version", "model_version"]
    sample = _with_reviews(report[report["txn_id"].isin(sample_ids)], reviews)
    info = pd.DataFrame({"Mục": list(meta.keys()) + ["Thời điểm xuất"],
                         "Giá trị": [str(v) for v in meta.values()] + [time.strftime("%Y-%m-%d %H:%M")]})
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        info.to_excel(xw, sheet_name="Thong tin", index=False)
        sample[cols].to_excel(xw, sheet_name="Mau kiem toan", index=False)
        if key_items is not None and len(key_items):
            _with_reviews(key_items, reviews)[cols].to_excel(
                xw, sheet_name="Khoan muc trong yeu", index=False)
        if comparison is not None:
            comparison.to_excel(xw, sheet_name="So sanh phuong phap", index=False)
        if invoice_flags is not None and len(invoice_flags):
            inv_cols = ["source_label", "invoice_series", "invoice_no", "invoice_date_raw",
                        "seller_mst", "seller_name", "pre_tax_vnd", "vat_vnd", "total_vnd",
                        "status", "risk_level", "risk_reasons"]
            order = invoice_flags["risk_level"].map(invoice_register.LEVEL_ORDER)
            ranked = invoice_flags.assign(_o=order).sort_values(["_o", "total_vnd"],
                                                               ascending=[False, False], kind="stable")
            ranked[inv_cols].to_excel(xw, sheet_name="Hoa don dau vao", index=False)
        if invoice_summary:
            pd.DataFrame({"Chi tieu": list(invoice_summary), "Gia tri": [str(v) for v in invoice_summary.values()]}
                         ).to_excel(xw, sheet_name="Tom tat hoa don", index=False)
        report.head(100)[cols[:10]].to_excel(xw, sheet_name="Top 100 rui ro", index=False)
    return buf.getvalue()
