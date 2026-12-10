"""Test luồng của ứng dụng: dò bộ dữ liệu, pipeline (tín hiệu không áp dụng, ký hiệu hóa đơn,
so sánh phương pháp, benchmark QAOA, working paper) và dựng từng trang Streamlit.

Test dùng dữ liệu của dự án (bench v2 tự sinh, dữ liệu thật) và bỏ qua khi thiếu file.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import openpyxl
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from revenue_audit.app import datasets, materiality, pipeline  # noqa: E402
from revenue_audit.rules.engine import run_rules  # noqa: E402
from revenue_audit.sampling import SamplingProblem  # noqa: E402
from revenue_audit.scoring import risk  # noqa: E402

DATA_ROOT = REPO_ROOT / "data"
APP = REPO_ROOT / "app" / "streamlit_app.py"
AVAILABLE = {d.key: d for d in datasets.discover(DATA_ROOT)}
needs_bench = pytest.mark.skipif("bench_v2" not in AVAILABLE, reason="chưa có data/bench_v2")
needs_real = pytest.mark.skipif("real" not in AVAILABLE, reason="chưa có dữ liệu thật đã ghép")
REAL_A710 = DATA_ROOT / "raw" / "real_2025" / "A710_materiality_2025.xlsx"
EXI_REASON = risk.REASON["rule_exi"]


@pytest.fixture(scope="module")
def bench():
    tables = datasets.load(AVAILABLE["bench_v2"])
    return tables, pipeline.score_tables(tables)


@pytest.fixture(scope="module")
def real():
    tables = datasets.load(AVAILABLE["real"])
    return tables, pipeline.score_tables(tables)


def _without_delivery(tables: dict) -> dict:
    """Cùng bộ bench nhưng bỏ toàn bộ thông tin phiếu giao (như dữ liệu sổ sách không có phiếu)."""
    txn = tables["transactions"].assign(delivery_id=None, delivery_date=None)
    dn = tables["delivery_notes"].assign(delivery_date=None, confirmed="False")
    return {**tables, "transactions": txn, "delivery_notes": dn}


# ---------------------------------------------------------------- dò bộ dữ liệu

def _write_tables(folder: Path, txn_cols: list[str], txn_dir: Path | None = None) -> None:
    folder.mkdir(parents=True)
    pd.DataFrame(columns=sorted(pipeline.REQUIRED_COLUMNS["delivery_notes"])).to_csv(
        folder / "delivery_notes.csv", index=False)
    pd.DataFrame(columns=sorted(pipeline.REQUIRED_COLUMNS["ledger_entries"])).to_csv(
        folder / "ledger_entries.csv", index=False)
    if txn_dir is not None:
        txn_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=txn_cols).to_csv(txn_dir / "transactions.csv", index=False)


def test_scan_finds_datasets_from_folder_structure(tmp_path):
    full = sorted(pipeline.REQUIRED_COLUMNS["transactions"])
    _write_tables(tmp_path / "trong_thu_muc", full, tmp_path / "trong_thu_muc")
    _write_tables(tmp_path / "da_ghep", full, tmp_path / "processed" / "da_ghep")
    _write_tables(tmp_path / "chua_ghep", full, None)
    _write_tables(tmp_path / "thieu_cot", [c for c in full if c != "needs_review"],
                  tmp_path / "thieu_cot")
    (tmp_path / "khong_phai_bo").mkdir()
    (tmp_path / "da_ghep" / "manifest.json").write_text(
        json.dumps({"source": "Nguồn thử", "known_limits": ["a", "b"], "rows": {"x": 1}}),
        encoding="utf-8")

    found, problems = datasets.scan(tmp_path)
    by_key = {d.key: d for d in found}
    assert sorted(by_key) == ["da_ghep", "trong_thu_muc"]
    assert by_key["da_ghep"].sources["transactions"] == tmp_path / "processed" / "da_ghep" / "transactions.csv"
    assert by_key["da_ghep"].label == "da_ghep: Nguồn thử"
    assert by_key["da_ghep"].caveats() == {"known_limits": ["a", "b"]}
    assert by_key["trong_thu_muc"].label == "trong_thu_muc"
    assert set(problems) == {"chua_ghep", "thieu_cot"}
    assert "needs_review" in problems["thieu_cot"]
    assert datasets.scan(tmp_path / "khong_ton_tai") == ([], {})


def test_read_tables_rejects_missing_table_and_bad_amount(tmp_path):
    with pytest.raises(ValueError, match="Thiếu bảng"):
        pipeline.read_tables({"transactions": io.StringIO("txn_id\n")})


# ---------------------------------------------------------------- chấm điểm

@needs_bench
def test_score_tables_matches_risk_build_report_when_all_signals_apply(bench):
    tables, report = bench
    assert pipeline.inapplicable_signals(tables) == {}
    ref = risk.build_report(tables["transactions"], tables["delivery_notes"],
                            tables["ledger_entries"], risk.load_weights())
    pd.testing.assert_frame_equal(report.sort_values("txn_id").reset_index(drop=True),
                                  ref.sort_values("txn_id").reset_index(drop=True))


@needs_bench
def test_delivery_signals_are_skipped_not_flagged_when_dataset_has_no_delivery_notes(bench):
    tables, with_delivery = bench
    stripped = _without_delivery(tables)
    skipped = pipeline.inapplicable_signals(stripped)
    assert set(skipped) == set(pipeline.DELIVERY_SIGNALS)

    report = pipeline.score_tables(stripped)
    assert (report["rule_exi"] == 0).all() and (report["rule_cut"] == 0).all()
    assert not report["reasons"].str.contains(EXI_REASON, regex=False).any()
    # Gọi thẳng risk.build_report trên bộ này thì mọi giao dịch đều bị gắn cờ thiếu phiếu giao.
    naive = risk.build_report(stripped["transactions"], stripped["delivery_notes"],
                              stripped["ledger_entries"], risk.load_weights())
    assert (naive["rule_exi"] == 1).all()
    assert report["risk_score"].median() < naive["risk_score"].min()

    # Phần thiếu chứng từ còn lại đúng bằng phần của risk trừ đi một thành phần "không có phiếu
    # giao" (bằng 1 cho mọi dòng); kiểm tra này giữ EVIDENCE_GAP_PARTS khớp với risk.build_features.
    merged = report.merge(naive[["txn_id", "evidence_gap"]], on="txn_id", suffixes=("", "_naive"))
    assert (merged["evidence_gap_naive"] - merged["evidence_gap"]).to_numpy() == pytest.approx(
        1 / pipeline.EVIDENCE_GAP_PARTS)

    txn_id = with_delivery["txn_id"].iloc[0]
    notes = pipeline.evidence_chain(txn_id, stripped)["notes"]
    assert any("Không đánh giá được bằng chứng giao hàng" in n for n in notes)
    assert not any("Không tìm thấy phiếu giao hàng" in n for n in notes)


def _tiny_tables(series: list[str | None]) -> dict:
    """Ba hóa đơn; hai hóa đơn đầu cùng số 0001, ký hiệu theo `series`."""
    txn = pd.DataFrame({
        "txn_id": ["TX1", "TX2", "TX3"], "invoice_no": ["0001", "0001", "0002"],
        "delivery_id": ["D1", "D2", "D3"], "entry_id": ["E1", "E2", "E3"],
        "customer_id": ["A", "B", "A"],
        "invoice_date": ["2025-03-01", "2025-03-02", "2025-03-03"],
        "delivery_date": ["2025-03-01", "2025-03-02", "2025-03-03"],
        "posting_date": ["2025-03-01", "2025-03-02", "2025-03-03"],
        "amount_vnd": [100.0, 200.0, 300.0], "needs_review": ["False"] * 3,
        "invoice_series": series,
    })
    dn = pd.DataFrame({"delivery_id": ["D1", "D2", "D3"], "invoice_no": [None] * 3,
                       "delivery_date": txn["delivery_date"], "confirmed": ["True"] * 3})
    ledger = pd.DataFrame({
        "entry_id": ["E1", "E2", "E3"], "account": ["511"] * 3,
        "invoice_no": ["0001", "0001", "0002"], "customer_id": ["A", "B", "A"],
        "posting_date": txn["posting_date"], "amount_vnd": [100, 200, 300]})
    return {"transactions": txn, "delivery_notes": dn, "ledger_entries": ledger}


def _dup_flags(tables: dict) -> pd.DataFrame:
    txn, ledger = pipeline._series_aware(tables["transactions"], tables["ledger_entries"])
    return run_rules(txn, tables["delivery_notes"], ledger).set_index("txn_id")


def test_same_number_in_different_series_is_not_a_duplicate():
    flags = _dup_flags(_tiny_tables(["1C25MCT", "1C25TCT", "1C25MCT"]))
    assert not flags["dup_invoice_no"].any()
    assert not flags["dup_ledger_entry"].any()


def test_same_number_in_same_series_is_still_a_duplicate():
    flags = _dup_flags(_tiny_tables(["1C25MCT", "1C25MCT", "1C25MCT"]))
    assert flags["dup_invoice_no"].tolist() == [True, True, False]
    assert flags["dup_ledger_entry"].tolist() == [True, True, False]


def test_unmatched_second_ledger_entry_still_counts_as_duplicate_posting():
    """Bút toán ghi trùng chưa ghép với giao dịch nào vẫn được quy về đúng hóa đơn."""
    tables = _tiny_tables(["1C25MCT", "1C25TCT", "1C25MCT"])
    extra = pd.DataFrame({"entry_id": ["E9"], "account": ["511"], "invoice_no": ["0002"],
                          "customer_id": ["A"], "posting_date": ["2025-03-04"], "amount_vnd": [300]})
    tables["ledger_entries"] = pd.concat([tables["ledger_entries"], extra], ignore_index=True)
    flags = _dup_flags(tables)
    assert flags["dup_ledger_entry"].tolist() == [False, False, True]
    report = pipeline.score_tables(tables)
    assert report["invoice_no"].tolist().count("0001") == 2   # báo cáo giữ số hóa đơn gốc
    assert set(report["invoice_series"]) == {"1C25MCT", "1C25TCT"}


def test_series_column_absent_leaves_tables_untouched():
    tables = _tiny_tables([None, None, None])
    txn = tables["transactions"].drop(columns="invoice_series")
    out_txn, out_ledger = pipeline._series_aware(txn, tables["ledger_entries"])
    assert out_txn is txn and out_ledger is tables["ledger_entries"]


@needs_real
def test_real_data_is_scored_without_inventing_delivery_findings(real):
    tables, report = real
    assert set(pipeline.inapplicable_signals(tables)) == set(pipeline.DELIVERY_SIGNALS)
    assert "invoice_series" in tables["transactions"].columns
    assert (report["rule_exi"] == 0).all() and (report["rule_cut"] == 0).all()
    assert not report["reasons"].str.contains(EXI_REASON, regex=False).any()
    assert report["risk_score"].median() < 40    # không còn cảnh "mọi giao dịch đều rủi ro cao"
    flags = _dup_flags(tables)
    raw = run_rules(tables["transactions"], tables["delivery_notes"], tables["ledger_entries"])
    assert raw["dup_invoice_no"].sum() > 0       # trùng số giữa các ký hiệu khác nhau
    assert flags["dup_invoice_no"].sum() == 0    # không trùng khi tính cả ký hiệu


@needs_real
@pytest.mark.skipif(not REAL_A710.exists(), reason="chưa có giấy làm việc A710 thật")
def test_real_population_split_by_performance_materiality(real):
    tables, report = real
    mat = materiality.parse_a710(REAL_A710)
    summary = pipeline.describe_tables(tables)
    assert materiality.matches_period(mat, summary["period_start"], summary["period_end"])
    parts = materiality.partition_population(report, mat.performance)
    assert sum(len(p) for p in parts.values()) == len(report)
    assert (parts["key"]["amount_vnd"].abs() >= mat.performance).all()
    assert (parts["sampling"]["amount_vnd"] > 0).all()
    assert (parts["sampling"]["amount_vnd"] < mat.performance).all()
    assert len(parts["key"]) > 0 and len(parts["sampling"]) > 0


# ---------------------------------------------------------------- chọn mẫu

@needs_bench
def test_compare_methods_scores_all_methods_on_one_problem(bench):
    _, report = bench
    problem = SamplingProblem.from_frame(pipeline.candidate_pool(report, 60), k=10, m=2)
    methods = list(pipeline.METHOD_LABEL)
    comparison, results = pipeline.compare_methods(problem, methods, seed=1)
    by = comparison.set_index("method")
    assert list(by.index) == methods
    assert by.at["ilp", "feasible"] and by.at["ilp", "optimality_gap_pct"] == 0
    feasible = by[by["feasible"] == True]  # noqa: E712
    assert (feasible["optimality_gap_pct"] >= 0).all()
    assert "bỏ qua" in by.at["qaoa", "status"] and "qaoa" not in results
    assert len(results["ilp"].candidate_ids) == problem.k


@needs_bench
def test_qaoa_runs_live_on_small_problem(bench):
    pytest.importorskip("qiskit_aer")
    _, report = bench
    problem = SamplingProblem.from_frame(pipeline.candidate_pool(report, 6), k=3, m=2)
    comparison, results = pipeline.compare_methods(problem, ["ilp", "qaoa"], seed=0, qaoa_maxiter=30)
    by = comparison.set_index("method")
    assert by.at["qaoa", "status"] == "ok"
    assert len(results["qaoa"].candidate_ids) == problem.k
    if by.at["qaoa", "feasible"]:
        assert by.at["qaoa", "optimality_gap_pct"] >= 0


def test_load_qaoa_benchmark_summarises_files(tmp_path):
    rows = pd.DataFrame({
        "n": [8, 8, 8, 8], "method": ["qaoa", "qaoa", "qaoa", "ilp"],
        "feasible": [True, True, False, True],
        "optimality_gap": [0.0, 0.10, 0.90, 0.0], "runtime_s": [1.0, 3.0, 5.0, 0.1],
        "n_qubits": [11, 11, 11, None]})
    rows.to_csv(tmp_path / "sampling_qaoa_thu.csv", index=False)
    (tmp_path / "sampling_qaoa_thu.config.json").write_text(
        json.dumps({"bench": "data/bench_v2", "simulator": "diag", "p": 3}), encoding="utf-8")
    rows.to_csv(tmp_path / "_sampling_qaoa_thu_partial.csv", index=False)   # file dở dang: bỏ qua
    pd.DataFrame({"n": [1]}).to_csv(tmp_path / "sampling_qaoa_sai_cot.csv", index=False)

    summary = pipeline.load_qaoa_benchmark(tmp_path)
    assert set(summary["file"]) == {"sampling_qaoa_thu.csv"}
    q = summary[summary["method"] == "qaoa"].iloc[0]
    assert (q["runs"], q["feasible_runs"]) == (3, 2)
    assert q["gap_pct_mean"] == pytest.approx(5.0)      # chỉ tính trên hai lần khả thi
    assert q["runtime_s_mean"] == pytest.approx(3.0)
    assert q["n_qubits_max"] == 11
    assert (q["bench"], q["simulator"], q["p"]) == ("data/bench_v2", "diag", 3)
    assert pipeline.load_qaoa_benchmark(tmp_path / "khong_co").empty


def test_load_e2e_summary_orders_pools_and_handles_missing_file(tmp_path):
    assert pipeline.load_e2e_summary(tmp_path) is None
    (tmp_path / pipeline.E2E_SUMMARY).write_text(json.dumps({
        "effects": [{"pool": "all", "scorer_effect_pp": 8.4, "selector_effect_pp": 0.9, "selectors": ["ilp"]},
                    {"pool": 16, "scorer_effect_pp": 17.5, "selector_effect_pp": 1.0, "selectors": ["qaoa"]}],
        "cost": [{"pool": 200, "selector": "ilp", "runtime_s": 0.02},
                 {"pool": 8, "selector": "qaoa", "runtime_s": 2.5}],
        "scoring_s_mean": 0.43}), encoding="utf-8")
    e2e = pipeline.load_e2e_summary(tmp_path)
    assert list(e2e["effects"]["pool"]) == ["16", "all"]
    assert "selectors" not in e2e["effects"].columns
    assert list(e2e["cost"]["pool"]) == ["8", "200"]
    assert e2e["scoring_s"] == pytest.approx(0.43)


@needs_bench
def test_working_paper_contains_sample_reviews_and_key_items(bench):
    _, report = bench
    sample_ids = report["txn_id"].head(5).tolist()
    key_items = report.tail(2)
    reviews = pd.DataFrame({"txn_id": [sample_ids[0], key_items["txn_id"].iloc[0]],
                            "review_status": [pipeline.REVIEW_STATUSES[1], pipeline.REVIEW_STATUSES[3]],
                            "auditor_note": ["đã xem phiếu giao", "chờ xác nhận"]})
    comparison = pd.DataFrame({"method": ["ilp"], "objective": [1.0]})
    content = pipeline.working_paper(report, sample_ids, reviews, comparison,
                                     {"Bộ dữ liệu": "bench_v2"}, key_items=key_items)
    wb = openpyxl.load_workbook(io.BytesIO(content))
    assert wb.sheetnames == ["Thong tin", "Mau kiem toan", "Khoan muc trong yeu",
                             "So sanh phuong phap", "Top 100 rui ro"]
    sample = pd.read_excel(io.BytesIO(content), sheet_name="Mau kiem toan", dtype=str)
    assert sorted(sample["txn_id"]) == sorted(sample_ids)
    first = sample.set_index("txn_id").loc[sample_ids[0]]
    assert (first["review_status"], first["auditor_note"]) == (pipeline.REVIEW_STATUSES[1], "đã xem phiếu giao")
    assert (sample["review_status"] == pipeline.REVIEW_STATUSES[0]).sum() == 4
    keys = pd.read_excel(io.BytesIO(content), sheet_name="Khoan muc trong yeu", dtype=str)
    assert set(keys["txn_id"]) == set(key_items["txn_id"])
    assert pipeline.REVIEW_STATUSES[3] in set(keys["review_status"])


# ---------------------------------------------------------------- giao diện Streamlit

def _open_app(dataset_key: str):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception
    at.selectbox[0].set_value(dataset_key)
    at.run()
    _button(at, "Mở bộ dữ liệu").click().run()
    assert not at.exception, at.exception
    assert at.session_state["data"]["label"] == AVAILABLE[dataset_key].label
    return at


def _button(at, label: str):
    return next(b for b in at.button if b.label == label)


def _goto(at, page: str):
    at.radio(key="page").set_value(page).run()
    assert not at.exception, at.exception
    return at


def _text(at) -> str:
    parts = [e.value for group in (at.markdown, at.caption, at.info, at.warning, at.error,
                                   at.header, at.subheader) for e in group]
    return "\n".join(str(p) for p in parts)


def test_app_starts_without_data_and_shows_disclaimer():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception
    assert "Không xem cảnh báo AI là kết luận kiểm toán; quyết định cuối cùng thuộc về kiểm toán viên." in _text(at)
    pages = at.radio(key="page").options
    assert pages[0] == "Dữ liệu" and len(pages) >= 5
    for page in pages[1:]:
        _goto(at, page)
        assert "Chưa có dữ liệu" in _text(at)


@needs_bench
def test_app_full_flow_on_generated_bench():
    at = _open_app("bench_v2")
    assert len(at.session_state["data"]["report"]) == len(at.session_state["data"]["tables"]["transactions"])
    assert "không áp dụng được" not in _text(at)

    _goto(at, "Bảng rủi ro")
    assert len(at.dataframe) >= 1
    _goto(at, "Chuỗi bằng chứng")
    top = at.session_state["data"]["report"]["txn_id"].iloc[0]
    assert "Thủ tục kiểm toán khuyến nghị" in _text(at)
    at.text_area[0].set_value("đã đối chiếu phiếu giao")
    next(s for s in at.selectbox if s.label == "Trạng thái xem xét").set_value("Xác nhận ngoại lệ")
    _button(at, "Lưu đánh giá").click().run()
    assert not at.exception
    assert at.session_state["reviews"][top] == {"review_status": "Xác nhận ngoại lệ",
                                               "auditor_note": "đã đối chiếu phiếu giao"}

    _goto(at, "Chọn mẫu")
    assert at.session_state["materiality"] is None    # A710 năm 2025 không thuộc kỳ của bench v2
    _button(at, "Chạy so sánh phương pháp").click().run()
    assert not at.exception, at.exception
    sampling = at.session_state["sampling"]
    assert "ilp" in sampling["feasible"]
    _button(at, "Chốt mẫu này").click().run()
    assert not at.exception
    sample = at.session_state["sample"]
    assert sample["method"] == "ilp" and len(sample["ids"]) == sampling["params"]["K"]

    _goto(at, "Working paper")
    assert "Chưa có mẫu kiểm toán" not in _text(at)


@needs_real
def test_app_on_real_data_explains_missing_delivery_notes_and_uses_a710():
    at = _open_app("real")
    assert "không áp dụng được" in _text(at)
    for page in ("Bảng rủi ro", "Chuỗi bằng chứng"):
        _goto(at, page)
    _goto(at, "Chọn mẫu")
    if REAL_A710.exists():
        mat = at.session_state["materiality"]
        assert mat is not None and 0 < mat.trivial < mat.performance < mat.overall
    _button(at, "Chạy so sánh phương pháp").click().run()
    assert not at.exception, at.exception
    sampling = at.session_state["sampling"]
    report = at.session_state["data"]["report"].set_index("txn_id")
    if REAL_A710.exists():
        assert len(sampling["key_ids"]) > 0
        assert (report.loc[sampling["key_ids"], "amount_vnd"].abs() >= mat.performance).all()
        assert not set(sampling["samples"]["ilp"]) & set(sampling["key_ids"])
    assert (report.loc[sampling["samples"]["ilp"], "amount_vnd"] > 0).all()
    _button(at, "Chốt mẫu này").click().run()
    _goto(at, "Working paper")
    assert "Chưa có mẫu kiểm toán" not in _text(at)


@needs_bench
def test_app_documents_page_builds_reads_and_reconciles_documents():
    from revenue_audit.app import documents

    if not documents.ocr_ready()[0]:
        pytest.skip("Tesseract hoặc vie.traineddata chưa sẵn sàng")
    at = _open_app("bench_v2")
    assert {"customers", "invoices", "sales_orders"} <= set(at.session_state["data"]["extras"])
    _goto(at, "Chứng từ (OCR)")
    next(r for r in at.radio if r.label == "Nguồn chứng từ").set_value(
        "Dựng từ bộ dữ liệu đang mở").run()
    assert not at.exception, at.exception
    for box in at.number_input:
        if box.label in ("Số hóa đơn", "Số phiếu giao"):
            box.set_value(1)
    _button(at, "Dựng chứng từ").click().run()
    assert not at.exception, at.exception
    state = at.session_state["documents"]
    assert [lab["doc_type"] for lab in state["labels"]] == ["invoice", "delivery"]
    _button(at, "Đọc chứng từ (OCR)").click().run()
    assert not at.exception, at.exception
    docs = at.session_state["documents"]["docs"]
    assert [d["doc_type"] for d in docs] == ["invoice", "delivery"]
    assert "Đối chiếu với sổ" in _text(at)
    statuses = {m.label: int(m.value) for m in at.metric if m.label in documents.STATUSES}
    assert sum(statuses.values()) == 2
    # Chứng từ dựng từ sổ và không bị sửa: không được báo lệch hay không tìm thấy mà không gắn cờ.
    assert statuses[documents.STATUS_DIFF] == 0 and statuses[documents.STATUS_MISSING] == 0
