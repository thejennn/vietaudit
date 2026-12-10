"""Ứng dụng tương tác cho kiểm toán viên: Revenue & Receivables Audit AI-Quantum.

Chạy từ thư mục gốc dự án:
    streamlit run app/streamlit_app.py

Luồng: Dữ liệu -> Bảng rủi ro -> Chuỗi bằng chứng -> Chọn mẫu -> Working paper.
Mọi phép tính nằm trong revenue_audit.app.pipeline; file này chỉ dựng giao diện.

Thêm trang mới: viết một hàm `page_<tên>()` rồi thêm một dòng vào dict `PAGES` ở cuối file.
Dữ liệu dùng chung nằm trong `st.session_state` (xem `STATE_KEYS`).

Thư mục dữ liệu mặc định là `<gốc dự án>/data`; đổi bằng biến môi trường REVENUE_AUDIT_DATA.
"""

from __future__ import annotations

import inspect
import io
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from revenue_audit.app import datasets, documents, materiality, pipeline  # noqa: E402
from revenue_audit.docai import ocr, render  # noqa: E402
from revenue_audit.rules.engine import SIGNAL_CATALOG  # noqa: E402
from revenue_audit.sampling import SamplingProblem  # noqa: E402
from revenue_audit.scoring.risk import FEATURES, REASON, REASON_THRESHOLD  # noqa: E402

DATA_ROOT = Path(os.environ.get("REVENUE_AUDIT_DATA", ROOT / "data"))
DISCLAIMER = ("Không xem cảnh báo AI là kết luận kiểm toán; quyết định cuối cùng thuộc về "
              "kiểm toán viên.")
QAOA_NOTE = ("QAOA ở đây là mô phỏng cổ điển trên CPU/GPU, không chạy trên phần cứng lượng tử. "
             "Thời gian chạy là chi phí mô phỏng.")

# Giá trị khởi đầu của các ô nhập; kiểm toán viên đổi được trên giao diện.
DEFAULT_POOL = 300
DEFAULT_K = 20
DEFAULT_M = 2
DEFAULT_PACK_DOCS = 3  # số hóa đơn / phiếu giao dựng thử ở trang chứng từ
TABLE_ROWS = 500      # số dòng tối đa hiện trong một bảng
PICK_LIST_ROWS = 200  # số giao dịch trong danh sách chọn ở trang chuỗi bằng chứng
HIST_STEP = 10        # bề rộng một cột của biểu đồ phân bố điểm (thang 0-100)
CHART_HEIGHT = 300

# Khóa trong st.session_state mà các trang dùng chung.
STATE_KEYS = {
    "data": "bộ dữ liệu đang mở: label, tables, report, summary, skipped, caveats",
    "materiality": "revenue_audit.app.materiality.Materiality hoặc None",
    "sampling": "kết quả so sánh phương pháp: comparison, samples, params, notes",
    "sample": "mẫu kiểm toán đã chốt: method, ids",
    "reviews": "{txn_id: {review_status, auditor_note}}",
    "documents": "chứng từ của trang OCR: items [(tên, bytes)], labels (nếu dựng từ bộ), docs",
}
# Tín hiệu rule -> mã ngoại lệ, suy từ danh mục của rule engine (exi_* -> rule_exi -> REV-EXI-01).
RULE_FAMILY = {f"rule_{signal.split('_')[0]}": code for signal, code in SIGNAL_CATALOG.items()}
_COMPARE_DEFAULTS = {name: p.default for name, p in
                     inspect.signature(pipeline.compare_methods).parameters.items()
                     if p.default is not inspect.Parameter.empty}


def vnd(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{float(x):,.0f}".replace(",", ".")


def pct(x) -> str:
    return "–" if x is None or pd.isna(x) else f"{100 * float(x):.1f}%".replace(".", ",")


# ---------------------------------------------------------------- dữ liệu (có cache)

@st.cache_data(show_spinner="Đang đọc dữ liệu và chấm điểm rủi ro…")
def _open_dataset(key: str, fingerprint: tuple, data_root: str) -> dict:
    ds = next(d for d in datasets.discover(Path(data_root)) if d.key == key)
    tables = datasets.load(ds)
    return {**_bundle(ds.label, tables, ds.caveats()), "extras": datasets.load_extras(ds)}


@st.cache_data(show_spinner="Đang đọc file tải lên và chấm điểm rủi ro…")
def _open_upload(transactions: bytes, delivery_notes: bytes, ledger_entries: bytes) -> dict:
    tables = pipeline.read_tables({"transactions": io.BytesIO(transactions),
                                   "delivery_notes": io.BytesIO(delivery_notes),
                                   "ledger_entries": io.BytesIO(ledger_entries)})
    return _bundle("Dữ liệu tải lên", tables, {})


def _bundle(label: str, tables: dict, caveats: dict) -> dict:
    return {"label": label, "tables": tables, "report": pipeline.score_tables(tables),
            "summary": pipeline.describe_tables(tables),
            "skipped": pipeline.inapplicable_signals(tables), "caveats": caveats}


@st.cache_data(show_spinner=False)
def _workpaper(path: str, mtime_ns: int):
    try:
        return materiality.parse_a710(path)
    except (materiality.MaterialityError, OSError, KeyError, ValueError) as e:
        return str(e)


@st.cache_data(show_spinner=False)
def _qaoa_benchmark(processed_dir: str, stamp: tuple) -> pd.DataFrame:
    return pipeline.load_qaoa_benchmark(Path(processed_dir))


def _set_data(bundle: dict) -> None:
    """Mở một bộ dữ liệu mới: xóa mẫu, kết quả chọn mẫu và ghi chú của bộ trước."""
    st.session_state["data"] = bundle
    for key in ("materiality", "sampling", "sample", "documents"):
        st.session_state[key] = None
    st.session_state["reviews"] = {}


def _data() -> dict | None:
    data = st.session_state.get("data")
    if data is None:
        st.info("Chưa có dữ liệu. Mở một bộ dữ liệu ở trang **Dữ liệu** trước.")
    return data


def _skipped_notice(skipped: dict) -> None:
    if not skipped:
        return
    names = ", ".join(f"{REASON[k]} ({RULE_FAMILY.get(k, k)})" for k in skipped)
    st.warning(
        f"**Tín hiệu không áp dụng được trên bộ này:** {names}.\n\n"
        f"{next(iter(skipped.values()))} Các tín hiệu này được đặt bằng 0 và không góp vào điểm "
        "rủi ro; hệ thống KHÔNG coi việc thiếu phiếu giao là một phát hiện. Tín hiệu thiếu chứng "
        "từ chỉ còn phản ánh việc ghép hóa đơn với bút toán sổ cái.")


# ---------------------------------------------------------------- trang 1: dữ liệu

def page_data() -> None:
    st.header("Dữ liệu")
    available, problems = datasets.scan(DATA_ROOT)
    mode = st.radio("Nguồn dữ liệu", ["Bộ có sẵn trên đĩa", "Tải lên 3 file CSV"], horizontal=True)

    if mode == "Bộ có sẵn trên đĩa":
        if not available:
            st.error(f"Không tìm thấy bộ dữ liệu nào trong `{DATA_ROOT}`.")
        by_key = {d.key: d for d in available}
        key = st.selectbox("Bộ dữ liệu", list(by_key), index=None,
                           format_func=lambda k: by_key[k].label,
                           placeholder="Chọn một bộ dữ liệu")
        if problems:
            with st.expander(f"{len(problems)} thư mục có bảng nhưng không mở được"):
                for name, why in problems.items():
                    st.write(f"- `{name}`: {why}")
        if st.button("Mở bộ dữ liệu", disabled=key is None, type="primary"):
            try:
                _set_data(_open_dataset(key, by_key[key].fingerprint(), str(DATA_ROOT)))
            except (ValueError, OSError) as e:
                st.error(f"Không mở được bộ dữ liệu: {e}")
    else:
        st.caption("Ba bảng CSV theo docs/SCHEMA.md; ngày dạng yyyy-mm-dd. Bảng transactions là "
                   "kết quả của bước ghép chứng từ (matching).")
        cols = st.columns(len(pipeline.REQUIRED_TABLES))
        files = {name: col.file_uploader(f"{name}.csv", type="csv", key=f"upload_{name}")
                 for name, col in zip(pipeline.REQUIRED_TABLES, cols)}
        ready = all(f is not None for f in files.values())
        if st.button("Đọc file tải lên", disabled=not ready, type="primary"):
            try:
                _set_data(_open_upload(**{name: f.getvalue() for name, f in files.items()}))
            except ValueError as e:
                st.error(f"File không hợp lệ: {e}")

    data = st.session_state.get("data")
    if data is None:
        return
    s = data["summary"]
    st.subheader(data["label"])
    c = st.columns(4)
    c[0].metric("Giao dịch (hóa đơn)", f"{s['n_transactions']:,}".replace(",", "."))
    c[1].metric("Khách hàng", f"{s['n_customers']:,}".replace(",", "."))
    c[2].metric("Phiếu giao hàng", f"{s['n_delivery_notes']:,}".replace(",", "."))
    c[3].metric("Bút toán sổ cái", f"{s['n_ledger_entries']:,}".replace(",", "."))
    start, end = s["period_start"], s["period_end"]
    period = "không xác định" if pd.isna(start) else f"{start:%d/%m/%Y} – {end:%d/%m/%Y}"
    st.write(f"**Kỳ dữ liệu (theo ngày hóa đơn):** {period}")
    st.write(f"**Tổng doanh thu chưa thuế:** {vnd(s['total_amount_vnd'])} VNĐ")
    st.write(f"**Giao dịch chưa ghép được bút toán:** {s['n_without_ledger']:,} · "
             f"**không có phiếu giao:** {s['n_without_delivery']:,} · "
             f"**giá trị ≤ 0 (điều chỉnh giảm / hủy):** {s['n_non_positive']:,}".replace(",", "."))
    _skipped_notice(data["skipped"])
    for name, items in data["caveats"].items():
        with st.expander(f"Ghi chú của bộ dữ liệu: {name}"):
            for item in items:
                st.write(f"- {item}")
    with st.expander("Xem trước các bảng"):
        for name in pipeline.REQUIRED_TABLES:
            st.caption(name)
            st.dataframe(data["tables"][name].head(20), hide_index=True)


# ---------------------------------------------------------------- trang 2: bảng rủi ro

def _risk_filters(report: pd.DataFrame, skipped: dict) -> pd.DataFrame:
    c = st.columns(4)
    lo, hi = c[0].slider("Dải điểm rủi ro", 0.0, 100.0, (0.0, 100.0), step=1.0)
    customers = c[1].multiselect("Khách hàng", sorted(report["customer_id"].astype(str).unique()),
                                 placeholder="Tất cả")
    months = c[2].multiselect("Tháng hóa đơn", sorted(report["month"].dropna().unique()),
                              placeholder="Tất cả")
    usable = [k for k in FEATURES if k not in skipped]
    signals = c[3].multiselect("Có tín hiệu", usable, format_func=lambda k: REASON[k],
                               placeholder="Không lọc")
    keep = report["risk_score"].between(lo, hi)
    if customers:
        keep &= report["customer_id"].astype(str).isin(customers)
    if months:
        keep &= report["month"].isin(months)
    for k in signals:
        keep &= report[k] >= REASON_THRESHOLD[k]
    return report[keep]


def page_risk() -> None:
    st.header("Bảng rủi ro")
    data = _data()
    if data is None:
        return
    st.caption(DISCLAIMER)
    _skipped_notice(data["skipped"])
    report = data["report"].assign(
        band=lambda d: d["risk_score"].map(pipeline.band),
        month=lambda d: d["invoice_date"].astype(str).str[:7])

    bands = report["band"].value_counts()
    c = st.columns(len(bands) + 1)
    c[0].metric("Giao dịch", f"{len(report):,}".replace(",", "."))
    for col, (name, count) in zip(c[1:], bands.items()):
        col.metric(f"Mức {name}", f"{count:,}".replace(",", "."))

    left, right = st.columns(2)
    edges = list(range(0, 100 + HIST_STEP, HIST_STEP))
    bins = pd.cut(report["risk_score"], bins=edges, include_lowest=True,
                  labels=[f"{a}–{b}" for a, b in zip(edges, edges[1:])])
    hist = (bins.value_counts(sort=False).rename("so_giao_dich").rename_axis("dai_diem")
            .reset_index().assign(dai_diem=lambda d: d["dai_diem"].astype(str)))
    left.subheader("Phân bố điểm rủi ro")
    left.altair_chart(
        alt.Chart(hist, height=CHART_HEIGHT).mark_bar().encode(
            x=alt.X("dai_diem:N", sort=None, title="Dải điểm", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("so_giao_dich:Q", title="Số giao dịch (thang symlog)",
                    scale=alt.Scale(type="symlog")),
            tooltip=[alt.Tooltip("dai_diem:N", title="Dải điểm"),
                     alt.Tooltip("so_giao_dich:Q", title="Số giao dịch")]),
        width="stretch")
    family = pd.DataFrame([
        {"ma": code, "ly_do": REASON[k],
         "so_giao_dich": int((report[k] >= REASON_THRESHOLD[k]).sum()),
         "ap_dung": "không áp dụng trên bộ này" if k in data["skipped"] else "áp dụng"}
        for k, code in RULE_FAMILY.items()])
    right.subheader("Số giao dịch có cờ theo họ lỗi")
    right.altair_chart(
        alt.Chart(family, height=CHART_HEIGHT).mark_bar().encode(
            x=alt.X("ma:N", sort=None, title="Mã ngoại lệ", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("so_giao_dich:Q", title="Số giao dịch"),
            color=alt.Color("ap_dung:N", title="Tín hiệu", legend=alt.Legend(orient="bottom")),
            tooltip=[alt.Tooltip("ma:N", title="Mã"), alt.Tooltip("ly_do:N", title="Ý nghĩa"),
                     alt.Tooltip("so_giao_dich:Q", title="Số giao dịch"),
                     alt.Tooltip("ap_dung:N", title="Tín hiệu")]),
        width="stretch")
    right.caption(" · ".join(f"{r.ma}: {r.ly_do}" for r in family.itertuples()))

    st.subheader("Danh sách giao dịch")
    shown = _risk_filters(report, data["skipped"])
    st.caption(f"{len(shown):,} giao dịch khớp bộ lọc, sắp theo điểm giảm dần; hiện tối đa "
               f"{TABLE_ROWS} dòng đầu.".replace(",", "."))
    cols = ["txn_id", "invoice_no", "customer_id", "amount_vnd", "invoice_date", "delivery_date",
            "posting_date", "risk_score", "band", "reasons", "procedure"]
    st.dataframe(shown[cols].head(TABLE_ROWS), hide_index=True, column_config={
        "amount_vnd": st.column_config.NumberColumn("amount_vnd", format="localized"),
        "risk_score": st.column_config.ProgressColumn("risk_score", min_value=0, max_value=100,
                                                      format="%.1f")})


# ---------------------------------------------------------------- trang 3: chuỗi bằng chứng

def _pick_lists(data: dict) -> dict[str, list[str]]:
    report = data["report"]
    lists = {"Điểm rủi ro cao nhất": report["txn_id"].head(PICK_LIST_ROWS).tolist()}
    sample = st.session_state.get("sample")
    if sample:
        lists["Mẫu kiểm toán đã chốt"] = list(sample["ids"])
    sampling = st.session_state.get("sampling")
    if sampling and len(sampling["key_ids"]):
        lists["Khoản mục trọng yếu (kiểm tra 100%)"] = list(sampling["key_ids"])
    return lists


def page_evidence() -> None:
    st.header("Chuỗi bằng chứng")
    data = _data()
    if data is None:
        return
    st.caption(DISCLAIMER)
    report = data["report"].set_index("txn_id")
    lists = _pick_lists(data)
    c = st.columns([1, 2, 1])
    which = c[0].selectbox("Danh sách", list(lists))
    picked = c[1].selectbox(
        "Giao dịch", lists[which],
        format_func=lambda t: f"{t} · điểm {report.at[t, 'risk_score']:.1f} · "
                              f"{vnd(report.at[t, 'amount_vnd'])} VNĐ")
    typed = c[2].text_input("Hoặc nhập mã giao dịch").strip()
    if typed and typed not in report.index:
        st.error(f"Không có giao dịch `{typed}` trong bộ dữ liệu.")
        return
    txn_id = typed or picked
    if txn_id is None:
        return

    row = report.loc[txn_id]
    chain = pipeline.evidence_chain(txn_id, data["tables"])
    c = st.columns(4)
    c[0].metric("Điểm rủi ro", f"{row['risk_score']:.1f} / 100")
    c[1].metric("Mức", pipeline.band(row["risk_score"]))
    c[2].metric("Giá trị (VNĐ)", vnd(row["amount_vnd"]))
    c[3].metric("Khách hàng", str(row["customer_id"])[:28])

    st.subheader("Lý do cảnh báo")
    reasons = [r for r in str(row["reasons"]).split("; ") if r]
    st.write("\n".join(f"- {r}" for r in reasons) if reasons else "Không có tín hiệu nổi bật.")
    st.subheader("Thủ tục kiểm toán khuyến nghị")
    st.write("\n".join(f"- {p}" for p in str(row["procedure"]).split(" | ")))

    st.subheader("Chứng từ")
    for note in chain["notes"]:
        st.write(f"- {note}")
    st.caption("Hóa đơn (dòng giao dịch đã ghép)")
    st.dataframe(pd.DataFrame([chain["invoice"]]), hide_index=True)
    st.caption(f"Phiếu giao hàng: {len(chain['delivery_notes'])} dòng")
    st.dataframe(chain["delivery_notes"], hide_index=True)
    st.caption(f"Bút toán sổ cái: {len(chain['ledger'])} dòng")
    st.dataframe(chain["ledger"], hide_index=True)
    st.caption(f"rule_version: {row['rule_version']} · model_version: {row['model_version']}")

    st.subheader("Đánh giá của kiểm toán viên")
    current = st.session_state["reviews"].get(txn_id, {})
    statuses = list(pipeline.REVIEW_STATUSES)
    with st.form(f"review_{txn_id}"):
        status = st.selectbox("Trạng thái xem xét", statuses,
                              index=statuses.index(current.get("review_status", statuses[0])))
        note = st.text_area("Ghi chú", value=current.get("auditor_note", ""))
        if st.form_submit_button("Lưu đánh giá"):
            st.session_state["reviews"][txn_id] = {"review_status": status, "auditor_note": note}
            st.success(f"Đã lưu đánh giá cho {txn_id}.")


# ---------------------------------------------------------------- trang 4: chọn mẫu

def _materiality_section(data: dict):
    """Chọn nguồn mức trọng yếu. Trả về Materiality hoặc None."""
    st.subheader("Mức trọng yếu")
    s = data["summary"]
    papers = {}
    for path in materiality.find_workpapers(DATA_ROOT):
        parsed = _workpaper(str(path), path.stat().st_mtime_ns)
        if isinstance(parsed, materiality.Materiality):
            papers[f"A710 trên đĩa: {path.relative_to(DATA_ROOT).as_posix()}"] = parsed
    options = ["Không dùng", *papers, "Tải lên file A710", "Nhập tay"]
    matching = [name for name, m in papers.items()
                if materiality.matches_period(m, s["period_start"], s["period_end"])]
    default = options.index(matching[0]) if matching else 0
    choice = st.radio("Nguồn mức trọng yếu", options, index=default,
                      help="Giao dịch có giá trị tuyệt đối từ mức trọng yếu thực hiện trở lên "
                           "được kiểm tra 100% và tách khỏi tổng thể chọn mẫu.")
    mat = None
    try:
        if choice in papers:
            mat = papers[choice]
        elif choice == "Tải lên file A710":
            upload = st.file_uploader("Giấy làm việc A710 (.xlsx)", type="xlsx")
            if upload is not None:
                mat = materiality.parse_a710(upload)
        elif choice == "Nhập tay":
            c = st.columns(3)
            values = [col.number_input(f"{label} (VNĐ)", min_value=0.0, value=None, step=1e6,
                                       format="%.0f")
                      for col, label in zip(c, materiality.FIELD_NAMES.values())]
            if all(v for v in values):
                mat = materiality.Materiality(*values)
    except materiality.MaterialityError as e:
        st.error(str(e))
    if mat is None:
        if choice != "Không dùng":
            st.info("Chưa có mức trọng yếu hợp lệ; tạm thời chọn mẫu trên toàn bộ tổng thể.")
        return None
    c = st.columns(3)
    for col, (key, label) in zip(c, materiality.FIELD_NAMES.items()):
        col.metric(label, f"{vnd(getattr(mat, key))} VNĐ")
    detail = [mat.source]
    if mat.client:
        detail.append(f"khách hàng: {mat.client}")
    if mat.period_end:
        detail.append(f"ngày kết thúc kỳ: {mat.period_end:%d/%m/%Y}")
    st.caption(" · ".join(detail))
    if mat.period_end and not materiality.matches_period(mat, s["period_start"], s["period_end"]):
        st.warning("Ngày kết thúc kỳ trên A710 nằm ngoài kỳ của bộ dữ liệu đang mở. Kiểm tra lại "
                   "xem giấy làm việc này có đúng là của khách hàng và kỳ đang kiểm toán không.")
    return mat


def _comparison_view(comparison: pd.DataFrame) -> pd.DataFrame:
    names = {"label": "Phương pháp", "status": "Trạng thái", "feasible": "Thỏa ràng buộc",
             "objective": "Tổng rủi ro của mẫu", "optimality_gap_pct": "Gap so với ILP (%)",
             "risk_coverage": "Phủ rủi ro", "monetary_coverage": "Phủ giá trị",
             "customers": "Số khách hàng", "months": "Số tháng", "violations": "Số vi phạm",
             "runtime_s": "Thời gian (giây)"}
    return comparison[[c for c in names if c in comparison.columns]].rename(columns=names)


def page_sampling() -> None:
    st.header("Chọn mẫu kiểm toán")
    data = _data()
    if data is None:
        return
    st.caption("Kiểm toán viên đặt tiêu chí; thuật toán tìm tổ hợp phù hợp nhất. " + DISCLAIMER)
    report = data["report"]

    mat = _materiality_section(data)
    st.session_state["materiality"] = mat
    parts = materiality.partition_population(report, mat.performance if mat else None)
    summary = materiality.partition_summary(parts)
    st.dataframe(summary, hide_index=True, column_config={
        "Giá trị (VNĐ)": st.column_config.NumberColumn(format="localized"),
        "Tỷ trọng giá trị": st.column_config.NumberColumn(format="percent")})
    population = parts["sampling"]
    if len(parts["key"]):
        with st.expander(f"{len(parts['key'])} khoản mục trọng yếu, kiểm tra 100%"):
            st.dataframe(parts["key"][["txn_id", "invoice_no", "customer_id", "amount_vnd",
                                       "invoice_date", "risk_score", "reasons"]]
                         .sort_values("amount_vnd", ascending=False).head(TABLE_ROWS),
                         hide_index=True)
    if len(population) < 2:
        st.error("Tổng thể chọn mẫu còn dưới 2 giao dịch; không có gì để tối ưu.")
        return

    st.subheader("Tiêu chí chọn mẫu")
    c = st.columns(4)
    pool_n = int(c[0].number_input(
        "Cỡ tập ứng viên (theo điểm rủi ro giảm dần)", min_value=2, max_value=len(population),
        value=min(DEFAULT_POOL, len(population)),
        help=f"QAOA mô phỏng chỉ chạy trực tiếp khi cỡ tập ≤ {pipeline.QAOA_LIVE_MAX_N}."))
    k = int(c[1].number_input("K: số mẫu cần chọn", min_value=1, max_value=pool_n,
                              value=min(DEFAULT_K, max(1, pool_n // 2))))
    m = int(c[2].number_input("m: số mẫu tối đa mỗi khách hàng", min_value=1, value=DEFAULT_M))
    seed = int(c[3].number_input("Seed (Random, MUS, QAOA)", min_value=0,
                                 value=_COMPARE_DEFAULTS["seed"]))
    classical = [name for name in pipeline.METHOD_LABEL if name != "qaoa"]
    methods = st.multiselect("Phương pháp", list(pipeline.METHOD_LABEL), default=classical,
                             format_func=pipeline.METHOD_LABEL.get)
    qaoa = {}
    if "qaoa" in methods:
        st.info(QAOA_NOTE)
        c = st.columns(3)
        qaoa["qaoa_reps"] = int(c[0].number_input("QAOA: số lớp p", min_value=1,
                                                  value=_COMPARE_DEFAULTS["qaoa_reps"]))
        qaoa["qaoa_penalty"] = float(c[1].number_input("QAOA: hệ số phạt", min_value=0.0,
                                                       value=_COMPARE_DEFAULTS["qaoa_penalty"]))
        qaoa["qaoa_maxiter"] = int(c[2].number_input("QAOA: số vòng tối ưu", min_value=1,
                                                     value=_COMPARE_DEFAULTS["qaoa_maxiter"]))

    if st.button("Chạy so sánh phương pháp", type="primary", disabled=not methods):
        pool = pipeline.candidate_pool(population, pool_n)
        try:
            problem = SamplingProblem.from_frame(pool, k, m)
        except ValueError as e:
            st.error(f"Tiêu chí không hợp lệ: {e}")
            return
        with st.spinner("Đang chạy các phương pháp chọn mẫu…"):
            comparison, results = pipeline.compare_methods(problem, methods, seed=seed, **qaoa)
        st.session_state["sampling"] = {
            "comparison": comparison,
            "samples": {name: list(res.candidate_ids) for name, res in results.items()},
            "feasible": [name for name, res in results.items() if res.feasible],
            "params": {"pool": pool_n, "K": k, "m": m, "seed": seed, **qaoa},
            "notes": list(problem.notes),
            "key_ids": parts["key"]["txn_id"].tolist(),
        }
        st.session_state["sample"] = None

    sampling = st.session_state.get("sampling")
    if sampling:
        st.subheader("So sánh phương pháp")
        p = sampling["params"]
        st.caption(f"Tập ứng viên {p['pool']} giao dịch, K = {p['K']}, m = {p['m']}, "
                   f"seed = {p['seed']}. Mọi phương pháp chấm trên cùng hàm mục tiêu (tổng điểm "
                   "rủi ro của mẫu); gap tính so với nghiệm ILP.")
        for note in sampling["notes"]:
            st.info(note)
        st.dataframe(_comparison_view(sampling["comparison"]), hide_index=True)
        if sampling["feasible"]:
            c = st.columns([2, 1])
            preferred = "ilp" if "ilp" in sampling["feasible"] else sampling["feasible"][0]
            adopt = c[0].selectbox("Phương pháp dùng làm mẫu kiểm toán", sampling["feasible"],
                                   index=sampling["feasible"].index(preferred),
                                   format_func=pipeline.METHOD_LABEL.get)
            if c[1].button("Chốt mẫu này"):
                st.session_state["sample"] = {"method": adopt, "ids": sampling["samples"][adopt]}
        else:
            st.warning("Không phương pháp nào cho mẫu thỏa mọi ràng buộc. Thử nới K hoặc m.")

    sample = st.session_state.get("sample")
    if sample:
        st.subheader(f"Mẫu đã chốt: {pipeline.METHOD_LABEL[sample['method']]} "
                     f"({len(sample['ids'])} giao dịch)")
        chosen = report[report["txn_id"].isin(sample["ids"])]
        st.dataframe(chosen[["txn_id", "invoice_no", "customer_id", "amount_vnd", "invoice_date",
                             "risk_score", "reasons", "procedure"]], hide_index=True)

    _qaoa_benchmark_section()
    _e2e_tradeoff_section()


def _e2e_tradeoff_section() -> None:
    """Điểm đánh đổi ML với QAOA, đọc từ kết quả bài trọn luồng đã đo (không chạy lại trong app)."""
    e2e = pipeline.load_e2e_summary(DATA_ROOT / datasets.PROCESSED_DIR)
    with st.expander("Điểm đánh đổi ML với QAOA: kết quả trọn luồng đã đo"):
        if e2e is None:
            st.write(f"Chưa có file `{pipeline.E2E_SUMMARY}`. Chạy "
                     "`python -m revenue_audit.benchmark.e2e_tradeoff --out "
                     "data/processed/e2e_tradeoff.csv` để tạo.")
            return
        st.caption(
            "ML chấm điểm rủi ro → lấy n giao dịch điểm cao nhất → chọn mẫu dưới ràng buộc. Đo trên "
            "các tập lỗi chưa thấy của bench_v2, 5 seed; KHÔNG phải kết quả trên bộ dữ liệu đang mở. "
            + QAOA_NOTE + " Chi tiết: docs/results/e2e_tradeoff.md.")
        st.markdown("**Chênh lệch tỉ lệ lỗi thật trong mẫu (điểm %)**: do đổi cách chấm điểm ML, "
                    "so với do đổi bộ tối ưu (chỉ tính mẫu thỏa ràng buộc).")
        st.dataframe(e2e["effects"].rename(columns={
            "pool": "Danh sách ngắn n", "scorer_effect_pp": "Do đổi cách chấm (ML)",
            "selector_effect_pp": "Do đổi bộ tối ưu"}).round(1), hide_index=True)
        st.markdown("**Chi phí của bộ tối ưu** (cùng bài toán; QAOA chỉ chạy được tới n = 16).")
        st.dataframe(e2e["cost"].assign(
            selector=e2e["cost"]["selector"].map(lambda m: pipeline.METHOD_LABEL.get(m, m)),
            feasible_rate=100 * e2e["cost"]["feasible_rate"]).rename(columns={
                "pool": "Danh sách ngắn n", "selector": "Bộ tối ưu",
                "runtime_s": "Thời gian TB (giây)", "runtime_max_s": "Thời gian lớn nhất (giây)",
                "n_qubits": "Số qubit", "feasible_rate": "Thỏa ràng buộc (%)",
                "gap_pct": "Gap so với ILP (%)"}).round(4), hide_index=True)
        if e2e["scoring_s"] is not None:
            st.caption(f"Học và chấm điểm cả 5 mô hình ML: {e2e['scoring_s']:.2f} giây mỗi lần chạy.")


def _qaoa_benchmark_section() -> None:
    processed = DATA_ROOT / datasets.PROCESSED_DIR
    stamp = tuple((p.name, p.stat().st_mtime_ns)
                  for p in sorted(processed.glob(pipeline.QAOA_BENCH_GLOB)))
    with st.expander("Kết quả benchmark QAOA đã đo (bài lớn hơn mức chạy trực tiếp)"):
        bench = _qaoa_benchmark(str(processed), stamp)
        if bench.empty:
            st.write(f"Chưa có file `{pipeline.QAOA_BENCH_GLOB}` trong `{processed}`.")
            return
        sources = sorted({str(b) for b in bench["bench"].dropna().unique()})
        st.caption(
            QAOA_NOTE + " Các số dưới đây đọc từ file kết quả benchmark"
            + (f" trên bộ {', '.join(sources)}" if sources else "")
            + "; đây KHÔNG phải kết quả trên bộ dữ liệu đang mở. Gap tính trên các lần chạy cho "
              "mẫu thỏa ràng buộc.")
        only_qaoa = st.checkbox("Chỉ hiện QAOA", value=True)
        view = bench[bench["method"] == "qaoa"] if only_qaoa else bench
        st.dataframe(view.rename(columns={
            "file": "File kết quả", "n": "Số ứng viên n", "method": "Phương pháp",
            "runs": "Số lần chạy", "feasible_runs": "Số lần khả thi",
            "gap_pct_mean": "Gap trung bình (%)", "gap_pct_median": "Gap trung vị (%)",
            "runtime_s_mean": "Thời gian TB (giây)", "n_qubits_max": "Số qubit",
            "bench": "Bộ dữ liệu", "pool": "Tập ứng viên", "simulator": "Bộ mô phỏng",
            "penalty": "Hệ số phạt", "p": "Số lớp p", "maxiter": "Số vòng tối ưu",
            "selection": "Cách chọn nghiệm"}), hide_index=True)


# ---------------------------------------------------------------- trang 5: working paper

def _reviews_frame() -> pd.DataFrame:
    reviews = st.session_state.get("reviews") or {}
    if not reviews:
        return pipeline.init_reviews([])
    return pd.DataFrame([{"txn_id": t, **r} for t, r in reviews.items()])


def page_working_paper() -> None:
    st.header("Working paper")
    data = _data()
    if data is None:
        return
    sample = st.session_state.get("sample")
    sampling = st.session_state.get("sampling")
    if not sample or not sampling:
        st.info("Chưa có mẫu kiểm toán. Chạy so sánh và chốt một mẫu ở trang **Chọn mẫu** trước.")
        return
    report, s = data["report"], data["summary"]
    key_items = report[report["txn_id"].isin(sampling["key_ids"])]
    reviews = _reviews_frame()
    mat = st.session_state.get("materiality")

    meta = {
        "Bộ dữ liệu": data["label"],
        "Kỳ dữ liệu": f"{s['period_start']:%Y-%m-%d} đến {s['period_end']:%Y-%m-%d}",
        "Số giao dịch": s["n_transactions"],
        "Tổng doanh thu chưa thuế (VNĐ)": f"{s['total_amount_vnd']:,.0f}",
        "Tín hiệu không áp dụng": "; ".join(REASON[k] for k in data["skipped"]) or "không có",
    }
    meta.update(dict(mat.as_rows()) if mat else {"Mức trọng yếu": "không dùng"})
    meta.update({
        "Khoản mục trọng yếu kiểm tra 100%": len(key_items),
        "Phương pháp chọn mẫu": pipeline.METHOD_LABEL[sample["method"]],
        **{f"Tham số {name}": value for name, value in sampling["params"].items()},
        "Số mẫu": len(sample["ids"]),
        "Lưu ý": DISCLAIMER,
    })

    done = reviews[reviews["review_status"] != pipeline.REVIEW_STATUSES[0]]
    in_scope = set(sample["ids"]) | set(sampling["key_ids"])
    c = st.columns(3)
    c[0].metric("Mẫu kiểm toán", len(sample["ids"]))
    c[1].metric("Khoản mục trọng yếu", len(key_items))
    c[2].metric("Đã có đánh giá", f"{len(set(done['txn_id']) & in_scope)} / {len(in_scope)}")
    st.dataframe(pd.DataFrame({"Mục": list(meta), "Giá trị": [str(v) for v in meta.values()]}),
                 hide_index=True)
    inv_flags, inv_summary = None, None
    inv_dir = DATA_ROOT / "raw" / "invoices"
    if inv_dir.exists():
        try:
            inv_flags, inv_summary = pipeline.purchase_invoice_check(inv_dir)
        except ValueError as e:
            st.warning(f"Không nạp được hóa đơn đầu vào: {e}")
    content = pipeline.working_paper(report, sample["ids"], reviews, sampling["comparison"], meta,
                                     key_items=key_items, invoice_flags=inv_flags,
                                     invoice_summary=inv_summary)
    st.download_button(
        "Tải working paper (Excel)", data=content,
        file_name=f"working_paper_{s['period_end']:%Y}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


# ---------------------------------------------------------------- trang 6: chứng từ (OCR)

@st.cache_data(show_spinner=False)
def _read_document(name: str, content: bytes, customers: tuple | None, period: tuple,
                   config_json: str) -> dict:
    """OCR + trích trường một chứng từ; cache theo nội dung file và cấu hình."""
    import json

    return documents.read_document(content, name, list(customers) if customers else None,
                                   period, json.loads(config_json))


def _build_pack(tables: dict, n_invoices: int, n_deliveries: int, level: str, tamper_rate: float,
                seed: int) -> dict:
    """Dựng chứng từ từ các dòng của bộ đang mở rồi thêm nhiễu kiểu scan. Trả về items và labels."""
    import tempfile

    items = []
    with tempfile.TemporaryDirectory() as tmp:
        labels = documents.render_pack(tables, Path(tmp), n_invoices, n_deliveries, seed, tamper_rate)
        for lab in labels:
            image = render.augment(render.rasterize_pdf(Path(tmp) / lab["file"]), level,
                                   render._stable_seed(seed, lab["file"], level))
            buf = io.BytesIO()
            image.save(buf, "PNG")
            name = Path(lab["file"]).with_suffix(".png").name
            lab["file"] = name
            items.append((name, buf.getvalue()))
    return {"items": items, "labels": labels, "docs": None}


def _documents_source(tables: dict) -> None:
    """Chọn nguồn chứng từ; ghi kết quả vào st.session_state['documents']."""
    upload, generate = "Tải lên ảnh / PDF", "Dựng từ bộ dữ liệu đang mở"
    source = st.radio("Nguồn chứng từ", [upload, generate], horizontal=True)
    if source == upload:
        files = st.file_uploader("Hóa đơn, phiếu giao hàng (một trang A4 mỗi file)",
                                 type=["pdf", "png", "jpg", "jpeg", "tif", "tiff", "bmp"],
                                 accept_multiple_files=True)
        if files and st.button("Dùng các file này"):
            st.session_state["documents"] = {"items": [(f.name, f.getvalue()) for f in files],
                                             "labels": None, "docs": None}
        return
    if not {"invoices", "customers"} <= set(tables):
        st.warning("Bộ dữ liệu đang mở không có bảng invoices và customers nên không dựng được "
                   "chứng từ. Hãy tải ảnh chứng từ lên.")
        return
    st.caption("Chứng từ được dựng từ chính các dòng của bộ dữ liệu, rồi thêm nhiễu kiểu scan. "
               "Đây là ảnh dựng để kiểm tra luồng, không phải ảnh scan thật. Có thể sửa có kiểm "
               "soát ngày hoặc số tiền trên một phần chứng từ để xem hệ thống có báo lệch không.")
    has_delivery = tables["delivery_notes"]["delivery_date"].notna().any() and "sales_orders" in tables
    c = st.columns(5)
    n_inv = c[0].number_input("Số hóa đơn", min_value=0, value=DEFAULT_PACK_DOCS, step=1)
    n_dlv = c[1].number_input("Số phiếu giao", min_value=0, value=DEFAULT_PACK_DOCS if has_delivery else 0, step=1,
                              disabled=not has_delivery)
    level = c[2].selectbox("Mức nhiễu", list(render.NOISE_LEVELS))
    tamper = c[3].slider("Tỉ lệ chứng từ bị sửa", 0.0, 1.0, 0.0, 0.05)
    seed = c[4].number_input("Seed", min_value=0, value=0, step=1)
    if st.button("Dựng chứng từ") and n_inv + n_dlv > 0:
        with st.spinner("Đang dựng chứng từ…"):
            st.session_state["documents"] = _build_pack(tables, int(n_inv), int(n_dlv), level,
                                                        float(tamper), int(seed))


def page_documents() -> None:
    import json

    st.header("Chứng từ (OCR)")
    data = _data()
    if data is None:
        return
    st.caption(DISCLAIMER)
    ready, why = documents.ocr_ready()
    if not ready:
        st.error(why)
        return
    tables = {**data.get("extras", {}), **data["tables"]}
    config = ocr.load_config()
    customers = documents.customer_names(tables)
    inferred = documents.infer_period(tables)
    c = st.columns(2)
    start = c[0].date_input("Kỳ kiểm toán: từ ngày",
                            value=pd.Timestamp(inferred[0]).date() if inferred else None)
    end = c[1].date_input("đến ngày", value=pd.Timestamp(inferred[1]).date() if inferred else None)
    period = (start.isoformat(), end.isoformat()) if start and end else None
    reads = "hai lần đọc" if config.get("secondary_profile") else "một lần đọc"
    st.caption(
        f"Cấu hình OCR: {reads} (cấu hình {config.get('primary_profile') or 'base'}"
        + (f" và {config['secondary_profile']}" if config.get("secondary_profile") else "")
        + "); ngưỡng confidence theo trường "
        + ("đã hiệu chỉnh trên phần dev." if config.get("calibrated_on") else "mặc định.")
        + (f" Danh mục khách hàng: {len(customers)} tên." if customers
           else " Bộ dữ liệu không có danh mục khách hàng: tên khách hàng không được đối chiếu.")
        + " Ngày ngoài kỳ kiểm toán bị gắn cờ.")

    _documents_source(tables)
    state = st.session_state.get("documents")
    if not state:
        return
    st.write(f"{len(state['items'])} chứng từ đã sẵn sàng.")
    if st.button("Đọc chứng từ (OCR)", type="primary"):
        docs, bar = [], st.progress(0.0, "Đang OCR…")
        for i, (name, content) in enumerate(state["items"], 1):
            docs.append(_read_document(name, content, tuple(customers) if customers else None,
                                       period, json.dumps(config, sort_keys=True)))
            bar.progress(i / len(state["items"]), f"Đang OCR… {i}/{len(state['items'])}")
        bar.empty()
        state["docs"] = docs
    if not state.get("docs"):
        return

    st.subheader("Sổ đăng ký chứng từ")
    st.caption("Kiểm toán viên sửa giá trị đọc sai ngay trong bảng và đánh dấu 'Đã xác nhận' cho "
               "chứng từ có trường bị gắn cờ. Chứng từ chưa xác nhận không được tự kết luận khớp hay lệch.")
    reg = documents.register(state["docs"])
    reg.insert(3, "confirmed", False)
    edited = st.data_editor(
        reg, hide_index=True, disabled=["file", "doc_type", "needs_review", "flagged_fields"],
        column_config={"confirmed": st.column_config.CheckboxColumn("Đã xác nhận"),
                       "needs_review": st.column_config.CheckboxColumn("Cần xem lại"),
                       "flagged_fields": st.column_config.TextColumn("Trường bị gắn cờ", width="large")},
        key=f"register_{len(state['docs'])}_{state['docs'][0]['file']}")
    effective = edited.assign(needs_review=edited["needs_review"] & ~edited["confirmed"])
    effective = effective.astype(object).where(effective.notna(), None)

    st.subheader("Đối chiếu với sổ")
    rec = documents.reconcile_documents(effective.drop(columns="confirmed"), tables)
    counts = rec["status"].value_counts()
    for col, status in zip(st.columns(len(documents.STATUSES)), documents.STATUSES):
        col.metric(status, int(counts.get(status, 0)))
    if state.get("labels"):
        truth = {lab["file"]: lab["tampered"] for lab in state["labels"]}
        kinds = {"date": "ngày", "amount": "số tiền"}
        rec["Sửa khi dựng (nhãn)"] = rec["file"].map(
            lambda f: kinds.get(truth.get(f), "không sửa"))
    st.dataframe(rec.rename(columns={"file": "File", "doc_type": "Loại", "key": "Mã chứng từ",
                                     "status": "Trạng thái", "tentative": "Tạm tính",
                                     "txn_id": "Giao dịch", "detail": "Chi tiết"}), hide_index=True)
    with st.expander("Xem ảnh chứng từ"):
        names = [n for n, _ in state["items"]]
        pick = st.selectbox("Chứng từ", names)
        st.image(documents.load_image(dict(state["items"])[pick], pick))


# ---------------------------------------------------------------- đăng ký trang

# Thêm trang mới: viết hàm page_<tên>() ở trên (hoặc import từ module khác) rồi thêm một dòng
# vào dict này. Thứ tự trong dict là thứ tự trên thanh bên.
PAGES = {
    "Dữ liệu": page_data,
    "Bảng rủi ro": page_risk,
    "Chuỗi bằng chứng": page_evidence,
    "Chứng từ (OCR)": page_documents,
    "Chọn mẫu": page_sampling,
    "Working paper": page_working_paper,
}


def main() -> None:
    st.set_page_config(page_title="Revenue & Receivables Audit AI-Quantum", layout="wide")
    for key in STATE_KEYS:
        st.session_state.setdefault(key, {} if key == "reviews" else None)
    with st.sidebar:
        st.title("Revenue & Receivables Audit")
        page = st.radio("Trang", list(PAGES), key="page")
        data = st.session_state["data"]
        st.divider()
        st.caption(f"Bộ dữ liệu: {data['label'] if data else 'chưa mở'}")
        st.caption(DISCLAIMER)
    PAGES[page]()


main()
