"""Risk Dashboard tĩnh + bảng chứng từ (Master Doc mục 9, Output 1–3).

Sinh từ scoring.risk.build_report. Không đọc nhãn lỗi.
- Output 1: tổng quan và top 20 thẻ rủi ro (HTML).
- Output 2: danh sách giao dịch ưu tiên (CSV, sắp theo điểm).
- Output 3: audit evidence cho từng giao dịch (chứng từ, lý do, thủ tục, phiên bản rule/model).

Cách dùng:
    python -m revenue_audit.scoring.dashboard --bench data/bench_v2 --outdir data/processed
"""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import pandas as pd

from revenue_audit.scoring.risk import load_and_build, load_weights

TOP_N = 20
HIGH, MEDIUM = 70.0, 40.0  # ngưỡng phân nhóm hiển thị, không phải ngưỡng kết luận sai phạm


def _band(score: float) -> str:
    if score >= HIGH:
        return "Cao"
    if score >= MEDIUM:
        return "Trung bình"
    return "Thấp"


def _card(row: pd.Series) -> str:
    return f"""
    <div class="card band-{_band(row.risk_score).lower().replace(' ', '-')}">
      <div class="card-head">
        <span class="txn">{html.escape(row.txn_id)}</span>
        <span class="score">{row.risk_score:.1f}<small>/100</small></span>
      </div>
      <div class="meta">Hóa đơn {html.escape(str(row.invoice_no))} · Phiếu giao {html.escape(str(row.delivery_id))}
        · Bút toán {html.escape(str(row.entry_id))} · {row.amount_vnd:,.0f} VND</div>
      <div class="label">Lý do</div>
      <ul>{''.join(f'<li>{html.escape(r)}</li>' for r in str(row.reasons).split('; ') if r)}</ul>
      <div class="label">Thủ tục khuyến nghị</div>
      <ul>{''.join(f'<li>{html.escape(p)}</li>' for p in str(row.procedure).split(' | ') if p)}</ul>
    </div>"""


def render_html(report: pd.DataFrame, weights: dict, bench_name: str) -> str:
    n = len(report)
    bands = report["risk_score"].map(_band).value_counts()
    family = {
        "Thiếu chứng từ giao hàng (EXI)": int((report["rule_exi"] >= 0.5).sum()),
        "Sai kỳ doanh thu (CUT)": int((report["rule_cut"] >= 0.5).sum()),
        "Trùng chứng từ (DUP)": int((report["rule_dup"] >= 0.5).sum()),
    }
    top = report.head(TOP_N)
    fam_rows = "".join(f"<tr><td>{html.escape(k)}</td><td class='num'>{v:,}</td></tr>" for k, v in family.items())
    w_rows = "".join(
        f"<tr><td>{html.escape(k)}</td><td class='num'>{v:+.3f}</td></tr>" for k, v in weights["weights"].items()
    )
    cards = "".join(_card(r) for r in top.itertuples(index=False))
    return f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Risk Dashboard — {html.escape(bench_name)}</title>
<style>
  :root {{ --bg:#f7f7f5; --fg:#1d1d1b; --muted:#6b6b66; --card:#fff; --line:#e3e2dd;
          --hi:#b42318; --mid:#b54708; --lo:#2e7d32; }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{ --bg:#161614; --fg:#ecebe6; --muted:#9a9a93; --card:#21211e; --line:#34342f; }}
  }}
  :root[data-theme="dark"] {{ --bg:#161614; --fg:#ecebe6; --muted:#9a9a93; --card:#21211e; --line:#34342f; }}
  body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui,sans-serif; }}
  main {{ max-width:1100px; margin:0 auto; padding:24px 16px; }}
  h1 {{ font-size:22px; margin:0 0 4px; }} h2 {{ font-size:17px; margin:28px 0 10px; }}
  .sub {{ color:var(--muted); margin-bottom:18px; }}
  .stats {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; }}
  .stat {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; }}
  .stat b {{ display:block; font-size:22px; }} .stat span {{ color:var(--muted); font-size:13px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
  td, th {{ padding:8px 12px; border-bottom:1px solid var(--line); text-align:left; }}
  td.num {{ text-align:right; font-variant-numeric:tabular-nums; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:12px; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-left:4px solid var(--mid); border-radius:10px; padding:14px; }}
  .band-cao {{ border-left-color:var(--hi); }} .band-thấp {{ border-left-color:var(--lo); }}
  .card-head {{ display:flex; justify-content:space-between; align-items:baseline; }}
  .txn {{ font-weight:600; }} .score {{ font-size:22px; font-weight:700; }} .score small {{ font-size:12px; color:var(--muted); }}
  .meta {{ color:var(--muted); font-size:13px; margin:6px 0 8px; }}
  .label {{ font-size:12px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin-top:6px; }}
  ul {{ margin:4px 0 0; padding-left:18px; font-size:14px; }}
  @media (max-width:520px) {{ main {{ padding:16px; }} }}
</style></head>
<body><main>
  <h1>Risk Dashboard — {html.escape(bench_name)}</h1>
  <div class="sub">Phiên bản mô hình {html.escape(str(weights.get('model_version')))} · trọng số học trên {html.escape(str(weights.get('fit_split')))}.
    Đây là danh sách ưu tiên kiểm tra, không phải kết luận sai phạm.</div>

  <div class="stats">
    <div class="stat"><b>{n:,}</b><span>Giao dịch</span></div>
    <div class="stat"><b>{bands.get('Cao', 0):,}</b><span>Rủi ro cao (≥ {HIGH:.0f})</span></div>
    <div class="stat"><b>{bands.get('Trung bình', 0):,}</b><span>Rủi ro trung bình</span></div>
    <div class="stat"><b>{bands.get('Thấp', 0):,}</b><span>Rủi ro thấp</span></div>
  </div>

  <h2>Số giao dịch có cờ theo họ lỗi</h2>
  <table><tr><th>Họ lỗi</th><th class="num">Số giao dịch</th></tr>{fam_rows}</table>

  <h2>Top {TOP_N} giao dịch ưu tiên</h2>
  <div class="cards">{cards}</div>

  <h2>Trọng số tín hiệu (đã học)</h2>
  <table><tr><th>Tín hiệu</th><th class="num">Hệ số</th></tr>{w_rows}</table>
</main></body></html>"""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bench", default="data/bench_v2")
    p.add_argument("--outdir", default="data/processed")
    args = p.parse_args()

    bench = Path(args.bench)
    weights = load_weights()
    report = load_and_build(bench, weights)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / f"risk_report_{bench.name}.csv"
    html_path = outdir / f"risk_dashboard_{bench.name}.html"
    report.to_csv(csv_path, index=False, encoding="utf-8-sig")
    html_path.write_text(render_html(report, weights, bench.name), encoding="utf-8")
    print(f"ok: {csv_path} ({len(report)} dòng), {html_path}")


if __name__ == "__main__":
    main()
