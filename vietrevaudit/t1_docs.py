"""T1: trích trường từ ảnh hóa đơn và phát hiện chứng từ bị sửa (DOC-01) bằng cách đối chiếu OCR với
hóa đơn điện tử có cấu trúc.

Với mỗi hóa đơn được chọn, dựng PDF từ bản ghi (chứng từ gốc) hoặc từ giá trị đã bị sửa (DOC-01, lấy
từ bảng doc_tamper), thêm nhiễu kiểu scan rồi chạy OCR Tesseract của dự án (revenue_audit.docai).
Hai phép đo:
  - độ chính xác trích từng trường (số hóa đơn, ngày, tên khách, tiền hàng) trên chứng từ không bị sửa;
  - phát hiện sửa chứng từ: cờ "tamper" khi trường OCR khác bản ghi điện tử (số tiền khác, ngày lệch,
    tên không khớp với độ tương đồng < 0,9). Chỉ số: recall trên chứng từ bị sửa, tỷ lệ báo nhầm trên
    chứng từ nguyên bản, theo mức nhiễu và theo mức khó L1-L3.

Chạy bằng venv có pytesseract:
    ~/.venvs/revenue-audit/Scripts/python -m vietrevaudit.t1_docs --data data/vietrevaudit_v3_S
"""
from __future__ import annotations

import argparse
import json
import tempfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from revenue_audit.docai import render as R
from revenue_audit.docai.ocr import extract, load_config

LEVELS = ("clean", "medium", "heavy")
FIELDS = ("invoice_no", "invoice_date", "customer_name", "amount_vnd")


def build_record(row, tamper: dict | None, rng) -> tuple[R.InvoiceRecord, dict]:
    shown = dict(invoice_no=str(row["invoice_no"]), invoice_date=row["invoice_date"],
                 customer_name=row["buyer_name"], amount_vnd=int(row["amount_vnd"]))
    if tamper:
        v = tamper["shown"]
        f = tamper["field"]
        shown[f] = int(float(v)) if f == "amount_vnd" else v
    rec = R.InvoiceRecord(invoice_no=shown["invoice_no"], customer_name=shown["customer_name"],
                          invoice_date=date.fromisoformat(shown["invoice_date"]),
                          amount_vnd=shown["amount_vnd"], tax_vnd=int(row["tax_vnd"]),
                          money_fmt=int(rng.integers(0, 4)), date_fmt=int(rng.integers(0, 2)),
                          vat_rate=0.08 if round(row["tax_vnd"] / max(row["amount_vnd"], 1), 2) == 0.08 else 0.10,
                          layout=str(rng.choice(list("ABC"))))
    truth = dict(invoice_no=str(row["invoice_no"]), invoice_date=row["invoice_date"],
                 customer_name=row["buyer_name"], amount_vnd=int(row["amount_vnd"]))
    return rec, truth


def compare(read: dict, truth: dict) -> dict:
    out = {}
    for f in FIELDS:
        v = read["fields"][f]["value"]
        if v is None:
            out[f] = "missing"
        elif f == "customer_name":
            out[f] = "ok" if fuzz.ratio(str(v).upper(), truth[f].upper()) / 100 >= 0.9 else "diff"
        elif f == "invoice_no":
            out[f] = "ok" if str(v).lstrip("0") == truth[f].lstrip("0") else "diff"
        else:
            out[f] = "ok" if str(v) == str(truth[f]) else "diff"
    return out


def run(data: Path, n_clean: int, n_tamper: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    inv = pd.read_csv(data / "invoices.csv", dtype={"invoice_no": str, "buyer_tax_code": str})
    tp = pd.read_csv(data / "doc_tamper.csv", dtype=str)
    gt = pd.read_csv(data / "ground_truth.csv")
    ok = inv[(inv["amount_vnd"] > 0) & (~inv["retail"].astype(str).str.lower().eq("true"))]
    is_err = gt["is_error"].astype(str).str.lower().eq("true")
    clean_ids = gt[(~is_err) & gt["invoice_id"].isin(ok["invoice_id"])]["invoice_id"]
    clean_ids = rng.choice(clean_ids.to_numpy(), size=min(n_clean, len(clean_ids)), replace=False)
    tp = tp.sample(n=min(n_tamper, len(tp)), random_state=seed)
    items = [(i, None) for i in clean_ids] + [(r["invoice_id"], r.to_dict()) for _, r in tp.iterrows()]
    by_id = inv.set_index("invoice_id")
    cfg = load_config()
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for k, (iid, tamper) in enumerate(items):
            row = by_id.loc[iid]
            rec, truth = build_record(row, tamper, rng)
            pdf = Path(td) / f"d{k}.pdf"
            R.render_invoice_pdf(rec, pdf)
            base = R.rasterize_pdf(pdf)
            for level in LEVELS:
                img = R.augment(base, level, seed=seed * 1000 + k)
                try:
                    res = compare(extract(img, config=cfg), truth)
                except Exception:  # OCR lỗi ở một ảnh không làm hỏng cả lượt chạy
                    res = {f: "missing" for f in FIELDS}
                rows.append(dict(invoice_id=iid, level=level, tampered=tamper is not None,
                                 tamper_level=tamper["level"] if tamper else None,
                                 tamper_field=tamper["field"] if tamper else None, **res))
    df = pd.DataFrame(rows)
    out = {"n_clean_docs": int(len(clean_ids)), "n_tampered_docs": int(len(tp)), "by_noise": {}}
    for level in LEVELS:
        d = df[df["level"] == level]
        c, t = d[~d["tampered"]], d[d["tampered"]]
        flag_c = (c[list(FIELDS)] == "diff").any(axis=1)  # "missing" chuyển người xem, không tính là sửa
        flag_t = (t[list(FIELDS)] == "diff").any(axis=1)
        out["by_noise"][level] = dict(
            field_acc_clean={f: round(float((c[f] == "ok").mean()), 3) for f in FIELDS},
            field_missing_clean={f: round(float((c[f] == "missing").mean()), 3) for f in FIELDS},
            tamper_recall=round(float(flag_t.mean()), 3),
            tamper_recall_by_level={l: round(float(flag_t[t["tamper_level"] == l].mean()), 3)
                                    for l in ("L1", "L2", "L3")},
            false_alarm_clean=round(float(flag_c.mean()), 3),
            false_alarm_by_field={f: round(float((c[f] == "diff").mean()), 3) for f in FIELDS})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vietrevaudit_v3_S")
    ap.add_argument("--n-clean", type=int, default=150)
    ap.add_argument("--n-tamper", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="docs/paper/results/t1_docs.json")
    a = ap.parse_args(argv)
    res = run(Path(a.data), a.n_clean, a.n_tamper, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
