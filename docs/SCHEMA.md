# Schema dữ liệu chung — Revenue & Receivables Audit AI-Quantum

Tài liệu này là hợp đồng giữa các module. Đổi cột = đổi schema, phải cập nhật file này trước.
Tiền tệ: VNĐ, kiểu số nguyên (`amount_vnd`). Ngày: ISO `YYYY-MM-DD`. Khóa là chuỗi.

## Bảng nguồn (sinh bởi `revenue_audit/data/generator.py`)

| Bảng | Cột | Ghi chú |
|---|---|---|
| customers | customer_id, name, region | |
| sales_orders | order_id, customer_id, order_date, contract_id | |
| invoices | invoice_no (PK), customer_id, order_id, invoice_date, amount_vnd, tax_vnd, status | status: `issued` / `cancelled` |
| delivery_notes | delivery_id (PK), order_id, invoice_no (nullable), delivery_date (nullable), confirmed (bool), confirm_date (nullable) | delivery_date null = không có phiếu giao |
| ledger_entries | entry_id (PK), account (`511` / `131`), invoice_no, customer_id, posting_date, amount_vnd, description | |
| payments | payment_id (PK), customer_id, invoice_no, pay_date, amount_vnd | |

## Giao dịch đã ghép (sinh bởi `revenue_audit/matching/`)

| Bảng | Cột |
|---|---|
| transactions | txn_id (PK), invoice_no, delivery_id (nullable), entry_id (nullable), customer_id, invoice_date, delivery_date (nullable), posting_date (nullable), amount_vnd, match_confidence (0–1), match_method (`exact` / `fuzzy` / `none`), needs_review (bool) |

Một `txn_id` = một hóa đơn + phiếu giao (có thể không có) + bút toán tương ứng.

Quy tắc ghép (`revenue_audit/matching/entity_resolution.py`, không đọc ground truth):
- Phiếu giao nối exact theo `order_id`. `delivery_date` null thì `delivery_id` cũng null.
- Bút toán 511 nối exact theo `(invoice_no, customer_id, amount_vnd)`. Một ứng viên thì `match_confidence = 1.0`. Nhiều ứng viên (ghi trùng) thì chọn `entry_id` nhỏ nhất, `match_confidence = 0.5`.
- Không có ứng viên exact thì thử fuzzy (cùng khách, lệch tiền ≤ 1%, lệch ngày ≤ 7). Điểm = 0.5·độ gần tiền + 0.5·độ khớp số hóa đơn trong mô tả (rapidfuzz). Chấp nhận nếu điểm ≥ 0.8 và chỉ một ứng viên đạt ngưỡng.
- `needs_review = True` nếu `match_method != exact` hoặc `match_confidence < 1`.

Lưu ý: `invoices.invoice_no` không phải khóa duy nhất. Trùng số hóa đơn là tín hiệu REV-DUP-01 cần phát hiện.

## Ground truth (chỉ sinh cùng lúc inject lỗi, không đưa vào feature)

| Cột | Giá trị |
|---|---|
| txn_id | khóa nối với transactions |
| is_error | bool |
| error_code | `REV-CUT-01` / `REV-EXI-01` / `REV-DUP-01` / null |
| variant | `A` (train) / `B` (test) / null |
| assertion | ví dụ `Đúng kỳ; Phát sinh` |
| misstatement_vnd | số tiền sai lệch giả định |
| split | `train` / `val` / `test` / `yearend` |

Hợp lệ "khó" (is_error = false nhưng dễ bị nhầm): giao dịch cuối kỳ có giao hàng đúng kỳ, hóa đơn trả góp cùng số tiền nhưng khác ngày.

## Ứng viên chọn mẫu (sinh bởi `revenue_audit/sampling/`)

| Cột | Ghi chú |
|---|---|
| candidate_id | |
| txn_id | |
| customer_id | |
| month | `YYYY-MM` |
| risk_score | [0, 1], đầu ra của `scoring/risk.py` |
| amount_vnd | |
| error_code | chỉ dùng để chấm benchmark, không dùng để chọn mẫu |

Bài toán chọn mẫu: chọn K ứng viên, tối đa `m` mẫu mỗi khách hàng, mỗi tháng có ít nhất 1 mẫu nếu có ứng viên. Mục tiêu: max Σ risk_score × (1 nếu được chọn).

## Định dạng file

- Dữ liệu sinh ra: `data/bench/*.csv` (gitignore), kèm `data/bench/manifest.json` ghi seed và phiên bản generator.

## Dữ liệu thật (công ty C01 2025) — `revenue_audit/data/real_adapter.py`

Nguồn thô đặt ở `data/raw/real_2025/` (gitignore, không commit). Được phép dùng cho cuộc thi. Kết quả chuyển đổi ở `data/real/` (gitignore).

Ánh xạ:
- `invoices` ← bảng kê hóa đơn bán ra. `invoice_no` = số hóa đơn (không duy nhất vì các ký hiệu có thể trùng số). Cột tùy chọn `invoice_series` = ký hiệu (vd. `1C25TCT`). `customer_id` = tên người mua chuẩn hóa: Unicode NFC, chữ hoa, bỏ khoảng trắng thừa và ký tự lỗi U+FFFD, sửa "TNH" thành "TNHH". Bán lẻ: `BÁN LẺ`. Các cặp tên còn gần giống nhau được liệt kê để người xem xét quyết định (`customer_name_check.csv`), không tự gộp.
- `ledger_entries` ← sổ chi tiết TK **511 tổng hợp** (`account = "511"`), giữ dòng có Có khác 0 (kể cả Có âm là bút toán đảo). `invoice_no` lấy từ mô tả "theo hóa đơn N", null nếu không có. `customer_id` lấy từ mô tả.
- `payments` ← công nợ 131, dòng đối ứng tiền mặt (1111) hoặc ngân hàng (1121) có Có > 0.
- `sales_orders`, `delivery_notes`: tổng hợp 1-1 theo hóa đơn, `delivery_date` null. Dữ liệu thật **không có phiếu giao**, nên rule REV-EXI và REV-CUT không chạy được trên bộ này.

Quy tắc quan trọng:
- Sổ chi tiết ghi mỗi bán hàng **hai lần**: một dòng TK 511 và một dòng TK 5111/5113 cùng chứng từ, cùng số tiền. Chỉ giữ 511 tổng hợp. Tổng 511 tổng hợp = tổng 5111 + 5113 (đã kiểm tra).
- Hóa đơn số âm (773 dòng, ký hiệu 1C25MCT) và 0đ (37 dòng) được giữ, không ghép mờ.

Kết quả đối chiếu: `data/processed/real/reconciliation.csv`, sinh bởi `revenue_audit/data/reconcile.py`.
- Bảng ground truth tách file: `data/bench/ground_truth.csv`. Module phát hiện không được import file này.
