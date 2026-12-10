# VietRevAudit and the Revenue Audit AI-Quantum Pipeline

This repository accompanies the paper *VietRevAudit: A Multi-Source Benchmark and End-to-End Pipeline for AI-Assisted Revenue Audit, with Quantum Optimization of Audit Sampling* (Vu The Dien, Bui Nhat Quyet). LaTeX source: `docs/paper/ieee/`.

| Folder | Content |
|---|---|
| `vietrevaudit/` | Dataset generator, error injectors, fidelity audit, benchmark scripts (T1: `t1_docs.py`; T2: `benchmark.py`, `t3_extra.py`; T3: `t4_sampling.py`, `t4_random_bitstrings.py`) |
| `vietrevaudit/profiles/c01_fuel.json` | Noise-perturbed aggregate statistics of the real register (no records, names or tax codes) |
| `data/vietrevaudit_v3_S*` | Generated dataset, scale S, three generator seeds |
| `data/bench`, `data/bench_v2` | Development benchmark built on Microsoft's Wide World Importers sample database |
| `revenue_audit/` | End-to-end pipeline: OCR, matching, rules, risk scoring, sampling (greedy, CP-SAT, QAOA) |
| `docs/paper/results/` | Result files behind every number in the paper |

Scale M (366,021 invoices, about 260 MB) is not stored here; regenerate it with `python -m vietrevaudit.generate --scale M --seed 2026 --out data/vietrevaudit_v3_M` (scale S uses seeds 2026, 2027 and 2028). The real sales register used for calibration is confidential and is not included.

Licence: code under the MIT licence (`LICENSE`); generated data under CC BY 4.0 (`data/LICENSE-DATA.md`).

---

# Revenue & Receivables Audit AI-Quantum

Prototype hỗ trợ kiểm toán viên ở phần hành doanh thu và phải thu khách hàng: đọc chứng từ tiếng Việt (OCR), ghép chuỗi bằng chứng, phát hiện ba nhóm ngoại lệ (REV-CUT-01 sai kỳ, REV-EXI-01 thiếu bằng chứng giao hàng, REV-DUP-01 ghi trùng), chấm điểm rủi ro, rồi chọn mẫu kiểm toán bằng phương pháp cổ điển (Greedy, ILP) và QAOA mô phỏng. Hệ thống không kết luận sai phạm; quyết định cuối cùng thuộc về kiểm toán viên.

QAOA trong dự án là mô phỏng cổ điển trên CPU/GPU, không chạy trên phần cứng lượng tử.

Đội KTVAI · mã đội AQ2026-233 · AI–Quantum Challenge 2026.

## 1. Chạy thử nhanh

### Cách A: dùng bản đã triển khai

Bản triển khai dùng trong cuộc thi không công bố địa chỉ trong repo này; hãy dùng Cách B hoặc C.

### Cách B: Docker (khuyến nghị khi chạy trên máy của Ban Giám khảo)

Cần Docker có Compose. Từ thư mục gốc của gói:

```
docker compose up -d --build
```

Mở http://localhost:8501. Image đã gồm Python 3.11, Tesseract 5, `vie.traineddata` và phông chữ cho phần dựng chứng từ. Lần build đầu mất vài phút.

### Cách C: Python cục bộ

1. Cài Python 3.11 và Tesseract 5:
   - Windows: bộ cài Tesseract của UB Mannheim (https://github.com/UB-Mannheim/tesseract/wiki).
   - Ubuntu: `sudo apt install tesseract-ocr`.
2. Tạo môi trường và cài thư viện:

   ```
   python -m venv .venv
   .venv\Scripts\pip install -r requirements.txt        (Windows)
   .venv/bin/pip install -r requirements.txt            (Linux/macOS)
   ```

3. Cho Tesseract dùng mô hình tiếng Việt đi kèm gói: đặt biến môi trường `TESSDATA_PREFIX` trỏ tới thư mục `tessdata/` của gói (thư mục này có `vie.traineddata`), hoặc chép `vie.traineddata` vào `<môi trường Python>/tessdata/`.
4. Chạy ứng dụng:

   ```
   streamlit run app/streamlit_app.py
   ```

Trên Linux, phần dựng chứng từ cần phông Arial/Times/Tahoma; đặt `DOCAI_FONT_DIR` trỏ tới thư mục phông (Dockerfile ở cách B đã làm sẵn).

## 2. Dùng ứng dụng

Sáu trang, theo thứ tự công việc của kiểm toán viên:

1. **Dữ liệu**: mở một bộ có sẵn (`bench_v2` có lỗi cài sẵn, `wwi` là dữ liệu mẫu Microsoft) hoặc tải lên ba tệp CSV theo `docs/SCHEMA.md` (có thể thử bằng ba tệp `transactions.csv`, `delivery_notes.csv`, `ledger_entries.csv` trong `data/bench_v2/`).
2. **Bảng rủi ro**: điểm rủi ro, lý do và tín hiệu của từng giao dịch.
3. **Chuỗi bằng chứng**: hóa đơn, phiếu giao, bút toán của một giao dịch; thủ tục khuyến nghị; ghi đánh giá.
4. **Chứng từ (OCR)**: dựng chứng từ từ bộ dữ liệu đang mở, hoặc tải ảnh/PDF trong `sample_documents/`; hệ thống đọc, gắn cờ trường cần xác nhận và đối chiếu với sổ.
5. **Chọn mẫu**: tách khoản mục trọng yếu theo giấy làm việc A710 (tải lên hoặc nhập tay), so sánh Random / MUS / Top-value / Top-risk / Greedy / ILP / QAOA mô phỏng; xem kết quả benchmark QAOA và bài trọn luồng ML → chọn mẫu.
6. **Working paper**: xuất mẫu đã chọn và đánh giá ra Excel.

Thư mục dữ liệu mặc định là `data/`; đổi bằng biến môi trường `REVENUE_AUDIT_DATA`.

## 3. Kiểm thử

```
python -m pytest tests -q
```

Một số bài được bỏ qua có chủ đích khi thiếu dữ liệu không được phân phối (dữ liệu thật của doanh nghiệp, CSV thô của Wide World Importers) hoặc thiếu `torch` (chỉ cần cho bộ mô phỏng QAOA trên GPU).

## 4. Cấu trúc mã nguồn

| Thư mục | Nội dung |
|---|---|
| `revenue_audit/data` | Sinh RevenueAudit-Bench, chuyển dữ liệu thật và Wide World Importers sang lược đồ chung (`docs/SCHEMA.md`) |
| `revenue_audit/docai` | Dựng chứng từ tiếng Việt, OCR (Tesseract), trích trường, chấm điểm, hiệu chỉnh ngưỡng tin cậy |
| `revenue_audit/matching` | Ghép hóa đơn, phiếu giao, bút toán thành giao dịch (so khớp chính xác và so khớp mờ) |
| `revenue_audit/rules`, `scoring`, `ml` | Rule cho ba nhóm ngoại lệ, điểm rủi ro (logistic), đặc trưng và mô hình học máy |
| `revenue_audit/sampling` | Bài toán chọn mẫu, Random/MUS/Greedy/ILP, QUBO, QAOA mô phỏng (Qiskit Aer và bộ mô phỏng GPU) |
| `revenue_audit/app` | Hàm của ứng dụng: pipeline, bộ dữ liệu, mức trọng yếu, luồng chứng từ |
| `revenue_audit/benchmark` | Script chạy từng thí nghiệm |
| `app/streamlit_app.py` | Giao diện |
| `tests/` | Bộ kiểm thử |
| `deploy/minipc/` | Dockerfile, docker-compose và script đóng gói dùng khi triển khai bản công khai |
| `docs/` | Lược đồ dữ liệu và báo cáo kết quả từng thí nghiệm |

## 5. Kết quả thí nghiệm và lệnh tái lập

Mỗi tài liệu trong `docs/results/` ghi điều kiện đo, bảng số, giới hạn và lệnh tái lập. Các thí nghiệm dưới đây chạy được với dữ liệu mẫu kèm theo:

| Thí nghiệm | Lệnh | Tài liệu |
|---|---|---|
| Rule engine | `python -m revenue_audit.benchmark.rules_eval` | `data/processed/rules_eval_bench_v2.json` |
| Ghép chứng từ có nhiễu | `python -m revenue_audit.benchmark.matching_eval` | `docs/results/matching_ml_eval.md` |
| Học máy trên biến thể lỗi chưa thấy | `python -m revenue_audit.benchmark.ml_eval` | `docs/results/matching_ml_eval.md` |
| Hiệu chỉnh điểm rủi ro | `python -m revenue_audit.benchmark.calibrate_risk` | `data/processed/risk_calibration_bench_v2.json` |
| Chọn mẫu cổ điển cỡ lớn | `python -m revenue_audit.benchmark.sampling_bench --exp large --out <tệp.csv>` | `docs/results/phase5_qaoa_sampling.md` |
| QAOA mô phỏng (8–16 ứng viên) | `python -m revenue_audit.benchmark.sampling_bench --exp qaoa --n 8 12 16 --out <tệp.csv>` | `docs/results/phase5_qaoa_sampling.md` |
| Bài trọn luồng ML → chọn mẫu | `python -m revenue_audit.benchmark.e2e_tradeoff --out <tệp.csv>` | `docs/results/e2e_tradeoff.md` |
| Luồng chứng từ → OCR → đối chiếu sổ | `python -m revenue_audit.benchmark.docflow_eval --bench data/bench_v2` | `docs/results/docflow_real_data.md` |

Các thí nghiệm khác (OCR nhiều phông, so sánh Tesseract/PaddleOCR trên 500 ảnh, DocILE, Online Retail II) có lệnh trong tài liệu tương ứng: `ocr_bench_v2.md`, `ocr_bench_v3.md`, `ocr500_compare.md`, `docile_ocr_compare.md`, `ml_online_retail.md`.

## 6. Dữ liệu

Dữ liệu kèm theo gói nộp (trong `data/`) là dữ liệu tổng hợp và dữ liệu mẫu công khai:

- `bench`, `bench_v2`: RevenueAudit-Bench (4.000 giao dịch; bench_v2 dựng từ Wide World Importers, 300 lỗi cài sẵn có nhãn trong `ground_truth.csv`).
- `wwi`: Wide World Importers (Microsoft, giấy phép MIT) đã chuyển sang lược đồ chung.
- `processed/`: bảng giao dịch đã ghép và kết quả đo dùng trong ứng dụng.

Không kèm theo: dữ liệu thật của doanh nghiệp (bảo mật, chỉ xử lý cục bộ), DocILE và ảnh biên lai (điều khoản không cho phân phối lại), Online Retail II (tải từ UCI, CC BY 4.0).

## 7. Giới hạn chính

- Số đo phát hiện và chọn mẫu là trên dữ liệu có lỗi cài sẵn (7,5%, cao hơn thực tế); nhãn gán tự động lúc cài lỗi, chưa có chuyên gia độc lập xác nhận.
- OCR được đo kỹ trên chứng từ tự sinh; trên hóa đơn GTGT thật, bộ trích trường cần bổ sung nhãn.
- Dữ liệu thật hiện có không có phiếu giao hàng, nên rule thiếu bằng chứng giao hàng và sai kỳ chưa chạy được trên nó.
- QAOA chỉ mô phỏng tới 20 ứng viên (27 qubit); ở quy mô này ILP giải chính xác và nhanh hơn nhiều.
