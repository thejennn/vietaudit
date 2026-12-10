# PROJECT MASTER DOCUMENT

# Revenue & Receivables Audit AI-Quantum

## Hybrid AI Risk Scoring + QAOA Audit Sample Optimization

**Hệ thống AI phát hiện giao dịch bất thường và tối ưu lựa chọn mẫu kiểm toán phần hành doanh thu – phải thu khách hàng**

**Cuộc thi:** AI-Quantum Challenge 2026 — Học viện Tài chính
**Đội thi:** KTVAI (Mã đội: AQ2026-233)
**Phiên bản:** v6 — cập nhật 18/11/2026 (bổ sung kết quả OCR trên 500 ảnh, nguyên nhân PaddleOCR, thử trên hóa đơn thật, công thức QUBO; nền từ v5 ngày 13/11/2026) (cập nhật trạng thái dự án, dataset, benchmark và giới hạn theo prototype đã build và số đo thật; phần thiết kế giữ nguyên như v4 ngày 24/09/2026)

---

## Trạng thái dự án hiện tại (cập nhật 20/11/2026)

Prototype đã được build và từng khối đã có số đo. Trừ dòng "Dữ liệu thật", mọi số đo là trên dữ liệu tổng hợp (RevenueAudit-Bench v2) hoặc chứng từ tự sinh. Điều kiện đo, bảng số đầy đủ và giới hạn nằm trong thư mục `docs/results/`.

| Hạng mục | Trạng thái | Số đo chính | Nguồn |
|---|---|---|---|
| Pain point nghiệp vụ | Vững | | |
| Dataset RevenueAudit-Bench v2 | Đã sinh, nhãn gán lúc cài lỗi | 4.000 giao dịch, 300 lỗi theo taxonomy; biến thể A để train, biến thể B để test | `data/bench_v2/manifest.json` |
| Rule Engine cho 3 lỗi | Đã build, đã đo | Bắt 300/300 lỗi cài sẵn, kể cả 150 lỗi thuộc biến thể chưa có trong train (120 ở tập test, 30 ở tập cuối năm); 1,5% giao dịch sạch bị gắn cờ | `data/processed/rules_eval_bench_v2.json` |
| Risk Scoring | Đã build, trọng số học trên train | Tập test: AUC 0,997; 96 trong 100 giao dịch điểm cao nhất là lỗi thật | `data/processed/risk_calibration_bench_v2.json` |
| Entity Resolution | Đã build, đã đo với sổ cái bị làm nhiễu | F1 98,5% / 95,4% / 90,4% khi 5% / 15% / 30% bút toán bị nhiễu; không liên kết sai nào được tự chấp nhận | `docs/results/matching_ml_eval.md` |
| Machine Learning | Đã đo | RevenueAudit-Bench v2: LightGBM đạt F1 0,95 trên biến thể lỗi đã thấy, nhưng chỉ bắt 46% lỗi của biến thể chưa thấy; rule bắt 100%. Online Retail II (dữ liệu thật, nhãn thay thế là hóa đơn hủy, chia theo thời gian, không đo lỗi kiểm toán): bộ đặc trưng sạch LightGBM AP 0,082 so với ngẫu nhiên 0,017, P@1000 0,256. Số AUROC 0,95 của bộ đầy đủ bị loại vì rò nhãn | `docs/results/matching_ml_eval.md`; `docs/results/ml_online_retail.md` |
| OCR + trích trường | Đã build, đã đo trên chứng từ tiếng Việt tự sinh | Bộ test nhiều phông (180 chứng từ, 3 phông, 5 mức nhiễu, 4.050 trường): F1 99,3%, 40 trường sai, 1 trường sai lọt cờ, 37,2% chứng từ có trường cần xem lại. Bộ xác nhận chấm một lần (48 chứng từ, 4 phông): F1 99,4%, không trường sai nào lọt cờ. Làm mờ ảnh giảm mạnh lỗi đọc sai năm ở Arial nhưng làm Times New Roman sai nhiều hơn. Trên 500 ảnh (100 chứng từ × 5 mức nhiễu, 2.450 trường), cả hai engine cùng tiền xử lý w3100b2.0: Tesseract (vie) F1 0,941, không có trường sai nào lọt cờ; PaddleOCR (PP-OCRv5, GPU) F1 0,061. Trên ảnh gốc: Tesseract F1 0,860, PaddleOCR F1 0,391 (0,423 khi ghép dòng theo tọa độ). Nguyên nhân PaddleOCR là nhận dạng sai dấu và nguyên âm tiếng Việt (không chứng từ nào còn nguyên nhãn "Cộng tiền hàng", "Tổng cộng thanh toán", "Thuế GTGT"), nên bộ trích theo nhãn bỏ sót số tiền dù số có trong OCR (872/874 trường tiền hàng và thuế sai). Sản phẩm giữ Tesseract | `docs/results/ocr_bench_v3.md`; `docs/results/docai_paddle_ocr.md` |
| OCR nối vào luồng kiểm toán | Đã build, đã đo | 360 ảnh chứng từ dựng từ dữ liệu: 0/93 ảnh bị sửa có kiểm soát được báo khớp; 181/267 ảnh khớp sổ được đối chiếu tự động đúng, 84 chuyển người xem, 2 báo động giả | `docs/results/docflow_real_data.md` |
| Chọn mẫu: cổ điển và QAOA mô phỏng | Đã đo ở 8, 12, 16, 20 ứng viên | QAOA thỏa ràng buộc 10/10, 10/10, 9/10, 7/9 bài; gap trung bình so với ILP 0,0% / 0,6% / 6,0% / 17,5%; Greedy bằng ILP | `docs/results/phase5_qaoa_sampling.md` |
| Trọn luồng ML → chọn mẫu (điểm đánh đổi ML với QAOA) | Đã đo (20/11/2026) | 713 giao dịch chưa thấy, 7 cách chấm × 6 cách chọn, 5 seed. Đổi cách chấm điểm ML: tỉ lệ lỗi thật trong mẫu chênh 8–19 điểm %; đổi bộ tối ưu: 0–2,7 điểm %. Top-K thuần ML vi phạm ràng buộc (0–3% hợp lệ ở 50–200 ứng viên). QAOA bắt lỗi bằng ILP ở 19/21 ô, chậm hơn 216–1.591 lần ở 8–16 ứng viên. Chưa có điểm hòa vốn cho QAOA ở quy mô đã đo | `docs/results/e2e_tradeoff.md` |
| Ứng dụng tương tác | Đã build (Streamlit, 6 trang), có test tự động | | `app/streamlit_app.py` |
| Dữ liệu thật (một doanh nghiệp, năm 2025) | Pipeline chạy được; không có nhãn nên không có số đo độ đúng | 5.367 hóa đơn; không có phiếu giao hàng nên hai nhóm rule không áp dụng; 231 giao dịch mức rủi ro cao, đều do một quy tắc trùng và nhiều khả năng phần lớn là dương tính giả; theo giấy làm việc A710, 179 giao dịch từ mức trọng yếu thực hiện trở lên chiếm 84,2% doanh số | `docs/results/docflow_real_data.md` |
| OCR trên DocILE | Đã đo trên 100 tài liệu val (3.022 trường) | Trường đọc đúng đủ token: Tesseract (vie) 73,4%, Tesseract (eng) 83,7%, PaddleOCR 95,6%. Thước đo gián tiếp; không đổi cấu hình sản phẩm (giữ Tesseract vie, đã hiệu chỉnh cho bộ tổng hợp) | `docs/results/docile_ocr_compare.md` |
| Khả năng mở rộng quy mô lớn | Định hướng nghiên cứu dài hạn | | |

---

# 1. Tổng quan dự án

### 1.1. Bài toán đặt ra

Trong kiểm toán báo cáo tài chính, **doanh thu và phải thu khách hàng** là một trong những phần hành có mức độ rủi ro cao do:

* ảnh hưởng trực tiếp đến doanh thu, lợi nhuận, tài sản và nghĩa vụ thuế;
* có số lượng giao dịch lớn;
* bằng chứng kiểm toán nằm phân tán ở nhiều loại tài liệu khác nhau.

Một giao dịch doanh thu hoàn chỉnh thường không nằm trong một chứng từ duy nhất mà cần ghép từ:

```
Hợp đồng → Đơn hàng → Phiếu xuất kho → Biên bản giao nhận →
Hóa đơn → Ghi nhận doanh thu → Công nợ phải thu → Thanh toán
```

Hiện nay kiểm toán viên thường phải đọc chứng từ thủ công, đối chiếu giữa nhiều file, và chỉ lựa chọn một phần giao dịch để kiểm tra chi tiết do giới hạn về thời gian, nhân lực và khối lượng dữ liệu. Điều này dẫn tới nguy cơ bỏ sót giao dịch sai kỳ, bỏ sót doanh thu không có bằng chứng giao hàng, bỏ sót giao dịch ghi nhận trùng, và mẫu kiểm toán chưa tối ưu.

### 1.2. Vì sao chọn Doanh thu – Phải thu khách hàng?

* **Trọng yếu trên BCTC:** ảnh hưởng trực tiếp đến doanh thu thuần, tài sản, lợi nhuận và nghĩa vụ thuế.
* **Khối lượng giao dịch lớn:** phù hợp để chứng minh giá trị của việc sàng lọc toàn bộ quần thể thay vì lấy mẫu một phần.
* **Chuỗi chứng từ tự nhiên, rõ ràng:** Hợp đồng → Giao hàng → Hóa đơn → Phải thu — phù hợp nhất để xây dựng và trình diễn evidence chain end-to-end.
* **Cơ sở dẫn liệu (assertion) rõ ràng:** occurrence, cut-off, accuracy, valuation — dễ ánh xạ từ cảnh báo rủi ro sang thủ tục kiểm toán cụ thể.

---

# 2. Mục tiêu dự án

### Mục tiêu 1 — Tự động hóa quá trình đọc và xử lý chứng từ

Hệ thống nhận file PDF, ảnh scan, Excel/CSV, sau đó thực hiện OCR, trích xuất thông tin và chuẩn hóa dữ liệu.

### Mục tiêu 2 — Xây dựng chuỗi bằng chứng kiểm toán

Hệ thống tạo **Transaction Evidence Chain** thay vì nhìn từng file riêng lẻ:

```
Invoice INV001 → Delivery Note DN001 → Customer ABC →
Revenue Entry → Receivable Balance
```

Mục tiêu: giúp kiểm toán viên biết giao dịch có đủ bằng chứng không, bằng chứng nào đang thiếu, sai lệch nằm ở đâu.

### Mục tiêu 3 — Hỗ trợ nhận diện mẫu hành vi bất thường

Hệ thống **không kết luận gian lận** và không "chấm dứt điểm" một giao dịch là sai phạm. Nó chỉ hỗ trợ nhận diện mẫu hành vi có dấu hiệu rủi ro để kiểm toán viên kiểm tra sâu hơn.

Ba lỗi MVP:

| Mã | Ngoại lệ |
|---|---|
| REV-CUT-01 | Sai kỳ ghi nhận doanh thu |
| REV-EXI-01 | Thiếu bằng chứng giao hàng |
| REV-DUP-01 | Ghi nhận trùng |

### Mục tiêu 4 — Tối ưu lựa chọn mẫu kiểm toán

Sau khi phát hiện rủi ro, hệ thống tạo tập **Candidate Transactions**, sau đó lựa chọn mẫu dựa trên mục tiêu kiểm toán, mức trọng yếu, đánh giá rủi ro và yêu cầu bao phủ.

Không phải "AI tự chọn mẫu", mà là: **kiểm toán viên đặt tiêu chí, thuật toán tìm tổ hợp phù hợp nhất.**

---

# 3. Người dùng hệ thống

**Người dùng chính:** Kiểm toán viên độc lập thực hiện kiểm toán báo cáo tài chính, đặc biệt trong các thủ tục đánh giá rủi ro, phân tích giao dịch và lựa chọn mẫu kiểm toán theo **ISA 315** và **ISA 530**.

Workflow:

```
Kiểm toán viên → Upload dữ liệu doanh nghiệp → AI phân tích →
Nhận danh sách giao dịch rủi ro → Review bằng chứng → Ra quyết định kiểm toán
```

AI không thay thế kiểm toán viên. AI chỉ giảm thao tác thủ công, tăng độ bao phủ và hỗ trợ xét đoán nghề nghiệp: **"Không xem cảnh báo AI là kết luận kiểm toán; quyết định cuối cùng thuộc về kiểm toán viên."**

---

# 4. Kiến trúc hệ thống

```
INPUT: PDF, Ảnh, Excel, CSV
        ↓
OCR + Document AI  →  OCR Confidence Evaluation  →  Validation Rules  →  Human Correction Feedback
        ↓
Normalization
        ↓
Evidence Chain
        ↓
Rule Engine  +  Machine Learning
        ↓
Risk Scoring
        ↓
Candidate Transactions
        ↓
  ┌─────────────────────────────┐
  │  Classical Optimization:    │
  │  Random / Top-risk / Greedy │
  │  / ILP                      │
  │                              │
  │  QAOA-based Optimization    │
  │  (mô phỏng cổ điển):        │
  │  QUBO → QAOA (Qiskit)       │
  └─────────────────────────────┘
        ↓
Audit Sample Recommendation + Recommended Audit Procedure
        ↓
Auditor Review
```

---

# 5. Công nghệ sử dụng

### 5.1. OCR + Document AI

Vai trò: đọc hóa đơn, phiếu giao hàng, PDF scan. Trích xuất số hóa đơn, ngày, khách hàng, số tiền, dòng hàng.

Hệ thống **không giả định OCR luôn chính xác**. Pipeline xử lý độ tin cậy:

```
Document Input → OCR Extraction → OCR Confidence Evaluation →
Validation Rules → Human Correction Feedback → Normalized Data
```

Độ tin cậy trích xuất (confidence score) được dùng như một tín hiệu kiểm soát chất lượng dữ liệu đầu vào — trường hợp confidence thấp sẽ được gắn cờ để kiểm toán viên xác nhận thủ công thay vì đưa thẳng vào Risk Scoring.

### 5.2. Entity Resolution + Evidence Chain

Giải quyết vấn đề một giao dịch có nhiều chứng từ (Invoice, Delivery Note, Customer, Ledger Entry), ghép thành một transaction bằng exact matching, fuzzy matching và business rules.

Kết quả matching được đánh giá bằng confidence score; các trường hợp confidence thấp được đưa vào bước review trước khi tạo Evidence Chain, đồng bộ với cơ chế xử lý độ tin cậy OCR ở Mục 5.1 — hệ thống không giả định fuzzy matching luôn ghép đúng chứng từ.

### 5.3. Rule Engine

Phát hiện lỗi có quy tắc xác định. Ví dụ: sai kỳ (Invoice 31/12, Delivery 03/01 → cảnh báo); thiếu giao hàng (có Invoice nhưng không có Delivery Note → cảnh báo); trùng (hai invoice cùng khách hàng, cùng số tiền, cùng ngày → cảnh báo).

### 5.4. Machine Learning

Mục đích: hỗ trợ nhận diện các bất thường khó viết rule (không phải "kết luận sai phạm"). Model dự kiến: Isolation Forest, LightGBM/XGBoost.

### 5.5. Risk Scoring Framework

Thay vì cam kết một công thức cộng tuyến tính cố định, Risk Score được định nghĩa là **tổ hợp có trọng số của các tín hiệu đã chuẩn hóa**:

```
Risk Score = Weighted combination of normalized signals:
  - Rule violation score
  - Materiality indicator
  - Evidence completeness score
  - Anomaly score
  - Timing risk indicator
```

Các nhóm tín hiệu chính (liệt kê không hàm ý thứ tự ưu tiên cố định — trọng số tương đối giữa các nhóm sẽ do dữ liệu validation quyết định, không đặt cứng từ đầu):

* Rule violation
* Materiality indicator
* Evidence completeness
* Anomaly signal
* Timing indicator

Các tín hiệu được chuẩn hóa về cùng thang điểm trước khi tổng hợp. **Trọng số cụ thể sẽ được hiệu chỉnh trên tập dữ liệu validation sau khi có dữ liệu thử nghiệm thực tế**, không được xác định cố định từ đầu — mục đích là giữ mô hình giải thích được (explainable), phù hợp yêu cầu minh bạch trong kiểm toán, thay vì trở thành một hộp đen.

Output ví dụ:

```
Transaction ID
Risk: 92/100
Reason:
- Missing delivery evidence
- Year-end transaction
- High amount
Recommended Audit Procedure:
- Kiểm tra Delivery Note và ngày chuyển giao quyền kiểm soát
```

---

# 6. Quantum Computing trong dự án

### 6.1. Vai trò của Quantum trong hệ thống

**Quantum KHÔNG:** đọc chứng từ; phát hiện gian lận; thay thế AI hoặc kiểm toán viên.

**Quantum làm:** giải bài toán tối ưu tổ hợp ở bước chọn mẫu kiểm toán — trong tập ứng viên rủi ro cao, chọn ra tổ hợp giao dịch tốt nhất dưới nhiều ràng buộc (bao phủ khách hàng, bao phủ theo tháng, ưu tiên rủi ro, giới hạn số mẫu/thời gian).

Bài toán được chuyển thành **QUBO** (Quadratic Unconstrained Binary Optimization), sau đó giải thử nghiệm bằng **QAOA** (Quantum Approximate Optimization Algorithm — Farhi, Goldstone & Gutmann, 2014).

**Công thức (theo `revenue_audit/sampling/problem.py` và `qubo.py`):** với n ứng viên, biến nhị phân x_i ∈ {0,1} (1 = chọn làm mẫu). Mục tiêu: tối đa Σ r_i·x_i, với r_i là risk score của ứng viên i. Ràng buộc: (1) Σ x_i = K; (2) với khách hàng c có hơn m ứng viên, Σ_{i∈c} x_i ≤ m; (3) khi bật ràng buộc tháng, với mỗi tháng t, Σ_{i∈t} x_i ≥ 1 (đẳng thức nếu tháng chỉ có một ứng viên). Mỗi ràng buộc được đổi thành số hạng phạt P·(vế trái − vế phải)², bất đẳng thức dùng biến slack nhị phân; P = 2,0 vì mỗi ứng viên thêm vào chỉ tăng tối đa 1 đơn vị rủi ro. Hàm năng lượng H = −Σ r_i·x_i + P·Σ(ràng buộc)², được biểu diễn Ising (x_i = (1 − Z_i)/2) để QAOA giải. Đây là ánh xạ bài toán, chưa phải lợi thế lượng tử; kết quả đo trên mục 7.

### 6.2. Công cụ và cách triển khai

QAOA được triển khai dưới dạng **mô phỏng cổ điển** bằng framework **Qiskit (IBM)** và một bộ mô phỏng statevector trên GPU do nhóm viết cho bài toán 25–27 qubit (đã đối chiếu với Qiskit Aer ở bài nhỏ).

* QAOA chạy trên máy tính cổ điển qua mô phỏng mạch lượng tử, **không dùng phần cứng lượng tử thật (QPU)** trong phạm vi cuộc thi.
* Mọi số liệu "thời gian chạy" của QAOA phản ánh chi phí mô phỏng trên CPU/GPU thông thường, không phản ánh tốc độ trên phần cứng lượng tử thật.
* Ràng buộc nghiệp vụ được chuyển thành số hạng phạt (penalty terms) khi ánh xạ sang QUBO. Hệ số phạt đã đo ở hai mức (1.0 và 2.0) và cho tỉ lệ nghiệm hợp lệ như nhau; dải rộng hơn chưa khảo sát.
* Do chi phí mô phỏng tăng theo cấp số mũ với số biến nhị phân, QAOA chỉ thử nghiệm trên bài toán con quy mô nhỏ: 8-20 ứng viên.

Khi trình bày, nhóm gọi phần này là **"QAOA-based optimization experiment (mô phỏng cổ điển)"**, không gọi là "Quantum optimization" (dễ gây hiểu lầm đã chạy trên phần cứng thật) và cũng không dùng từ "quantum-inspired" — đây là tên gọi cho một nhóm thuật toán cổ điển khác (không mô phỏng mạch lượng tử), dùng sai thuật ngữ này trước chuyên gia Quantum sẽ bị bắt lỗi ngược.

### 6.3. Mục tiêu nghiên cứu

> Nghiên cứu khả năng ánh xạ và áp dụng QAOA cho bài toán tối ưu lựa chọn mẫu kiểm toán dưới nhiều ràng buộc nghiệp vụ, và đánh giá **trade-off** so với phương pháp cổ điển — không nhằm chứng minh QAOA "tốt hơn" ILP/Greedy ở quy mô thử nghiệm hiện tại.

Nhóm không tuyên bố "quantum advantage" khi chưa có bằng chứng thực nghiệm. Ở MVP, trọng tâm là đánh giá khả năng ánh xạ bài toán và đo khoảng cách chất lượng nghiệm; giá trị dài hạn của hướng quantum nằm ở các bài toán quy mô lớn hơn, nhiều ràng buộc hơn, không gian tìm kiếm lớn hơn — nơi phương pháp cổ điển bắt đầu kém khả thi.

---

# 7. Benchmark

### 7.1. Khung so sánh 2 lớp

| Lớp | Baseline | Câu hỏi trả lời |
|---|---|---|
| **Lớp 1 — Benchmark nghiệp vụ** | Random sampling; Statistical/Monetary Unit Sampling (MUS) theo ISA 530; chọn mẫu theo giá trị lớn (top-value) | Hệ thống có tốt hơn cách kiểm toán truyền thống không? |
| **Lớp 2 — Benchmark thuật toán** | Greedy (xấp xỉ nhanh); ILP (exact solver — nghiệm tham chiếu tối ưu); QAOA/Qiskit (mô phỏng) | Các thuật toán tối ưu đánh đổi với nhau thế nào? |

MUS không phải một baseline thuật toán — nó thuộc Lớp 1, dùng để đánh giá giá trị ứng dụng thực tiễn, tách biệt khỏi Lớp 2 vốn dùng để đo trade-off kỹ thuật.

### 7.2. Chỉ số đánh giá (metrics)

* **Optimality gap (%):** khoảng cách giữa QAOA/Greedy so với nghiệm tối ưu ILP.
* **Coverage:** số khách hàng/tháng được bao phủ, so với Lớp 1.
* **Constraint violation rate:** tỷ lệ vi phạm ràng buộc do ánh xạ QUBO bằng penalty.
* **Runtime:** thời gian mô phỏng (không phải tốc độ phần cứng lượng tử thật).
* **Độ ổn định:** chạy lặp lại nhiều lần do QAOA có tính ngẫu nhiên, báo cáo trung bình và độ lệch chuẩn.
* **Xu hướng theo quy mô:** đo lại khi tăng dần số ứng viên (8 → 12 → 16 → 20).

### 7.3. Giả thuyết nghiên cứu và kết quả kỳ vọng

**Giả thuyết:** ở quy mô nhỏ (8-20 ứng viên), ILP nhiều khả năng vẫn tối ưu nhất về cả tốc độ và chất lượng nghiệm, vì đây là bài toán giải được chính xác.

**Kết quả đo (12/11/2026, mô phỏng):** ở 8–20 ứng viên, ILP cho nghiệm tối ưu của mọi bài và Greedy bằng ILP. QAOA mô phỏng bằng ILP ở 8 ứng viên, lệch trung bình 0,6% ở 12, 6,0% ở 16 và 17,5% ở 20 ứng viên, và không thỏa ràng buộc ở 1/10 bài (n=16) và 2/9 bài (n=20).

**Kết quả trọn luồng (20/11/2026, mô phỏng):** nhóm đo cả hai bước trên cùng một luồng: ML chấm điểm rủi ro, lấy danh sách ngắn, rồi chọn mẫu dưới ràng buộc. Chất lượng mẫu do bước ML quyết định: đổi cách chấm điểm làm tỉ lệ lỗi thật trong mẫu chênh 8–19 điểm %, đổi bộ tối ưu chỉ chênh 0–2,7 điểm %. Bộ tối ưu vẫn cần để mẫu thỏa ràng buộc kiểm toán; Greedy và ILP luôn hợp lệ. QAOA bắt lỗi bằng ILP ở 19/21 ô so sánh, thỏa ràng buộc 94–100%, nhưng chậm hơn ILP 216–1.591 lần ở 8–16 ứng viên. Ở quy mô đã đo, QAOA chưa có điểm hòa vốn. Nó chỉ đáng xem xét lại khi bài toán đủ lớn để ILP không còn giải tối ưu kịp, và khi chạy trên phần cứng có thời gian không tăng theo hàm mũ như mô phỏng. Chi tiết: `docs/results/e2e_tradeoff.md`.

**Kết quả kỳ vọng ban đầu (giữ lại để đối chiếu):** giá trị của QAOA không nằm ở việc thắng ILP ngay ở quy mô này, mà ở việc đo khoảng cách hiện tại, khảo sát xu hướng đánh đổi khi mở rộng quy mô, và tạo tiền đề đánh giá tiềm năng khi phần cứng lượng tử trưởng thành hơn.

---

# 8. Dataset

### 8.1. Microsoft Wide World Importers

Vai trò: Transaction core — customer, invoice, order, payment, receivable.

### 8.2. DocILE

Vai trò: Benchmark Document AI, dùng cho OCR extraction. Không dùng để train kết luận kiểm toán. Đã đo trên 100 tài liệu val (128 trang, 3.022 trường có nội dung) bằng thước đo gián tiếp (trường được tính đọc đúng nếu mọi token của giá trị xuất hiện trong văn bản OCR): PaddleOCR 95,6%, Tesseract tiếng Anh 83,7%, Tesseract tiếng Việt 73,4%. Kết quả này chủ yếu là tiếng Anh và không đổi cấu hình sản phẩm; số đo OCR trên chứng từ tiếng Việt tự sinh vẫn là căn cứ chọn Tesseract tiếng Việt. Chi tiết: `docs/results/docile_ocr_compare.md`.

### 8.3. RevenueAudit-Bench (tự xây)

**Trạng thái hiện tại (13/11/2026):** phiên bản v2 đã sinh xong: 4.000 giao dịch dựng từ Wide World Importers, 300 lỗi cài sẵn (120 sai kỳ, 100 trùng, 80 thiếu bằng chứng giao hàng), nhãn gán tự động lúc cài lỗi.

**Phương pháp injection lỗi có cấu trúc** (thay vì tạo lỗi ngẫu nhiên, để tránh mô hình học thuộc):

| Mã lỗi | Các biến thể injection |
|---|---|
| REV-CUT-01 | Invoice cuối kỳ nhưng delivery sau kỳ; revenue entry trước ngày chuyển giao; mismatch giữa invoice date và delivery date |
| REV-DUP-01 | Duplicate invoice number; cùng khách hàng + số tiền + ngày; duplicate ledger entry |
| REV-EXI-01 | Invoice không có delivery note; delivery note thiếu xác nhận |

**Chiến lược train/test:** huấn luyện trên một tập biến thể (pattern A), kiểm thử trên biến thể chưa từng thấy (pattern B) — nhằm tránh mô hình chỉ học thuộc cách sinh lỗi tổng hợp thay vì học đặc trưng thực sự của ngoại lệ.

**Xác định ground truth:** ground truth được gán tại thời điểm tạo lỗi tổng hợp, dựa trên quy tắc injection đã biết trước, và được đối chiếu lại theo tiêu chí nghiệp vụ kiểm toán (assertion bị ảnh hưởng, mức trọng yếu giả định) — không dựa trên xác nhận của chuyên gia kiểm toán độc lập bên ngoài nhóm.

---

# 9. Output hệ thống

### 1. Risk Dashboard

```
Transaction 001
Risk Score: 95
Issue: REV-CUT-01
Evidence: Invoice, Delivery note
Affected assertion: Occurrence, Cut-off
Recommended Audit Procedure: Kiểm tra Delivery Note và ngày chuyển giao quyền kiểm soát
```

### 2. Danh sách giao dịch ưu tiên

Ví dụ: Top 20 giao dịch cần kiểm tra.

### 3. Audit Evidence

Chứng từ liên quan, lý do cảnh báo, model version, rule version.

### 4. Mẫu kiểm toán tối ưu

So sánh Random / Greedy / ILP / QAOA — kèm coverage, optimality gap và runtime tương ứng (Mục 7).

---

# 10. Điểm khác biệt của dự án

**Điểm mới 1:** End-to-end: Document AI + Evidence Chain + Risk Scoring + Audit Sampling, không tách rời từng phần.

**Điểm mới 2:** RevenueAudit-Bench — bộ dữ liệu tự xây với taxonomy lỗi có cấu trúc, cho phép benchmark định lượng và kiểm thử trên pattern chưa thấy.

**Điểm mới 3:** Đưa bài toán chọn mẫu kiểm toán vào QUBO/QAOA, benchmark theo khung 2 lớp (nghiệp vụ + thuật toán) một cách minh bạch, không tuyên bố quantum advantage.

---

# 11. Phạm vi MVP và tình trạng từng phase

**Phạm vi MVP** tập trung vào ba chức năng chính: (1) phát hiện ba nhóm ngoại lệ REV-CUT-01, REV-EXI-01, REV-DUP-01; (2) xây dựng risk scoring; (3) tối ưu lựa chọn mẫu kiểm toán. Các chức năng mở rộng như OCR doanh nghiệp đầy đủ, tích hợp ERP thực tế, kiểm toán liên tục và LLM/RAG được xem là hướng phát triển dài hạn, **không nằm trong phạm vi MVP.**

**Phase 1 (xong):** Upload invoice, delivery note, ledger.

**Phase 2 (xong, đo trên chứng từ tự sinh):** OCR + confidence evaluation — extract invoice number, date, amount, customer.

**Phase 3 (xong):** Build rule — 3 lỗi: CUT-OFF, Missing Evidence, Duplicate.

**Phase 4 (xong):** Risk dashboard, nằm trong ứng dụng tương tác.

**Phase 5 (xong):** Benchmark theo khung 2 lớp (Mục 7.1): Lớp 1 (random/statistical sampling) và Lớp 2 (Greedy vs ILP vs QAOA/Qiskit). Đo optimality gap, coverage, runtime và độ ổn định qua nhiều lần chạy.

---

# 12. Assumptions & Limitations

### Assumptions

* Chứng từ đầu vào có cấu trúc tối thiểu (invoice, delivery note ở định dạng có thể OCR được).
* Có dữ liệu sổ kế toán liên quan để đối chiếu.
* Có thể xác định transaction ID hoặc thực hiện entity matching giữa các chứng từ.

### Limitations

* OCR phụ thuộc chất lượng bản scan; sai số trích xuất có thể lan sang Risk Scoring nếu không qua bước xác nhận.
* RevenueAudit-Bench v2 là dữ liệu bán tổng hợp, nhãn gán tự động lúc cài lỗi và chưa có chuyên gia độc lập xác nhận; dataset chưa đại diện cho toàn bộ ngành. Mọi lỗi trong đó thuộc ba định nghĩa của rule, nên chưa đo được giá trị riêng của ML với bất thường nằm ngoài rule.
* OCR mới đo trên ảnh dựng từ PDF tự sinh với ba bố cục mà bộ trích trường đã biết; chưa đo trên ảnh scan hóa đơn thật. PaddleOCR thua Tesseract trên bộ 500 ảnh tự sinh (F1 0,423 so với 0,860 trên ảnh gốc, kể cả khi ghép dòng theo tọa độ); nguyên nhân chính là nhận dạng sai dấu tiếng Việt, không phải ghép dòng. Đã thử 2 hóa đơn GTGT thật (PDF số hóa, 5 trang, không phải ảnh scan): bộ trích hiện chưa lấy được tiền hàng, tiền thuế và tên người mua vì nhãn trong code theo mẫu tự sinh; cần bổ sung nhãn và kiểm tra lại trước khi dùng cho dữ liệu thật. DocILE (100 tài liệu val) mới đo bằng thước đo token gián tiếp, chưa có bộ kiểm trích trường đầy đủ. Online Retail II không có nhãn lỗi kiểm toán: chỉ đo được nhãn thay thế (hóa đơn hủy) và chưa kiểm chứng hết rò nhãn.
* Dữ liệu thật hiện có không có phiếu giao hàng và không có nhãn: rule thiếu bằng chứng giao hàng và sai kỳ không chạy được trên nó, và không tính được precision / recall.
* Hệ số phạt (penalty coefficient) trong QUBO mới đo ở hai mức (1.0 và 2.0).
* QAOA chỉ được đánh giá trên mô hình mô phỏng cổ điển, không phản ánh hiệu năng trên phần cứng lượng tử thật.
* Hệ thống không thay thế xét đoán nghề nghiệp của kiểm toán viên; mọi kết luận cuối cùng do kiểm toán viên quyết định.

---

# 13. Câu chuyện pitch 1 phút

> Revenue & Receivables Audit AI–Quantum là hệ thống hỗ trợ kiểm toán viên độc lập kiểm tra phần hành doanh thu và phải thu khách hàng. Thay vì kiểm tra thủ công từng chứng từ rời rạc, hệ thống sử dụng Document AI để đọc tài liệu, xây dựng chuỗi bằng chứng, kết hợp Rule Engine và Machine Learning để hỗ trợ nhận diện giao dịch bất thường và chấm điểm rủi ro. Sau đó, bài toán lựa chọn mẫu kiểm toán được thử nghiệm bằng các phương pháp tối ưu cổ điển (Greedy, ILP) và QAOA mô phỏng trên Qiskit, nhằm đánh giá sự đánh đổi giữa hai hướng tiếp cận thay vì khẳng định phương pháp nào vượt trội tuyệt đối. Đo trên trọn luồng, chất lượng mẫu do bước ML quyết định; QAOA mô phỏng cho nghiệm gần tối ưu nhưng chưa có điểm hòa vốn so với ILP ở quy mô đã thử. Hệ thống không thay thế kiểm toán viên mà cung cấp bằng chứng, giải thích và hỗ trợ ra quyết định minh bạch.

---

# Phụ lục: Bộ câu hỏi phản biện và câu trả lời chuẩn bị

**1. "Penalty coefficient trong QUBO chọn thế nào?"**
> Nhóm đã đo hai mức 1.0 và 2.0: tỉ lệ nghiệm hợp lệ như nhau (38/40 bài). Dải rộng hơn chưa khảo sát, nên nhóm chưa khẳng định vùng giá trị tốt nhất.

**2. "9-10 tuần có làm nổi toàn bộ hệ thống không?"**
> Không làm toàn bộ. MVP chỉ tập trung vào 3 rule ngoại lệ, risk scoring và tối ưu chọn mẫu quy mô nhỏ; không làm OCR doanh nghiệp đầy đủ, tích hợp ERP thực tế hay LLM/RAG — các phần này là hướng phát triển dài hạn sau cuộc thi.

**3. "Nếu OCR đọc sai thì sao?"**
> Hệ thống không giả định OCR luôn đúng. Mỗi trường trích xuất có confidence score; trường hợp confidence thấp được gắn cờ để kiểm toán viên xác nhận thủ công trước khi đưa vào Risk Scoring, thay vì tự động tin tưởng toàn bộ output OCR.

**4. "Controlled anomaly injection có bị học tủ (overfit) không?"**
> Lỗi được tạo theo taxonomy có cấu trúc (nhiều biến thể cho mỗi mã lỗi, xem Mục 8.3), huấn luyện trên một tập biến thể và kiểm thử trên biến thể chưa từng thấy, để tránh mô hình chỉ học thuộc cách sinh dữ liệu tổng hợp.

**5. "Nếu ILP luôn thắng QAOA thì Quantum có giá trị gì?"**
> Ở quy mô MVP, mục tiêu không phải để QAOA thắng ILP, mà để đánh giá khả năng ánh xạ bài toán chọn mẫu kiểm toán sang dạng QUBO/QAOA và đo khoảng cách hiện tại. Giá trị dài hạn nằm ở các bài toán quy mô lớn hơn, nhiều ràng buộc hơn — nơi phương pháp cổ điển bắt đầu kém khả thi.

**6. "Vì sao chọn doanh thu – phải thu mà không phải phần hành khác?"**
> Vì đây là phần hành trọng yếu trên BCTC, có khối lượng giao dịch lớn, có chuỗi chứng từ tự nhiên và rõ ràng (hợp đồng → giao hàng → hóa đơn → phải thu), và có cơ sở dẫn liệu (assertion) cụ thể — phù hợp nhất để chứng minh giải pháp end-to-end trong phạm vi một cuộc thi.

**7. "Tại sao không dùng luôn AI anomaly detection, cần Quantum làm gì?"**
> AI và Quantum giải quyết hai bài toán khác nhau trong cùng pipeline. AI (Rule Engine + Machine Learning) xử lý việc nhận diện giao dịch có dấu hiệu rủi ro; QAOA được nghiên cứu cho bài toán tối ưu tổ hợp ở bước chọn mẫu dưới nhiều ràng buộc, sau khi AI đã tạo ra tập ứng viên. Quantum không thay thế AI mà bổ sung ở lớp tối ưu hóa — hai lớp giải hai bài toán tách biệt, không chồng lấn chức năng.
