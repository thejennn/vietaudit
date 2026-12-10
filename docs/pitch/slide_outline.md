# Dàn ý slide — Pitch Chung kết AI-Quantum Challenge 2026

**Đội:** KTVAI (AQ2026-233) · **Dự án:** Revenue & Receivables Audit AI–Quantum
**Thời gian:** 10 phút trình bày + 8 phút hỏi đáp · **Ngày:** 10/11/2026 · **Địa điểm:** HT 700
**Tổng thời gian slide gợi ý:** 585 giây (≈ 9 phút 45 giây), dư khoảng 15 giây để dự phòng.

## Nguồn tham chiếu

- `Revenue_Receivables_Audit_AI-Quantum_MasterDocument_v4.md` (mục 1, 3, 4, 5, 6, 7, 8, 11, 12, 13 và Phụ lục câu hỏi phản biện)
- `AUDIT_AI_v2.xlsx`: sheet "Tóm Tắt", "Nghệp vụ - giải pháp", "Công nghẹ" (tên sheet trong file viết là "Công nghẹ"), "Dữ liệu", "Benchmark", "Mô phỏng"
- `Untitled.pdf` (phân công nhóm)
- `KH-567.ĐTN-ngày-22.4.2026-...pdf` (kế hoạch BTC: lịch Chung kết, thời lượng 10 phút + 8 phút, các giải)
- `docs/SCHEMA.md` (ràng buộc bài toán chọn mẫu, tách ground truth)

## Quy ước

- **Người trình bày** dùng mã vai trò theo phân công trong `Untitled.pdf`. Điền tên thật vào các chỗ tương ứng:
  - **NV-1**: nghiệp vụ, phần mở đầu, vấn đề, chọn chu kỳ doanh thu–phải thu (phân công "Kiểm toán 1").
  - **NV-2**: kịch bản minh họa, Evidence Chain, giá trị thực tiễn (phân công "Kiểm toán 2").
  - **AI-1**: kiến trúc và QAOA (phân công "AI mạnh").
  - **AI-2**: dữ liệu, license, hậu cần dự án, Q&A cơ bản (phân công "AI mới học").
- **Đánh dấu số liệu:**
  - `[MINH HỌA]`: số liệu kịch bản minh họa, không phải kết quả đo.
  - `[SỐ THẬT — chờ thực nghiệm]`: ô phải điền kết quả đo thật. Không điền số minh họa vào đây.
  - `[CHỜ SỐ THẬT: EXP-…]`: mã thí nghiệm (bảng bên dưới).
  - `[ĐÃ ĐO: EXP-…]`: số đo thật, lấy từ file nguồn ghi ở bảng "Trạng thái thí nghiệm".
- **Bảng mã thí nghiệm (đề xuất, nhóm có thể đổi tên):**

| Mã | Nội dung | Nguồn chỉ số |
|---|---|---|
| EXP-OCR | Field accuracy / F1 trên các trường hóa đơn, ngày, khách hàng, số tiền | Master 5.1; Excel "Benchmark" mục 2 |
| EXP-MATCH | Transaction matching precision / recall / F1 | Master 5.2; Excel "Benchmark" |
| EXP-RULE | Precision, recall theo từng lỗi REV-CUT-01 / REV-EXI-01 / REV-DUP-01 trên test và year-end holdout | Master 5.3, 8.3; Excel "Benchmark" mục 5 |
| EXP-ML | Precision@k, Recall@k, AUROC của Isolation Forest và LightGBM/XGBoost | Master 5.4; Excel "Công nghẹ" mục 2 |
| EXP-W | Hiệu chỉnh trọng số Risk Score trên tập validation | Master 5.5 |
| EXP-SAMP-L1 | Lớp 1: Random, MUS (ISA 530), top-value so với hệ thống (coverage, recall@k, risk coverage) | Master 7.1 |
| EXP-SAMP-L2 | Lớp 2: Greedy, ILP, QAOA trên 8–20 ứng viên (optimality gap, violation rate, runtime mô phỏng, mean ± sd qua nhiều seed) | Master 7.2 |
| EXP-PEN | Độ nhạy hệ số phạt (penalty coefficient) | Master 12 (limitation), Phụ lục câu 1 |
| EXP-SCALE | Xu hướng theo quy mô 8 → 12 → 16 → 20 ứng viên | Master 7.2 |
| EXP-E2E | Trọn luồng ML → chọn mẫu: bước nào quyết định số lỗi bắt được, mỗi bước tốn bao nhiêu (điểm đánh đổi ML với QAOA) | Master 6.3, 7.3 |

**Lưu ý:** Bảng ma trận "Benchmark mục 3 (minh họa)" trong Excel (Recall 0.85 của ILP, 0.70 của QAOA, v.v.) là số minh họa cách tính trọng số. Không đưa lên slide dưới dạng kết quả.

**Trạng thái thí nghiệm (cập nhật 20/11/2026).** Mọi số đo độ đúng đều trên dữ liệu tổng hợp RevenueAudit-Bench v2 (4.000 giao dịch, 300 lỗi cài sẵn) hoặc chứng từ tự sinh. Pipeline đã chạy trên dữ liệu thật của một doanh nghiệp (EXP-REAL), nhưng dữ liệu đó không có nhãn nên không có số đo độ đúng trên dữ liệu thật.

| Mã | Trạng thái | File nguồn |
|---|---|---|
| EXP-OCR | Đã đo precision / recall / F1 theo trường trên chứng từ tiếng Việt tự sinh: bộ một phông (240 chứng từ), bộ test nhiều phông (180) và bộ xác nhận (48); chưa chạy DocILE | `docs/results/ocr_bench_v2.md`, `docs/results/ocr_bench_v3.md` |
| EXP-DOCFLOW | Đã đo luồng chứng từ → OCR → đối chiếu sổ trên 360 ảnh chứng từ dựng từ dữ liệu, có sửa ngày / số tiền có kiểm soát | `docs/results/docflow_real_data.md` |
| EXP-REAL | Đã chạy pipeline trên dữ liệu thật của một doanh nghiệp (5.367 hóa đơn, không có nhãn, không có phiếu giao) | `docs/results/docflow_real_data.md` |
| EXP-MATCH | Đã đo với sổ cái bị làm nhiễu có kiểm soát | `docs/results/matching_ml_eval.md` |
| EXP-RULE | Đã đo | `data/processed/rules_eval_bench_v2.json` |
| EXP-ML | Đã đo (Isolation Forest, LightGBM); Online Retail II chỉ là bài kiểm tra bổ sung với nhãn thay thế | `docs/results/matching_ml_eval.md`, `docs/results/ml_online_retail.md` |
| EXP-W | Đã đo | `data/processed/risk_calibration_bench_v2.json` |
| EXP-SAMP-L1 | Đã đo | `data/processed/sampling_large.csv` |
| EXP-SAMP-L2, EXP-PEN, EXP-SCALE | Đã đo | `docs/results/phase5_qaoa_sampling.md` |
| EXP-E2E | Đã đo (20/11/2026): 7 cách chấm × 6 cách chọn, n = 8 đến 499, 5 seed | `docs/results/e2e_tradeoff.md` |

---

## Slide 1 — Trang bìa (10 giây) · NV-1

- **Tiêu đề:** Revenue & Receivables Audit AI–Quantum
- **Phụ đề:** Hệ thống AI phát hiện giao dịch bất thường và hỗ trợ chọn mẫu kiểm toán phần hành doanh thu – phải thu khách hàng. QAOA được thử nghiệm dưới dạng mô phỏng cổ điển.
- **Thông điệp chính:** Đây là công cụ hỗ trợ kiểm toán viên độc lập, không thay thế họ.
- **Nội dung:**
  - Đội KTVAI · Mã AQ2026-233 · AI-Quantum Challenge 2026
  - Giới thiệu thành viên (tên và vai trò)
- **Ghi chú:** Nêu rõ chữ "mô phỏng cổ điển" ngay trang bìa để tránh hiểu lầm đã dùng phần cứng lượng tử.

## Slide 2 — Vấn đề: kiểm tra toàn bộ chứng từ bằng tay là không khả thi (50 giây) · NV-1

- **Thông điệp chính:** Khối lượng giao dịch lớn và chứng từ phân tán khiến kiểm toán viên chỉ kiểm tra được một phần.
- **Nội dung:**
  - Chuỗi chứng từ một giao dịch doanh thu: Hợp đồng → Đơn hàng → Phiếu xuất kho → Biên bản giao nhận → Hóa đơn → Ghi nhận doanh thu → Công nợ phải thu → Thanh toán (Master 1.1)
  - Hệ quả: bỏ sót sai kỳ, doanh thu không có bằng chứng giao hàng, ghi nhận trùng, mẫu kiểm toán chưa tối ưu (Master 1.1)
  - `[MINH HỌA]` Kịch bản Công ty ABC: 10.000 giao dịch bán hàng, thời gian chỉ đủ kiểm tra chi tiết 20 giao dịch (Excel "Mô phỏng" mục 1)

## Slide 3 — Vì sao chọn chu kỳ doanh thu – phải thu (50 giây) · NV-1

- **Thông điệp chính:** Đây là phần hành trọng yếu, khối lượng lớn, chuỗi chứng từ rõ ràng nhất để trình diễn bằng chứng end-to-end.
- **Nội dung:**
  - Trọng yếu trên BCTC: ảnh hưởng doanh thu thuần, tài sản, lợi nhuận, nghĩa vụ thuế
  - Khối lượng giao dịch lớn, phù hợp để sàng lọc toàn bộ quần thể thay vì lấy mẫu
  - Cơ sở dẫn liệu rõ ràng: phát sinh, đầy đủ, chính xác, đúng kỳ (cut-off), để ánh xạ cảnh báo sang thủ tục kiểm toán
  - Phạm vi trọng tâm MVP: bước giao hàng, lập hóa đơn, ghi sổ (Excel "Nghệp vụ - giải pháp" mục 1)
  - Ba ngoại lệ MVP: REV-CUT-01, REV-EXI-01, REV-DUP-01 (Master 2, mục 3)
- **Ghi chú:** Master 1.2 nêu bốn cơ sở dẫn liệu (occurrence, cut-off, accuracy, valuation). Excel dùng thêm "đánh giá" và "hiện hữu". Chọn một cách và dùng nhất quán. Xem mục "Mâu thuẫn nguồn" cuối file.

## Slide 4 — Người dùng: kiểm toán viên độc lập, AI chỉ cảnh báo (40 giây) · NV-2

- **Thông điệp chính:** AI cảnh báo, kiểm toán viên kiểm tra bằng chứng và kết luận.
- **Nội dung:**
  - Người dùng chính: kiểm toán viên độc lập, trong thủ tục đánh giá rủi ro và chọn mẫu theo ISA 315 và ISA 530 (Master 3)
  - Luồng: Upload dữ liệu → AI phân tích → Danh sách giao dịch rủi ro → Review bằng chứng → Quyết định kiểm toán
  - Nguyên tắc: không xem cảnh báo AI là kết luận kiểm toán; quyết định cuối cùng thuộc về kiểm toán viên (Master 3)
  - Hệ thống không kết luận gian lận, không khẳng định báo cáo tài chính sai (Excel "Nghệp vụ - giải pháp" mục 4)

## Slide 5 — Kiến trúc end-to-end (55 giây) · AI-1

- **Thông điệp chính:** Từ chứng từ thô đến mẫu kiểm toán, mỗi bước có cơ chế kiểm soát chất lượng.
- **Nội dung (sơ đồ):**
  - INPUT (PDF, ảnh, Excel, CSV) → OCR + Document AI → OCR Confidence → Validation Rules → Human Correction → Normalization → Evidence Chain → Rule Engine + ML → Risk Scoring → Candidate Transactions → Classical (Random / Top-risk / Greedy / ILP) và QAOA (mô phỏng) → Audit Sample + Recommended Procedure → Auditor Review (Master 4)
  - Confidence thấp của trường OCR hoặc của matching thì gắn cờ để xác nhận thủ công, không đưa thẳng vào Risk Scoring (Master 5.1, 5.2)
  - Điểm khác biệt: pipeline end-to-end, không tách rời từng phần (Master 10)
- **Ghi chú:** Phần OCR chỉ nói mức độ đúng của kiến trúc. Không nêu số liệu OCR trên slide này.

## Slide 6 — Evidence Chain minh họa: một giao dịch, một chuỗi bằng chứng (70 giây) · NV-2

- **Thông điệp chính:** Hệ thống cho thấy bằng chứng nào có, bằng chứng nào thiếu hoặc sai kỳ, và sai lệch nằm ở đâu.
- **Nội dung (kịch bản `[MINH HỌA]`, Công ty ABC, kỳ kiểm toán 2026):**
  - Ghép hóa đơn INV-0124 với phiếu giao hàng DN-099 thành giao dịch GD001, điểm matching 0,97
  - Hóa đơn: có. Sổ doanh thu: có (ghi nhận 31/12). Phiếu giao hàng: có nhưng sau kỳ (03/01)
  - Ngoại lệ: REV-CUT-01, ghi nhận doanh thu sai kỳ
  - Điểm rủi ro 92/100 (tính từ tổng có trọng số minh họa, xem slide 7)
  - Tác động dự kiến (chờ xác minh): doanh thu +500 triệu, phải thu +550 triệu, thuế +50 triệu
  - Thủ tục gợi ý: kiểm tra hợp đồng, điều kiện chuyển giao, giao nhận, bút toán đầu kỳ sau
  - Trạng thái: chờ kiểm toán viên xác nhận (human-in-the-loop)
- **Ghi chú:**
  - Excel ghi ngày giao hàng "03/01" nhưng không ghi năm. Nếu kỳ là 2026 thì ngày này là 03/01/2027, tức sau ngày khóa sổ. Nên ghi rõ năm trên slide.
  - Master 9.1 dùng ví dụ "Transaction 001, Risk 95". Slide này dùng GD001, 92/100. Chọn một ví dụ xuyên suốt.

## Slide 7 — Rule Engine + ML → Risk Score giải thích được (45 giây) · AI-1

- **Thông điệp chính:** Rule cho lỗi có điều kiện rõ ràng, ML cho mẫu khó viết thành rule, và điểm rủi ro luôn đi kèm lý do.
- **Nội dung:**
  - Ba rule MVP: sai kỳ (ngày ghi sổ trước ngày giao), thiếu giao hàng (có hóa đơn nhưng không có phiếu giao), trùng (cùng số hóa đơn, hoặc cùng khách hàng, ngày và số tiền) (Master 5.3)
  - ML: Isolation Forest khi ít nhãn; LightGBM/XGBoost khi đã có nhãn (Master 5.4)
  - `[ĐÃ ĐO: EXP-ML]` LightGBM học trên biến thể lỗi A đạt F1 0,95 trên biến thể đã thấy, nhưng chỉ bắt 46% lỗi của biến thể B chưa thấy (bỏ sót hoàn toàn 3 trong 5 kiểu lỗi); rule bắt 100%. Đây là lý do thiết kế đặt rule làm nền, ML chỉ bổ sung
  - Risk Score = tổ hợp có trọng số của các tín hiệu đã chuẩn hóa: rule, materiality, evidence completeness, anomaly, timing (Master 5.5)
  - `[MINH HỌA]` Công thức GD001 (Excel "Mô phỏng" mục 3): 0,4 × rule + 0,2 × anomaly + 0,2 × materiality + 0,1 × timing + 0,1 × evidence gap = 0,924 → 92/100
  - Trọng số trên chỉ là minh họa. **Không** nói trọng số cố định. Trọng số thật được học bằng hồi quy logistic trên tập train, không dùng nhãn của validation, test hay year-end
  - `[ĐÃ ĐO: EXP-W]` Trên tập test (667 giao dịch, 120 lỗi thuộc biến thể chưa có trong train): AUC 0,997; 96 trong 100 giao dịch điểm cao nhất là lỗi thật, tức bắt 80% số lỗi. Ba tín hiệu rule có hệ số lớn nhất (6,9–7,6), sau đó là thiếu bằng chứng (3,2), bất thường (1,4), thời điểm (0,8), trọng yếu (0,2)
- **Ghi chú:** Master 5.5 nói trọng số không đặt cứng từ đầu. Excel "Mô phỏng" đặt cứng 0,4/0,2/0,2/0,1/0,1 và ghi "do kiểm toán viên phê duyệt". Xem mục "Mâu thuẫn nguồn".

## Slide 8 — Chọn mẫu kiểm toán: QUBO và QAOA mô phỏng (70 giây) · AI-1

- **Thông điệp chính:** Chọn mẫu là bài toán tổ hợp dưới ràng buộc. QAOA được thử nghiệm để đo khoảng cách và đánh đổi, không nhằm chứng minh nó vượt ILP.
- **Nội dung:**
  - Bài toán (docs/SCHEMA.md): chọn K ứng viên, tối đa m mẫu mỗi khách hàng, mỗi tháng có ít nhất 1 mẫu nếu có ứng viên; mục tiêu tối đa hóa tổng risk score của mẫu chọn
  - Ràng buộc chuyển thành penalty để có QUBO; giải thử nghiệm bằng QAOA (Farhi, Goldstone & Gutmann, 2014) trên Qiskit
  - QAOA chạy **mô phỏng cổ điển**, không dùng QPU. Runtime là chi phí mô phỏng trên CPU/GPU, không phản ánh tốc độ phần cứng lượng tử
  - Giới hạn 8–20 ứng viên vì chi phí mô phỏng tăng theo số biến nhị phân (Master 6.2). `[ĐÃ ĐO: EXP-SCALE]` Bài 20 ứng viên cần tới 27–28 qubit vì ràng buộc thêm qubit phụ; 27 qubit mất khoảng 4 phút mô phỏng mỗi bài trên GPU 4 GiB, 28 qubit không chạy được
  - Đối chứng: Random, Top-risk, Greedy, ILP (nghiệm tham chiếu)
  - `[ĐÃ ĐO: EXP-SAMP-L2]` Với 8–12 ứng viên, QAOA mô phỏng cho nghiệm thỏa ràng buộc trong 20/20 bài, lệch ILP trung bình dưới 0,6%. Với 20 ứng viên: 7/9 bài thỏa ràng buộc, lệch trung vị 1,4% nhưng có lần lệch 31% và 87%. Greedy và ILP đúng tối ưu trong mọi bài, mỗi bài dưới 0,1 giây
  - `[ĐÃ ĐO: EXP-SCALE]` Nguyên nhân chính đo được: ràng buộc bất đẳng thức (tối đa m mẫu mỗi khách, ít nhất 1 mẫu mỗi tháng) cần qubit phụ. Trong 79 bài chạy với penalty 1.0, bài không có qubit phụ thỏa ràng buộc 53/53; bài có qubit phụ 21/26
  - Đánh đổi cần nói: ILP chính xác ở quy mô nhỏ; QAOA ánh xạ được nhiều ràng buộc nhưng penalty có thể kéo lệch hàm mục tiêu
  - `[ĐÃ ĐO: EXP-E2E]` Đo trên trọn luồng (ML chấm điểm → chọn mẫu, 713 giao dịch chưa thấy, 5 seed): đổi cách chấm điểm ML làm tỉ lệ lỗi thật trong mẫu chênh 8–19 điểm %; đổi bộ tối ưu (Greedy, ILP, QAOA) chỉ chênh 0–2,7 điểm %. Lấy thẳng top-K theo điểm ML thì vi phạm ràng buộc kiểm toán (chỉ 0–3% số lần hợp lệ ở 50–200 ứng viên), nên vẫn cần bộ tối ưu; Greedy và ILP luôn hợp lệ. QAOA bắt lỗi bằng ILP ở 19/21 ô so sánh, nhưng chậm hơn 216–1.591 lần ở 8–16 ứng viên. Kết luận nói trên slide: ở quy mô đã đo, đầu tư vào ML có lợi nhất; QAOA chưa có điểm hòa vốn
  - Mục tiêu nghiên cứu: đánh giá khả năng ánh xạ và trade-off so với phương pháp cổ điển (Master 6.3)
- **Ghi chú:** Tránh mọi cụm từ tuyên bố vượt trội và tên gọi "Quantum optimization" hoặc nhóm thuật toán khác đã được Master 6.2 loại trừ. Gọi đúng là "QAOA-based optimization (mô phỏng cổ điển)". Chi tiết ngoài slide nằm trong `qa_bank.md`.

## Slide 9 — Benchmark: khung đánh giá 2 lớp và kết quả đo trên dữ liệu tổng hợp (55 giây) · NV-1 (Lớp 1), AI-1 (Lớp 2)

- **Thông điệp chính:** Chọn mẫu theo điểm rủi ro bắt được nhiều lỗi cài sẵn hơn hẳn cách chọn truyền thống. QAOA mô phỏng gần tối ưu ở bài nhỏ và kém ổn định khi bài lớn dần. Mọi số đo là trên dữ liệu tổng hợp.
- **Nội dung:**
  - Lớp 1 (nghiệp vụ): Random, MUS theo ISA 530, top-value → hệ thống có tốt hơn cách kiểm toán truyền thống không?
  - Lớp 2 (thuật toán): Greedy, ILP, QAOA (mô phỏng) → các thuật toán đánh đổi với nhau thế nào?
  - Chỉ số: optimality gap (ILP − Method)/ILP; coverage; constraint violation rate; runtime mô phỏng; độ ổn định qua nhiều lần chạy (mean ± sd); xu hướng theo quy mô 8 → 12 → 16 → 20
  - Bảng kết quả trên slide:

| Chỉ số | Kết quả |
|---|---|
| OCR theo trường (EXP-OCR) | `[ĐÃ ĐO]` Chứng từ tiếng Việt tự sinh, Tesseract. Bộ test nhiều phông (180 chứng từ, 3 phông chữ, 5 mức nhiễu, 4.050 trường): F1 99,3%; theo trường từ 98,4% (ngày hóa đơn) đến 100%. 40 trường sai, cờ "cần xem lại" bắt 39; 37,2% chứng từ có ít nhất một trường bị gắn cờ. Bộ xác nhận chấm một lần (48 chứng từ, 4 phông): F1 99,4%, 8 trường sai, không trường nào lọt cờ. Lỗi năm 2026 đọc thành 2028 của lần đo trước giảm mạnh nhờ làm mờ ảnh (trên bộ một phông: 20 trường xuống 5, phần còn lại bị cờ "ngày ngoài kỳ" bắt), nhưng làm mờ khiến phông Times New Roman sai nhiều hơn (36 trường so với 17). Chưa chạy DocILE, chưa thử trên ảnh scan hóa đơn thật |
| Chứng từ → OCR → đối chiếu sổ (EXP-DOCFLOW) | `[ĐÃ ĐO]` 360 ảnh chứng từ dựng từ dữ liệu (bench v2 và dữ liệu thật). Trong 93 ảnh bị sửa ngày hoặc số tiền có kiểm soát: 57 được báo lệch tự động, 36 chuyển người xem, 0 bị báo khớp. Trong 267 ảnh khớp sổ: 181 được đối chiếu tự động đúng, 84 chuyển người xem, 2 báo động giả do lỗi đọc mã lọt cờ. Ảnh dựng, không phải ảnh scan thật |
| Matching F1 (EXP-MATCH) | `[ĐÃ ĐO]` Ghép hóa đơn với bút toán khi sổ cái bị làm nhiễu có kiểm soát: F1 98,5% (5% bút toán nhiễu), 95,4% (15%), 90,4% (30%); precision từ 98,2% trở lên. Không liên kết sai nào được tự chấp nhận, tất cả đều bị gắn cờ cần xem lại |
| Phát hiện từng loại lỗi (EXP-RULE, EXP-W) | `[ĐÃ ĐO]` Rule bắt 120/120 lỗi của tập test và 30/30 lỗi year-end (biến thể chưa có trong train); 1,5% giao dịch sạch bị gắn cờ. Xếp theo điểm rủi ro: 96/100 giao dịch đứng đầu tập test là lỗi thật (Recall@100 = 80%) |
| Optimality gap QAOA vs ILP, 8–20 ứng viên (EXP-SAMP-L2) | `[ĐÃ ĐO]` Trung bình trên các lần thỏa ràng buộc: 0,0% (n=8), 0,6% (n=12), 6,0% (n=16, trung vị 0,4%), 17,5% (n=20, trung vị 1,4%). Random 36%, Greedy 0% |
| Constraint violation rate (EXP-SAMP-L2) | `[ĐÃ ĐO]` QAOA: 0% (n=8 và 12), 10% (n=16), 22% (n=20). Greedy và ILP: 0% |
| Số lỗi vào mẫu: hệ thống so với MUS và top-value (EXP-SAMP-L1) | `[ĐÃ ĐO]` Chọn 100 mẫu trên 4.000 giao dịch có 300 lỗi cài sẵn: chọn theo điểm rủi ro 96 lỗi, MUS dạng đơn giản 20, top-value 12, random 6 |

  - Số QAOA ở bảng lấy từ cấu hình ứng viên rút ngẫu nhiên từ toàn bộ 4.000 giao dịch, penalty 1.0, p = 3, 1024 shot, 9–10 bài mỗi n. Chi tiết và các cấu hình khác: `docs/results/phase5_qaoa_sampling.md`.

- **Ghi chú:**
  - Không điền số minh họa từ Excel "Benchmark" mục 3 vào bảng này.
  - Excel đặt ngưỡng mục tiêu (OCR ≥ 90%, matching ≥ 90%, Recall@k ≥ 75%, QAOA gap ≤ 10%, QAOA violation ≤ 5%). Đây là mục tiêu thiết kế. So với số đo trên dữ liệu tổng hợp: Recall@100 đạt (80%); QAOA đạt cả hai ngưỡng ở n = 8 và 12, không đạt ngưỡng vi phạm ở n = 16 và 20, và không đạt ngưỡng gap theo trung bình ở n = 20; OCR đạt theo F1 ở cả 8 trường (98,4–100%) trên bộ test nhiều phông, chứng từ tự sinh (ở lần đo trước trên bộ một phông, mã phiếu giao chỉ đạt 88,9%); matching đạt theo F1 ở cả ba mức nhiễu đã thử (90,4–98,5%), với nhiễu do nhóm tự thiết kế. Nếu đưa ngưỡng lên slide, phải ghi rõ là "mục tiêu" và nói đúng phần chưa đạt.
  - Excel "Benchmark" không liệt kê MUS, nhưng Master 7.1 đưa MUS vào Lớp 1. Cần thống nhất trước khi nộp.

## Slide 10 — Giới hạn và trách nhiệm: không kết luận gian lận (40 giây) · NV-2

- **Thông điệp chính:** Nhóm biết rõ những gì hệ thống chưa làm được, và không để AI thay thế xét đoán nghề nghiệp.
- **Nội dung:**
  - OCR phụ thuộc chất lượng bản scan. Trường confidence thấp được gắn cờ, không tự động tin tưởng (Master 12)
  - Dữ liệu RevenueAudit-Bench v2 là bán tổng hợp (4.000 giao dịch dựng từ Wide World Importers, 300 lỗi cài sẵn, nhãn gán tự động lúc cài lỗi), chưa đại diện toàn ngành và chưa có chuyên gia độc lập xác nhận (Master 8.3, 12)
  - Hệ số phạt QUBO mới đo ở hai mức (1.0 và 2.0), cho kết quả tương đương; chưa khảo sát dải rộng hơn (Master 12)
  - QAOA chỉ đánh giá trên mô phỏng cổ điển, không phản ánh phần cứng lượng tử thật (Master 12). Với 20 ứng viên, QAOA mô phỏng còn vi phạm ràng buộc trong khoảng một phần năm số bài
  - Không dùng dữ liệu khách hàng để train khi chưa được phép. Phân quyền và audit log (Excel "Công nghẹ" mục 4)
  - Hệ thống không kết luận gian lận. Mọi kết luận cuối cùng do kiểm toán viên quyết định (Master 3, 12)

## Slide 11 — Lộ trình kỹ thuật tiếp theo (35 giây) · AI-2

- **Thông điệp chính:** Đã thiết kế xong, còn phải build và đo. Các mốc là kế hoạch, không phải kết quả.
- **Nội dung:**
  - Trạng thái hiện tại (13/11/2026): đã có code và số đo cho dữ liệu (RevenueAudit-Bench v2), rule cho 3 lỗi, điểm rủi ro, ghép chứng từ, mô hình học máy (Isolation Forest, LightGBM), chọn mẫu cổ điển và QAOA mô phỏng; OCR trên chứng từ tiếng Việt tự sinh đã nối vào luồng đối chiếu chứng từ với sổ; có ứng dụng tương tác (Streamlit, 6 trang: dữ liệu, bảng rủi ro, chuỗi bằng chứng, chứng từ OCR, chọn mẫu có mức trọng yếu A710, working paper); pipeline đã chạy trên dữ liệu thật của một doanh nghiệp (không có nhãn). Chưa chạy OCR trên DocILE, chưa thử ảnh scan hóa đơn thật, chưa có số đo độ đúng trên dữ liệu thật. (Trạng thái này đã ghi vào Master Document v5)
  - Phase 1: upload invoice, delivery note, ledger
  - Phase 2: OCR + confidence evaluation
  - Phase 3: rule cho 3 lỗi
  - Phase 4: risk dashboard
  - Phase 5: benchmark 2 lớp, đo optimality gap, coverage, runtime và độ ổn định (Master 11)
  - Ngoài MVP: OCR doanh nghiệp đầy đủ, tích hợp ERP, kiểm toán liên tục, LLM/RAG (Master 11)

## Slide 12 — [HOÁN ĐỔI CHO NHÀ ĐẦU TƯ] Lộ trình thương mại (30 giây) · AI-2

- **Thông điệp chính:** Từ prototype thi đua đến công cụ dùng được cho văn phòng kiểm toán, theo từng giai đoạn có điều kiện rõ ràng.
- **Nội dung:**
  - Giai đoạn 1 (pilot): chạy trên dữ liệu thật của một hồ sơ khi có sự đồng ý và hợp đồng bảo mật. Điều kiện: RBAC, mã hóa, audit log, chính sách lưu trữ (Excel "Công nghẹ" mục 4)
  - Giai đoạn 2: mở rộng mô-đun khi có dữ liệu và có kiểm toán viên xác nhận nghiệp vụ. Ví dụ: tuổi nợ nâng cao, phân quyền và bất kiêm nhiệm, chữ ký, đề xuất điều chỉnh, tích hợp ERP (Excel "Tóm Tắt" mục 4)
  - Điều kiện bắt buộc trước thương mại: thay hoặc mua license của DocILE. Excel ghi DocILE dành cho nghiên cứu phi thương mại và cần đăng ký (Excel "Dữ liệu" mục 1)
  - Quy mô thị trường, định giá, mô hình doanh thu: `[TBD — nhóm điền sau khi khảo sát]`. Không đưa con số chưa có nguồn.
- **Ghi chú:** Slide này có thể thay thế cho slide 11 khi trình bày với nhà đầu tư. Nếu thay, cần đánh số lại.

## Slide 13 — Kết luận: ba điều nhóm muốn BGK nhớ (35 giây) · NV-1

- **Thông điệp chính:** Chuỗi bằng chứng end-to-end, đánh giá QAOA trung thực, AI cảnh báo và kiểm toán viên quyết định.
- **Nội dung:**
  1. Ghép chứng từ thành chuỗi bằng chứng cho chu kỳ doanh thu – phải thu, thay vì nhìn từng file riêng lẻ
  2. Đưa chọn mẫu kiểm toán vào QUBO và thử nghiệm QAOA mô phỏng. Đo khoảng cách và đánh đổi, không tuyên bố vượt trội
  3. AI cảnh báo, kiểm toán viên kết luận
  - Lời cảm ơn và mời hỏi đáp
- **Ghi chú:** Bản đọc đầy đủ nằm trong `script_opening_closing.md`.

---

## Phân bổ thời gian

| Slide | Tiêu đề ngắn | Giây | Người trình bày |
|---|---|---|---|
| 1 | Trang bìa | 10 | NV-1 |
| 2 | Vấn đề | 50 | NV-1 |
| 3 | Vì sao chu kỳ doanh thu – phải thu | 50 | NV-1 |
| 4 | Persona | 40 | NV-2 |
| 5 | Kiến trúc | 55 | AI-1 |
| 6 | Evidence Chain minh họa | 70 | NV-2 |
| 7 | Rule + ML + Risk Score | 45 | AI-1 |
| 8 | QUBO và QAOA mô phỏng | 70 | AI-1 |
| 9 | Benchmark | 55 | NV-1, AI-1 |
| 10 | Giới hạn và trách nhiệm | 40 | NV-2 |
| 11 | Lộ trình kỹ thuật | 35 | AI-2 |
| 12 | Lộ trình thương mại (hoán đổi) | 30 | AI-2 |
| 13 | Kết luận | 35 | NV-1 |
| | **Tổng** | **585** | |

Phần mở đầu (slide 1–3) đọc theo `script_opening_closing.md`. Phần kết luận (slide 13) cũng theo file đó.

---

## Mâu thuẫn nguồn cần người phụ trách quyết định (xóa trước khi nộp)

1. **Trọng số Risk Score:** Master 5.5 nói trọng số không đặt cứng và hiệu chỉnh trên validation. Excel "Mô phỏng" mục 3 đặt cứng 0,4/0,2/0,2/0,1/0,1 và ghi "do kiểm toán viên phê duyệt".
2. **Nhãn ground truth:** Master 8.3 và `docs/SCHEMA.md` nói nhãn sinh tự động cùng lúc inject lỗi, không đưa vào feature. Excel "Dữ liệu" mục 2–4 nói hai thành viên nhóm gán nhãn, và test ẩn do kiểm toán viên giữ.
3. **Cách chia tập:** Master 8.3 chia train trên pattern A, test trên pattern B. Excel "Dữ liệu" mục 4 chia 70/15/15 theo Transaction ID kèm year-end holdout. Hai cách chia này khác nhau.
4. **Benchmark Lớp 1:** Master 7.1 có MUS, Excel "Benchmark" mục 1 không có MUS.
5. **Quy mô so sánh gap:** Excel "Mô phỏng" mục 2 chạy ILP trên 80 ứng viên và QAOA trên 12 ứng viên đại diện. Gap chỉ có nghĩa khi hai phương pháp chạy trên cùng một bài toán (SCHEMA và Master 7.2 đều yêu cầu cùng tập nhỏ 8–20).
6. **Mục tiêu so với kết quả:** Excel "Benchmark" đặt ngưỡng (OCR ≥ 90%, matching ≥ 90%, QAOA gap ≤ 10%, QAOA violation ≤ 5%). Master không có ngưỡng nào. Tránh viết như thể đã đạt.
7. **OCR trong MVP:** Excel "Tóm Tắt" mục 4 ghi OCR và ghép chứng từ là "MVP bắt buộc". Master 11 nói OCR doanh nghiệp đầy đủ nằm ngoài MVP, Phase 2 chỉ OCR cơ bản.
8. **Năm của ngày giao hàng:** Excel "Mô phỏng" ghi "03/01" không có năm, trong khi kỳ kiểm toán là 2026.
9. **Ví dụ xuyên suốt:** Master 9.1 dùng Transaction 001 với điểm 95. Excel dùng GD001 với điểm 92.
10. **Timeline:** Master Phụ lục câu 2 nhắc "9–10 tuần". Không tìm thấy mốc thời gian này trong Excel. Cần xác nhận.
11. **Tên sheet:** Sheet "Công nghệ" trong file Excel mang tên "Công nghẹ" (lỗi chính tả trong file).
