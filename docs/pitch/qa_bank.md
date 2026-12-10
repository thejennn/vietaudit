# Ngân hàng câu hỏi phản biện — Pitch Chung kết AI-Quantum Challenge 2026

**Đội:** KTVAI (AQ2026-233) · Hỏi đáp 8 phút sau phần trình bày 10 phút

## Nguồn tham chiếu

- `Revenue_Receivables_Audit_AI-Quantum_MasterDocument_v4.md`: mục 1–12 và Phụ lục câu hỏi phản biện (câu 1–7)
- `AUDIT_AI_v2.xlsx`: "Tóm Tắt", "Nghệp vụ - giải pháp", "Công nghẹ", "Dữ liệu", "Benchmark", "Mô phỏng"
- `docs/SCHEMA.md` (bài toán chọn mẫu, cách tách ground truth)
- `Untitled.pdf` (phân công người trả lời)
- `docs/pitch/slide_outline.md` (mã thí nghiệm EXP-…, danh sách mâu thuẫn nguồn)

## Quy ước

- **Người trả lời chính** theo phân công:
  - **NV-1**: nghiệp vụ kiểm toán, phạm vi và ý nghĩa nghiệp vụ.
  - **NV-2**: giá trị thực tiễn, kịch bản minh họa, giới hạn và trách nhiệm.
  - **AI-1**: kiến trúc, ML, QAOA và tối ưu.
  - **AI-2**: công nghệ phổ thông, dữ liệu, license, bảo mật, hậu cần dự án.
- **Đánh dấu**:
  - `[CHỜ SỐ THẬT: EXP-…]`: câu trả lời cần số đo thật. Chỉ nêu con số sau khi thí nghiệm đã chạy.
  - `[CẦN XÁC MINH]` hoặc `[CẦN THỐNG NHẤT]`: nguồn đang mâu thuẫn hoặc chưa kiểm chứng. Xem `slide_outline.md`, mục "Mâu thuẫn nguồn".
- Không dùng từ "kiểm toán viên" để chỉ thành viên nhóm. Chỉ dùng cho persona.
- Trả lời 2–4 câu. Nếu hỏi sâu thêm thì mở rộng bằng số liệu thật hoặc nói rõ điều chưa biết.

## Mục lục

- A. Câu hỏi trong Phụ lục Master Doc (câu 1–7)
- B. Phương pháp và QAOA (AI-1)
- C. Dữ liệu, OCR và license (AI-2)
- D. Nghiệp vụ và giá trị thực tiễn (NV-1, NV-2)
- E. Trung thực về số liệu và giới hạn (NV-1)

---

## A. Câu hỏi trong Phụ lục Master Doc

### Q1. Penalty coefficient trong QUBO chọn thế nào?

- **Người trả lời chính:** AI-1
- **Trả lời:** Về nguyên tắc, hệ số phạt phải lớn hơn lợi ích tối đa của việc vi phạm một ràng buộc (ở đây là điểm rủi ro của một giao dịch, tối đa bằng 1), nhưng không lớn đến mức lấn át hàm mục tiêu. Nhóm đã đo ở hai mức, 1.0 và 2.0, trên cùng 40 bài, và báo cáo kèm tỷ lệ vi phạm ràng buộc. Nhóm chưa khảo sát dải rộng hơn nên chưa nói được đâu là giá trị tốt nhất.
- **Số đo (EXP-PEN):** Ứng viên lấy từ top-300 theo rủi ro, 10 bài mỗi n. Khi lấy tập thỏa ràng buộc tốt nhất trong các shot (cách chọn hiện tại), penalty 1.0 và 2.0 cho cùng kết quả: 38/40 bài thỏa ràng buộc, gap lớn nhất 0,8% và 1,5%. Nếu chỉ lấy bitstring có giá trị QUBO thấp nhất thì là 32/40 và 30/40: penalty 2.0 giúp bài không có qubit phụ (24/25 lên 25/25) nhưng làm bài có qubit phụ kém đi (8/15 xuống 5/15). Nguồn: `docs/results/phase5_qaoa_sampling.md`.

### Q2. 9–10 tuần có làm nổi toàn bộ hệ thống không?

- **Người trả lời chính:** AI-2
- **Trả lời:** Không làm toàn bộ. MVP chỉ tập trung vào ba rule ngoại lệ, risk scoring và tối ưu chọn mẫu quy mô nhỏ. OCR doanh nghiệp đầy đủ, tích hợp ERP và LLM/RAG là hướng phát triển sau cuộc thi.
- **Đánh dấu:** `[CẦN XÁC MINH: mốc "9–10 tuần" không có trong Excel, cần xác nhận với người phụ trách trước khi trả lời]`

### Q3. Nếu OCR đọc sai thì sao?

- **Người trả lời chính:** AI-2
- **Trả lời:** Hệ thống không giả định OCR luôn đúng. Mỗi trường có confidence score với ngưỡng riêng học trên dữ liệu dev. Trường có confidence thấp, lệch kiểm tra chéo thuế, có tên khách hàng không khớp danh mục, có ngày nằm ngoài kỳ kiểm toán hoặc có mã bị tách khi đọc được gắn cờ để kiểm toán viên xác nhận trước khi đối chiếu với sổ. Chứng từ còn trường bị gắn cờ không được tự kết luận khớp hay lệch. Việc này chặn phần lớn lỗi đọc OCR, chưa chặn hết (xem số đo).
- **Số đo (EXP-OCR):** Chứng từ tiếng Việt tự sinh (hóa đơn và phiếu giao hàng, 3 bố cục mỗi loại, 5 mức nhiễu từ sạch đến có con dấu đỏ đè lên), đọc bằng Tesseract. Bộ test nhiều phông (180 chứng từ, 3 phông chữ, 4.050 trường): F1 99,3%; 40 trường đọc sai, cờ "cần xem lại" bắt 39, lọt 1 (một chữ số trong mã đơn hàng). Bộ xác nhận chấm một lần (48 chứng từ, 4 phông, 1.080 trường): F1 99,4%, 8 trường sai, không trường nào lọt cờ. Lần đo trước trên bộ một phông có 13 trường lọt cờ, đều là năm "2026" đọc thành "2028"; làm mờ nhẹ ảnh trước khi đọc giảm lỗi này từ 20 trường xuống 5 trên chính bộ đó, và 5 trường còn lại bị cờ "ngày ngoài kỳ kiểm toán" bắt (0 lọt cờ). Cái giá: làm mờ khiến phông Times New Roman sai nhiều hơn (36 trường so với 17), và 37,2% chứng từ vẫn có ít nhất một trường phải xem lại. Chưa chạy trên DocILE, chưa thử trên ảnh scan hóa đơn thật. Nguồn: `docs/results/ocr_bench_v3.md`.
- **Số đo (EXP-DOCFLOW):** Khi nối OCR vào việc đối chiếu chứng từ với sổ, trên 360 ảnh chứng từ dựng từ dữ liệu: 0 trong 93 ảnh bị sửa ngày hoặc số tiền có kiểm soát được báo khớp (57 báo lệch tự động, 36 chuyển người xem); trong 267 ảnh khớp sổ có 2 báo động giả do lỗi đọc mã lọt cờ. Nguồn: `docs/results/docflow_real_data.md`.

### Q4. Controlled anomaly injection có bị học tủ (overfit) không?

- **Người trả lời chính:** AI-1
- **Trả lời:** Lỗi được sinh theo taxonomy có cấu trúc, với nhiều biến thể cho mỗi mã lỗi. Mô hình huấn luyện trên biến thể A và kiểm thử trên biến thể B chưa từng thấy, cùng với tập year-end holdout. Nhờ vậy có thể kiểm tra xem mô hình học đặc trưng thực hay chỉ học cách sinh lỗi.
- **Số đo (EXP-RULE):** RevenueAudit-Bench v2 có 4.000 giao dịch và 300 lỗi cài sẵn; tập test và year-end chỉ chứa biến thể B, không có trong train và validation. Ba rule bắt 120/120 lỗi của tập test và 30/30 lỗi year-end (cả bộ: 300/300). Trong 3.700 giao dịch sạch có 55 giao dịch bị gắn cờ (1,5%), phần lớn là giao dịch hợp lệ nằm trong một cặp trùng. Rule viết theo đúng định nghĩa ba loại lỗi, nên tỷ lệ 100% trên lỗi cài sẵn là phép kiểm tra tính nhất quán, không phải ước lượng cho dữ liệu thật. Nguồn: `data/processed/rules_eval_bench_v2.json`.
- **Số đo (EXP-ML):** Có, và nhóm đã đo được mức độ. LightGBM học trên biến thể A đạt F1 0,95 trên biến thể đã thấy (validation), nhưng trên biến thể B chưa thấy (test) chỉ bắt 46% số lỗi, AUROC giảm từ 0,999 xuống 0,705. Nó bắt trọn 2 trong 5 kiểu lỗi mới và bỏ sót hoàn toàn 3 kiểu. Isolation Forest (không nhãn) bắt 24% và không ổn định giữa các lần chạy. Rule bắt 100% vì được viết theo định nghĩa lỗi, không phụ thuộc biến thể. Vì vậy hệ thống lấy rule làm nền, ML chỉ bổ sung. Nguồn: `docs/results/matching_ml_eval.md`.
- **Đánh dấu:** Dataset chỉ là bán tổng hợp (xem Q13); mọi lỗi trong đó đều thuộc ba định nghĩa của rule, nên chưa đo được giá trị riêng của ML với kiểu bất thường nằm ngoài rule.

### Q5. Nếu ILP luôn thắng QAOA thì quantum có giá trị gì?

- **Người trả lời chính:** AI-1
- **Trả lời:** Ở quy mô MVP, mục tiêu không phải để QAOA thắng ILP. Mục tiêu là đánh giá khả năng ánh xạ bài toán chọn mẫu sang QUBO/QAOA và đo khoảng cách hiện tại. Giá trị dài hạn nằm ở các bài toán lớn hơn, nhiều ràng buộc hơn, nơi phương pháp cổ điển bắt đầu kém khả thi.
- **Số đo (EXP-SAMP-L2):** Trên 79 bài 8–20 ứng viên, ILP và Greedy đều cho nghiệm tối ưu, mỗi bài dưới 0,1 giây. QAOA mô phỏng thỏa ràng buộc trong 20/20 bài ở n = 8 và 12 (lệch ILP trung bình dưới 0,6%), và 7/9 bài ở n = 20 (lệch trung vị 1,4%, có lần lệch 31% và 87%). Ở quy mô này ILP thắng rõ; nhóm không nói khác. Nguồn: `docs/results/phase5_qaoa_sampling.md`.
- **Số đo (EXP-E2E):** Trên trọn luồng, QAOA bắt lỗi thật bằng ILP ở 19/21 ô so sánh (2 ô còn lại chênh 1 lỗi), gap mục tiêu 0–0,24%, nhưng chậm hơn ILP 216–1.591 lần ở 8–16 ứng viên. Giá trị hiện tại của phần lượng tử là đã đo được khoảng cách và điều kiện để nó đáng xem xét lại (xem Q39). Nguồn: `docs/results/e2e_tradeoff.md`.

### Q6. Vì sao chọn doanh thu – phải thu mà không phải phần hành khác?

- **Người trả lời chính:** NV-1
- **Trả lời:** Đây là phần hành trọng yếu, ảnh hưởng trực tiếp đến doanh thu, tài sản, lợi nhuận và thuế. Khối lượng giao dịch lớn và chuỗi chứng từ rõ ràng, đi từ hợp đồng đến giao hàng, hóa đơn và phải thu. Ba cơ sở dẫn liệu chính là phát sinh, đúng kỳ và chính xác có thể ánh xạ trực tiếp sang thủ tục kiểm toán.

### Q7. Tại sao không dùng luôn AI anomaly detection, cần Quantum làm gì?

- **Người trả lời chính:** AI-1
- **Trả lời:** AI, gồm rule và ML, xử lý việc nhận diện giao dịch có dấu hiệu rủi ro. QAOA được nghiên cứu cho bài toán tối ưu tổ hợp ở bước chọn mẫu, dưới nhiều ràng buộc, sau khi AI đã tạo ra tập ứng viên. Hai lớp giải hai bài toán khác nhau, không chồng lấn chức năng.
- **Số đo (EXP-E2E):** Đo trên trọn luồng, chất lượng mẫu chủ yếu do lớp AI quyết định: đổi cách chấm điểm làm tỉ lệ lỗi thật trong mẫu chênh 8–19 điểm %, đổi bộ tối ưu chỉ 0–2,7 điểm %. Lớp tối ưu vẫn cần, vì lấy thẳng top-K theo điểm AI thì mẫu vi phạm ràng buộc kiểm toán (chỉ 0–3% số lần hợp lệ ở 50–200 ứng viên). Xem Q39.

---

## B. Phương pháp và QAOA

### Q8. Hệ số phạt quá nhỏ hoặc quá lớn thì xảy ra gì?

- **Người trả lời chính:** AI-1
- **Trả lời:** Nếu phạt quá nhỏ, nghiệm tối ưu có thể vi phạm ràng buộc như số mẫu tối đa mỗi khách hàng hoặc bao phủ theo tháng. Nếu phạt quá lớn, thuật toán ưu tiên tránh vi phạm và bỏ qua chất lượng mục tiêu. Nhóm đo bằng tỷ lệ vi phạm và optimality gap ở hai mức 1.0 và 2.0.
- **Số đo (EXP-PEN):** xem Q1. Ví dụ đo được cho hướng "quá nhỏ": ở penalty 1.0 với điểm rủi ro gần 1, tập chọn thừa một mẫu chỉ kém nghiệm tối ưu 0,008–0,037 về giá trị QUBO; khi lấy bitstring có giá trị QUBO thấp nhất, 7/8 ca vi phạm là chọn thừa một mẫu. Hướng "quá lớn" chưa đo, vì mới thử tới 2.0. Nguồn: `docs/results/phase5_qaoa_sampling.md`.

### Q9. Optimality gap đo được bao nhiêu?

- **Người trả lời chính:** AI-1
- **Trả lời:** Optimality gap được tính là (ILP − phương pháp) / ILP trên cùng một bài toán 8–20 ứng viên, lấy trung bình và độ lệch chuẩn qua nhiều bài, chỉ tính trên các lần thỏa ràng buộc. Khi nêu số, nêu kèm số ứng viên, số bài và tỷ lệ thỏa ràng buộc.
- **Số đo (EXP-SAMP-L2):** Ứng viên rút ngẫu nhiên từ 4.000 giao dịch, penalty 1.0, p = 3, 1024 shot, 10 bài mỗi n (9 bài ở n = 20). Gap trung bình ± độ lệch chuẩn: n = 8: 0,0% (10/10 bài thỏa ràng buộc); n = 12: 0,6 ± 1,1% (10/10); n = 16: 6,0 ± 15,5%, trung vị 0,4% (9/10); n = 20: 17,5 ± 32,8%, trung vị 1,4% (7/9). Cùng các bài đó: Random lệch 36%, MUS 45%, Greedy 0%. Nguồn: `docs/results/phase5_qaoa_sampling.md`.

### Q10. ILP đã giải được rồi, QAOA để làm gì?

- **Người trả lời chính:** AI-1
- **Trả lời:** ILP giải chính xác bài toán nhỏ, nên nó là nghiệm tham chiếu. QAOA là thí nghiệm để kiểm tra khả năng ánh xạ bài toán chọn mẫu sang dạng lượng tử và đo đánh đổi về chi phí tài nguyên, độ ổn định và chất lượng khi quy mô tăng. Kết quả này là nền để đánh giá tiếp khi bài toán lớn hơn.
- **Số đo (EXP-SAMP-L2, EXP-SCALE):** Khi tăng từ 8 lên 20 ứng viên, số qubit tăng từ 8 lên 27, tỷ lệ bài thỏa ràng buộc giảm từ 10/10 xuống 7/9, thời gian mô phỏng mỗi bài tăng từ 4 giây lên khoảng 4 phút. Nguyên nhân chính đo được là qubit phụ sinh ra từ ràng buộc bất đẳng thức: trong 79 bài chạy với penalty 1.0, bài không có qubit phụ thỏa ràng buộc 53/53, bài có qubit phụ 21/26. Đây là điều thí nghiệm chỉ ra cần cải thiện trước khi tăng quy mô. Nguồn: `docs/results/phase5_qaoa_sampling.md`.

### Q11. QAOA có nhanh hơn ILP không?

- **Người trả lời chính:** AI-1
- **Trả lời:** Không. Runtime của QAOA trong nhóm là thời gian mô phỏng trên CPU/GPU, không phản ánh tốc độ trên phần cứng lượng tử thật. Nhóm so sánh runtime để hiểu xu hướng theo quy mô, không để chứng minh tốc độ vượt trội.
- **Số đo (EXP-SAMP-L2, runtime mô phỏng):** ILP giải mỗi bài dưới 0,1 giây. QAOA mô phỏng trên GPU RTX 3050 Ti: 4–15 giây mỗi bài với 8–22 qubit, khoảng 2 phút với 26 qubit, khoảng 4 phút với 27 qubit. Nguồn: `docs/results/phase5_qaoa_sampling.md`.

### Q12. Mô phỏng trên máy cổ điển thì có phải lượng tử thật không?

- **Người trả lời chính:** AI-1
- **Trả lời:** Không. Nhóm chạy QAOA bằng mô phỏng mạch lượng tử trên máy tính cổ điển qua Qiskit, không dùng QPU trong phạm vi cuộc thi. Vì vậy mọi kết quả về thời gian và chất lượng chỉ phản ánh mô phỏng, không phản ánh phần cứng thật.

### Q13. Dữ liệu tổng hợp có đại diện không?

- **Người trả lời chính:** AI-2
- **Trả lời:** Chưa. RevenueAudit-Bench là bộ dữ liệu bán tổng hợp, sinh từ mẫu Microsoft Wide World Importers và các lỗi được inject theo taxonomy, nên chưa đại diện toàn ngành. Nhóm dùng biến thể A/B và year-end holdout để kiểm tra khả năng tổng quát hóa, và chỉ dùng Online Retail II như một bài kiểm tra bổ sung có giới hạn.
- **Số đo (EXP-RULE):** xem Q4 (bắt 120/120 lỗi test và 30/30 lỗi year-end thuộc biến thể chưa thấy; 1,5% giao dịch sạch bị gắn cờ). Không tuyên bố kết quả trên dữ liệu thật.

### Q14. Vì sao kết hợp Rule Engine và ML, không dùng ML thuần?

- **Người trả lời chính:** AI-1
- **Trả lời:** Các lỗi như sai kỳ, thiếu giao hàng hay trùng có điều kiện xác định nên viết thành rule, và rule cho lý do rõ ràng. ML dành cho các mẫu bất thường khó viết thành rule, như giá trị hiếm hay hành vi cuối kỳ. Isolation Forest dùng khi nhãn còn ít, còn LightGBM/XGBoost khi đã có nhãn; kết quả vẫn phải giải thích được cho kiểm toán viên.
- **Số đo (EXP-ML):** Trên biến thể lỗi chưa thấy (tập test), rule đạt F1 0,96 (recall 100%), điểm rủi ro kết hợp đạt AUROC 0,997, còn LightGBM thuần chỉ đạt F1 0,62 (recall 46%) và Isolation Forest 0,37. Thêm cờ rule làm đặc trưng cho LightGBM không cải thiện recall. Xem Q4. Nguồn: `docs/results/matching_ml_eval.md`.

### Q15. Tại sao chọn Risk Score là tổ hợp có trọng số?

- **Người trả lời chính:** AI-1
- **Trả lời:** Risk Score là tổ hợp có trọng số của các tín hiệu đã chuẩn hóa: rule, materiality, evidence completeness, anomaly và timing. Cách này giữ được tính giải thích, vốn cần cho kiểm toán. Trọng số không cố định từ đầu mà được học bằng hồi quy logistic trên tập train, rồi kiểm tra trên validation, test và year-end.
- **Số đo (EXP-W):** Học trên 2.866 giao dịch train, không dùng nhãn của các tập còn lại. Trên tập test (667 giao dịch, 120 lỗi thuộc biến thể chưa thấy): AUC 0,997; 96 trong 100 giao dịch điểm cao nhất là lỗi thật, tức bắt 80% số lỗi. Year-end (46 giao dịch, 30 lỗi): AUC 1,0. Hệ số: ba tín hiệu rule 6,9–7,6; thiếu bằng chứng 3,2; bất thường 1,4; thời điểm 0,8; trọng yếu 0,2. Nguồn: `data/processed/risk_calibration_bench_v2.json`.
- **Đánh dấu:** `[CẦN THỐNG NHẤT: Excel đặt cứng 0,4/0,2/0,2/0,1/0,1 trong ví dụ, cần nói rõ đó là trọng số minh họa; Master 5.5 ghi "hiệu chỉnh trên validation", code hiện học trên train]`

### Q16. Vì sao chỉ dùng 8–20 ứng viên cho QAOA?

- **Người trả lời chính:** AI-1
- **Trả lời:** Mô phỏng mạch lượng tử tốn bộ nhớ và thời gian tăng theo cấp số mũ với số biến nhị phân. Vì vậy nhóm chỉ thử nghiệm trên bài toán con 8–20 ứng viên, và đo xu hướng khi tăng dần số ứng viên.
- **Số đo (EXP-SCALE):** Số qubit lớn hơn số ứng viên vì mỗi ràng buộc bất đẳng thức thêm qubit phụ: bài 20 ứng viên cần 20–28 qubit. Trên GPU 4 GiB của nhóm, 27 qubit là giới hạn (khoảng 4 phút mỗi bài); một bài cần 28 qubit không chạy được. Nguồn: `docs/results/phase5_qaoa_sampling.md`.

### Q17. Sao ILP chạy trên 80 ứng viên nhưng QAOA chỉ chạy 12? Có so sánh được không?

- **Người trả lời chính:** AI-1
- **Trả lời:** Không so sánh được optimality gap trên hai bài toán khác nhau. Trong thí nghiệm chính thức, ILP và QAOA cùng chạy trên một bài toán 8–20 ứng viên. Con số 80 và 12 trong kịch bản minh họa chỉ mô tả luồng xử lý, không phải kết quả so sánh.
- **Số đo (EXP-SAMP-L2):** xem Q9; mọi phương pháp ở đó chạy trên cùng từng bài.
- **Đánh dấu:** `[CẦN THỐNG NHẤT: Excel "Mô phỏng" mục 2 và mục 5]`

### Q18. Kết quả QAOA có lặp lại được không?

- **Người trả lời chính:** AI-1
- **Trả lời:** QAOA có tính ngẫu nhiên nên nhóm chạy lặp nhiều lần với các seed khác nhau và báo cáo trung bình và độ lệch chuẩn. Nếu độ lệch chuẩn lớn, nhóm sẽ nói rõ kết quả không ổn định.
- **Số đo (EXP-SAMP-L2, độ ổn định):** Mỗi n chạy trên 10 bài khác nhau (9 bài ở n = 20). Ở n = 8 và 12 kết quả ổn định (độ lệch chuẩn của gap 0,0% và 1,1%). Ở n = 16 và 20 độ lệch chuẩn (15,5% và 32,8%) lớn hơn cả trung bình, tức kết quả không ổn định: đa số bài lệch dưới 2%, một vài bài lệch 31–87%. Chạy lại cùng seed cho đúng kết quả cũ trong cả 79 bài. Nguồn: `docs/results/phase5_qaoa_sampling.md`.

### Q19. Vì sao chọn Random, MUS và top-value làm baseline?

- **Người trả lời chính:** NV-1
- **Trả lời:** Random là cách lấy mẫu truyền thống không thiên vị. MUS theo ISA 530 là phương pháp thống kê dựa trên giá trị tiền tệ, thường dùng trong thủ tục kiểm tra chi tiết. Top-value chọn các giao dịch giá trị lớn nhất, là cách làm đơn giản của nhiều đơn vị. Ba cách này là đối chứng nghiệp vụ để trả lời câu hỏi hệ thống có tốt hơn cách làm hiện tại không.
- **Số đo (EXP-SAMP-L1):** Chọn 100 mẫu trên toàn bộ 4.000 giao dịch (300 lỗi cài sẵn): chọn theo điểm rủi ro có ràng buộc (Greedy và ILP cho cùng kết quả) đưa 96 giao dịch lỗi vào mẫu; MUS dạng đơn giản 20; top-value 12; random 6. Với pool 1.000 giao dịch và 50 mẫu, trung bình 5 lần: 48,2 so với 4,0 (MUS), 5,2 (top-value), 4,6 (random). Top-value và top-risk không xét ràng buộc nên vi phạm giới hạn mỗi khách hàng hoặc bao phủ tháng trong phần lớn lần chạy. Nguồn: `data/processed/sampling_large.csv`.
- **Đánh dấu:** `[CẦN THỐNG NHẤT: MUS có trong Master 7.1 nhưng không có trong sheet "Benchmark" của Excel]`

### Q20. MUS khác gì với hệ thống này?

- **Người trả lời chính:** NV-1
- **Trả lời:** MUS là phương pháp chọn mẫu thống kê dựa trên đơn vị tiền tệ, nên xác suất được chọn tỷ lệ với giá trị và có cơ sở để suy diễn cho cả quần thể. Hệ thống không thay thế MUS. Hệ thống xếp hạng giao dịch theo rủi ro và chọn tổ hợp mẫu có ràng buộc bao phủ, và kiểm toán viên có thể kết hợp với MUS khi thiết kế thủ tục.
- **Số đo (EXP-SAMP-L1):** xem Q19. MUS trong thí nghiệm là bản đơn giản (xác suất chọn tỷ lệ với giá trị), không phải quy trình MUS đầy đủ theo ISA 530; hai cách phục vụ mục đích khác nhau nên số lỗi bắt được không phải thước đo duy nhất.

### Q21. Thuật toán tối ưu nào hệ thống dùng trong sản phẩm thật?

- **Người trả lời chính:** AI-1
- **Trả lời:** Trong MVP, sản phẩm dùng Greedy và ILP làm phương pháp cổ điển, cùng Top-risk và Random làm baseline. QAOA chỉ là module thử nghiệm để đánh giá, chưa được dùng để tạo mẫu sản phẩm.
- **Đánh dấu:** Không cần số liệu.

### Q39. ML và lượng tử, phần nào quyết định chất lượng mẫu? Điểm đánh đổi nằm ở đâu?

- **Người trả lời chính:** AI-1
- **Trả lời:** Nhóm đo trên trọn luồng: ML chấm điểm rủi ro, lấy danh sách ngắn, rồi chọn mẫu dưới ràng buộc kiểm toán. Chất lượng mẫu do ML quyết định; bộ tối ưu cần để mẫu hợp lệ, và Greedy hoặc ILP là đủ. QAOA mô phỏng cho nghiệm gần tối ưu nhưng chưa có điểm hòa vốn ở quy mô đã đo: nó không bắt thêm lỗi một cách có hệ thống mà tốn thời gian hơn nhiều bậc. QAOA chỉ đáng xem xét lại khi bài toán đủ lớn để ILP không còn giải tối ưu kịp, và khi chạy trên phần cứng lượng tử có thời gian không tăng theo hàm mũ như mô phỏng. Cả hai điều kiện chưa được đo trong dự án.
- **Số đo (EXP-E2E):** 713 giao dịch thuộc biến thể lỗi chưa thấy (150 lỗi), 7 cách chấm × 6 cách chọn, 5 seed. Đổi cách chấm (rule, risk score, Isolation Forest, LightGBM): precision của mẫu chênh 8–19 điểm %. Đổi bộ tối ưu (Greedy, ILP, QAOA): 0–2,7 điểm %. Đổi Isolation Forest sang LightGBM hoặc risk score: +5 đến +20 điểm %, chi phí dưới 1 giây. QAOA: thỏa ràng buộc 94–100%, gap 0–0,24%, 2,3–21,5 giây mỗi bài (trung bình) so với 0,011–0,014 giây của ILP; mô phỏng tới 22 qubit ở 16 ứng viên. ILP giải 4.000 ứng viên trong khoảng 6 giây. Mọi số đo trên dữ liệu tổng hợp; QAOA là mô phỏng cổ điển. Nguồn: `docs/results/e2e_tradeoff.md`.

---

## C. Dữ liệu, OCR, license và công nghệ phổ thông

### Q22. DocILE có license thương mại không?

- **Người trả lời chính:** AI-2
- **Trả lời:** DocILE được cấp cho mục đích nghiên cứu và phải đăng ký để nhận quyền tải. Nhóm dự định dùng DocILE để đối chiếu bước trích trường, không dùng để train kết luận kiểm toán; tính đến 13/11/2026 nhóm chưa chạy DocILE, số đo OCR hiện có là trên chứng từ tiếng Việt tự sinh (Q3). Nếu đưa vào thương mại, nhóm phải xin phép bên giữ dữ liệu hoặc thay bằng dữ liệu được phép.
- **Đánh dấu:** `[ĐÃ KIỂM TRA 13/11/2026: trang docile.rossum.ai ghi cấp dữ liệu "for research purposes" qua form Dataset Access Request; trang không nêu tên license. CẦN XÁC MINH: điều khoản ghi trong form, trước khi nói "phi thương mại" như Excel "Dữ liệu" mục 1]`

### Q23. Vì sao không dùng LLM để đọc chứng từ?

- **Người trả lời chính:** AI-2
- **Trả lời:** MVP ưu tiên OCR và Document AI có baseline rõ, dễ đo bằng F1 từng trường, và dễ kiểm soát bằng confidence. LLM/RAG nằm trong hướng phát triển dài hạn, ngoài phạm vi MVP.
- **Đánh dấu:** `[CHỜ SỐ THẬT: EXP-OCR]` nếu cần so sánh.

### Q24. Dữ liệu khách hàng được bảo mật thế nào?

- **Người trả lời chính:** AI-2
- **Trả lời:** Hệ thống dự kiến có phân quyền theo vai trò (RBAC), mã hóa, nhật ký kiểm toán (audit log) và chính sách lưu trữ. Dữ liệu được tách theo engagement_id để không lẫn giữa các khách hàng. Nhóm không dùng dữ liệu khách hàng để huấn luyện mô hình khi chưa được phép.

### Q25. Online Retail II là gì và vì sao chỉ là bài kiểm tra bổ sung?

- **Người trả lời chính:** AI-2
- **Trả lời:** Online Retail II là dữ liệu giao dịch bán lẻ thật, dùng để kiểm tra một phần khả năng phát hiện bất thường. Dữ liệu này không có giao hàng, công nợ và nhãn kiểm toán đầy đủ, nên nhóm chỉ dùng các đặc trưng giao dịch tương đồng và không tuyên bố kiểm thử toàn pipeline.
- **Số đo (EXP-ML external, 16/11/2026):** `docs/results/ml_online_retail.md`. Nhãn thay thế là dòng hủy đơn, không phải lỗi kiểm toán. Bộ đặc trưng không gồm đếm theo hóa đơn/khách (các đếm này gần như mã hóa nhãn; bộ đầy đủ cho AUROC 0,95 là giả). LightGBM đạt AUROC 0,79 và AP 0,082 so với ngẫu nhiên 0,017; Isolation Forest không nhãn gần như ngẫu nhiên. Chỉ nói "tốt hơn ngẫu nhiên khoảng 5 lần về AP", không nói đây là tỉ lệ bắt lỗi.
- **Đánh dấu:** đã có số đo; phần ML trên RevenueAudit-Bench v2 vẫn là số chính (xem Q4).

### Q26. Khác gì so với phần mềm phân tích dữ liệu kiểm toán hiện có?

- **Người trả lời chính:** AI-2
- **Trả lời:** Nhóm chưa khảo sát đầy đủ thị trường nên không so sánh định lượng. Điểm khác nhóm đang hướng tới là ghép chứng từ thành chuỗi bằng chứng, phát hiện ngoại lệ có giải thích, và chọn mẫu dưới ràng buộc trong cùng một pipeline.
- **Đánh dấu:** `[TBD: khảo sát thị trường]`

### Q27. Phạm vi là một hồ sơ kiểm toán thì có ý nghĩa gì?

- **Người trả lời chính:** AI-2
- **Trả lời:** Mỗi hệ thống xử lý một doanh nghiệp, một kỳ kế toán và một hồ sơ kiểm toán riêng. Điều này giữ dữ liệu tách biệt, dễ truy vết, và phù hợp với quy trình kiểm toán thực tế.

---

## D. Nghiệp vụ và giá trị thực tiễn

### Q28. Ai là người dùng của hệ thống?

- **Người trả lời chính:** NV-1
- **Trả lời:** Người dùng chính là kiểm toán viên độc lập thực hiện kiểm toán báo cáo tài chính, đặc biệt ở thủ tục đánh giá rủi ro, phân tích giao dịch và chọn mẫu theo ISA 315 và ISA 530. Họ tải dữ liệu lên, xem danh sách rủi ro và bằng chứng, rồi ra quyết định.

### Q29. Hệ thống có thay thế xét đoán nghề nghiệp của kiểm toán viên không?

- **Người trả lời chính:** NV-2
- **Trả lời:** Không. Hệ thống chỉ giảm thao tác thủ công, tăng độ bao phủ và hỗ trợ xét đoán. Mọi cảnh báo là gợi ý kiểm tra, và kết luận cuối cùng thuộc về kiểm toán viên.

### Q30. Hệ thống có phát hiện gian lận không?

- **Người trả lời chính:** NV-1
- **Trả lời:** Không. Hệ thống chỉ nhận diện ba loại ngoại lệ về ghi nhận và chứng từ (sai kỳ, thiếu giao hàng, trùng), cùng các mẫu bất thường để kiểm tra sâu hơn. Gian lận không thể được xác định chỉ từ dữ liệu, mà cần bằng chứng và xét đoán của kiểm toán viên.

### Q31. Cảnh báo sai nhiều có làm kiểm toán viên quá tải không?

- **Người trả lời chính:** NV-2
- **Trả lời:** Đây là rủi ro thật, nên nhóm đo precision theo từng loại lỗi và Recall@k, không chỉ tổng số cảnh báo. Ngưỡng có thể được điều chỉnh, và kiểm toán viên có thể chấp nhận, loại hoặc thêm mẫu với lý do ghi lại.
- **Số đo (EXP-RULE, EXP-W):** Trên dữ liệu tổng hợp, rule gắn cờ 55/3.700 giao dịch sạch (1,5%). Khi xếp theo điểm rủi ro, 96 trong 100 giao dịch đứng đầu của tập test là lỗi thật. Chưa có số đo trên dữ liệu thật, nơi tỷ lệ cảnh báo sai có thể cao hơn. Nguồn: `data/processed/rules_eval_bench_v2.json`, `data/processed/risk_calibration_bench_v2.json`.

### Q32. Nếu AI sai thì ai chịu trách nhiệm?

- **Người trả lời chính:** NV-2
- **Trả lời:** Hệ thống là công cụ hỗ trợ, không đưa ra kết luận kiểm toán. Mỗi cảnh báo lưu lý do, chứng từ liên quan, phiên bản mô hình và phiên bản rule để truy vết. Trách nhiệm kết luận và chữ ký thuộc về kiểm toán viên.

### Q33. Vì sao chỉ làm ba lỗi MVP mà không phủ hết mọi lỗi?

- **Người trả lời chính:** NV-1
- **Trả lời:** Ba lỗi REV-CUT-01, REV-EXI-01, REV-DUP-01 là các ngoại lệ trọng tâm của chu kỳ doanh thu và có thể kiểm chứng bằng rule. Các mô-đun khác như chính xác số tiền, credit note, cấn trừ hay tuổi nợ chỉ được bổ sung khi có dữ liệu, có test độc lập và có kiểm toán viên xác nhận nghiệp vụ.

---

## E. Trung thực về số liệu và giới hạn

### Q34. Nếu BGK hỏi số liệu chưa có thì trả lời thế nào?

- **Người trả lời chính:** NV-1
- **Trả lời:** Nhóm trả lời thẳng rằng phần đó chưa đo xong. Nhóm nêu rõ thí nghiệm sẽ đo gì, bằng dữ liệu nào và tiêu chí nào, rồi đưa ra kế hoạch để có số liệu. Nhóm không đưa con số ước đoán như kết quả.
- **Đánh dấu:** Tính đến 13/11/2026, câu này áp dụng cho các phần chưa có số đo: OCR trên DocILE và trên ảnh scan hóa đơn thật (EXP-OCR mới đo trên chứng từ tự sinh), và mọi số đo độ đúng trên dữ liệu thật (pipeline đã chạy trên dữ liệu thật của một doanh nghiệp, nhưng dữ liệu đó không có nhãn; xem `docs/results/docflow_real_data.md`).

### Q35. Benchmark có phải đã đạt ngưỡng mục tiêu không?

- **Người trả lời chính:** NV-1
- **Trả lời:** Các ngưỡng như OCR, matching, Recall@k và optimality gap là mục tiêu thiết kế. Nhóm báo cáo số thật kèm điều kiện đo, kể cả phần chưa đạt: trên dữ liệu tổng hợp, một số ngưỡng đạt, một số chưa đạt, một số chưa đo.
- **Số đo so với ngưỡng trong Excel:**
  - Recall@k ≥ 75%: đạt. Recall@100 trên tập test là 80% (EXP-W).
  - QAOA gap ≤ 10%: đạt ở n = 8 và 12 (0,0% và 0,6%); ở n = 16 và 20 trung vị đạt (0,4% và 1,4%) nhưng trung bình là 6,0% và 17,5% do vài bài lệch lớn (EXP-SAMP-L2).
  - QAOA violation ≤ 5%: đạt ở n = 8 và 12 (0%); không đạt ở n = 16 (10%) và n = 20 (22%).
  - OCR ≥ 90%: trên chứng từ tự sinh, bộ test nhiều phông (180 chứng từ, 3 phông, 5 mức nhiễu), F1 gộp 99,3% và cả 8 trường đạt (98,4–100%); thấp nhất theo bố cục là ngày hóa đơn của bố cục hóa đơn điện tử (95,1%). Ở lần đo trước trên bộ một phông, mã phiếu giao chỉ đạt 88,9%. Chưa đo trên DocILE và trên ảnh scan thật (EXP-OCR, `docs/results/ocr_bench_v3.md`).
  - Matching ≥ 90%: đạt theo F1 ở cả ba mức nhiễu đã thử: 98,5% khi 5% bút toán bị nhiễu, 95,4% khi 15%, 90,4% khi 30%; precision từ 98,2% trở lên. Nhiễu do nhóm tự thiết kế, chưa hiệu chỉnh theo dữ liệu thật (EXP-MATCH, `docs/results/matching_ml_eval.md`).
- **Đánh dấu:** `[CẦN THỐNG NHẤT: Excel đặt ngưỡng mục tiêu, Master không có ngưỡng]`

### Q36. Ground truth do ai gán nhãn và có khách quan không?

- **Người trả lời chính:** NV-1
- **Trả lời:** Ground truth được gán tại thời điểm inject lỗi tổng hợp, dựa trên quy tắc đã biết trước, rồi đối chiếu với tiêu chí nghiệp vụ như assertion và mức trọng yếu giả định. Nhóm không có xác nhận từ chuyên gia kiểm toán độc lập ngoài nhóm, nên đây là điểm giới hạn của dữ liệu hiện tại.
- **Đánh dấu:** `[CẦN THỐNG NHẤT: Master 8.3 và docs/SCHEMA.md mô tả nhãn sinh tự động, còn Excel "Dữ liệu" mục 2 và 4 nói hai thành viên gán nhãn và test ẩn do kiểm toán viên giữ. Chọn một cách trước khi trả lời]`

### Q37. Phần dữ liệu chưa xong thì có ảnh hưởng gì đến kết quả?

- **Người trả lời chính:** AI-2
- **Trả lời:** Có. RevenueAudit-Bench v2 đã sinh xong (4.000 giao dịch, 300 lỗi cài sẵn, nhãn gán tự động lúc cài lỗi; phiên bản và seed ghi trong `manifest.json`), nhưng đây là dữ liệu tổng hợp và chưa có chuyên gia độc lập xác nhận. Vì vậy mọi số đo hiện có chỉ nói về dữ liệu này. OCR trên DocILE chưa có số đo.

### Q38. Hệ thống có sẵn sàng dùng thực tế không?

- **Người trả lời chính:** NV-2
- **Trả lời:** Chưa. Đây là prototype nghiên cứu ở giai đoạn MVP: đã có ứng dụng tương tác và đã chạy thử trên dữ liệu thật của một doanh nghiệp, nhưng chưa tích hợp ERP, chưa đo trên ảnh scan chứng từ thật và chưa có số đo độ đúng trên dữ liệu thật (dữ liệu đó không có nhãn và không có phiếu giao hàng, nên hai trong ba nhóm rule không chạy được trên nó). Lộ trình đưa vào sử dụng thực tế gồm bảo mật, pilot có sự đồng ý và mở rộng mô-đun theo dữ liệu.

---

## Tổng hợp mã thí nghiệm và trạng thái số đo (cập nhật 20/11/2026)

| Mã | Câu hỏi liên quan | Trạng thái |
|---|---|---|
| EXP-OCR | Q3, Q22, Q23, Q35 | Đã đo precision / recall / F1 trên chứng từ tự sinh, một phông và nhiều phông (13/11/2026); chưa chạy DocILE |
| EXP-DOCFLOW | Q3, Q38 | Đã đo luồng chứng từ → OCR → đối chiếu sổ trên 360 ảnh dựng từ dữ liệu |
| EXP-REAL | Q34, Q38 | Đã chạy pipeline trên dữ liệu thật của một doanh nghiệp; không có nhãn nên không có số đo độ đúng |
| EXP-MATCH | Q35 | Đã đo với nhiễu có kiểm soát |
| EXP-RULE | Q4, Q13, Q31, Q35 | Đã đo |
| EXP-ML | Q4, Q14, Q25 | Đã đo trên Bench v2; Online Retail II (nhãn thay thế) đã chạy, xem `docs/results/ml_online_retail.md` |
| EXP-W | Q15, Q31, Q35 | Đã đo |
| EXP-PEN | Q1, Q8 | Đã đo ở hai mức penalty |
| EXP-SAMP-L1 | Q19, Q20 | Đã đo |
| EXP-SAMP-L2 | Q5, Q9, Q10, Q11, Q16, Q17, Q18, Q35 | Đã đo |
| EXP-SCALE | Q10, Q16 | Đã đo |
| EXP-E2E | Q5, Q7, Q39 | Đã đo (20/11/2026), `docs/results/e2e_tradeoff.md` |

Mọi số đo độ đúng là trên dữ liệu tổng hợp RevenueAudit-Bench v2 hoặc chứng từ tự sinh. File nguồn của từng mã ghi ở bảng "Trạng thái thí nghiệm" trong `slide_outline.md`.

*Tổng số câu hỏi: 39. Trong đó có 7 câu từ Phụ lục Master Doc (Q1–Q7). Q39 thêm ngày 20/11/2026, đặt cuối phần B.*
