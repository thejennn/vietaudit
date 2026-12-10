# Kịch bản nói — Mở đầu (~90 giây) và Kết luận (~60 giây)

**Đội:** KTVAI (AQ2026-233) · Pitch Chung kết AI-Quantum Challenge 2026, 10/11/2026

## Nguồn tham chiếu

- `Revenue_Receivables_Audit_AI-Quantum_MasterDocument_v4.md`: mục 1 (bài toán), 3 (người dùng), 6 (vai trò QAOA), 7 (benchmark), 13 (câu chuyện pitch 1 phút)
- `AUDIT_AI_v2.xlsx`: sheet "Tóm Tắt" (câu mô tả chính thức, mục 5), "Mô phỏng" (kịch bản Công ty ABC, minh họa)
- `Untitled.pdf` (phân công: NV-1 mở đầu và vấn đề, NV-2 chốt kịch bản minh họa)
- `docs/pitch/slide_outline.md` (slide 1–3 và 13 tương ứng với hai đoạn này)

## Quy ước dùng từ

- Thành viên nhóm gọi là "nhóm chúng em" hoặc "thành viên nhóm". Không gọi thành viên là "kiểm toán viên" (Luật Kiểm toán độc lập 2011: danh xưng này dành cho người được cấp phép).
- "Kiểm toán viên" chỉ dùng khi nói về người dùng của hệ thống (persona), ví dụ "kiểm toán viên độc lập".
- Số liệu trong kịch bản minh họa (10.000 giao dịch, 20 mẫu, 92/100) phải nói rõ là kịch bản minh họa. Không nói như kết quả đo.

---

## A. Mở đầu — khoảng 90 giây (NV-1)

*Người nói: thành viên NV-1. Có thể nhìn khán giả khi đọc hai câu hỏi đầu.*

> Kính thưa Ban giám khảo, các bạn thân mến.
>
> Hãy hình dung bạn là một kiểm toán viên độc lập đang kiểm toán một doanh nghiệp có hàng nghìn giao dịch bán hàng trong một năm. Mỗi giao dịch phải ghép từ hợp đồng, đơn hàng, phiếu giao hàng, hóa đơn, bút toán và công nợ. Trong một kịch bản minh họa mà nhóm em xây dựng, thời gian của bạn chỉ đủ để kiểm tra chi tiết khoảng hai mươi giao dịch.
>
> Vậy chọn hai mươi giao dịch nào? Và làm sao biết giao dịch nào bị ghi sai kỳ, thiếu bằng chứng giao hàng, hay bị ghi trùng?
>
> Đó là bài toán nhóm em chọn: phần hành doanh thu và phải thu khách hàng. Đây là phần hành ảnh hưởng trực tiếp đến doanh thu, lợi nhuận và thuế. Khối lượng giao dịch lớn. Và chuỗi chứng từ rất rõ, đi từ hợp đồng, giao hàng, hóa đơn đến công nợ, nên rất phù hợp để kiểm tra từng bước.
>
> Nhóm em xây dựng Revenue & Receivables Audit AI–Quantum. Hệ thống đọc chứng từ, ghép thành chuỗi bằng chứng, phát hiện ba loại ngoại lệ, chấm điểm rủi ro. Phần chọn mẫu kiểm toán được thử nghiệm bằng QAOA, chạy mô phỏng trên máy tính cổ điển, để so sánh với các phương pháp tối ưu truyền thống.
>
> Ngay từ đầu, nhóm em muốn nói rõ hai điều. Thứ nhất, hệ thống không kết luận gian lận. Thứ hai, hệ thống không thay thế xét đoán nghề nghiệp của kiểm toán viên. Nó chỉ giúp người kiểm toán biết nên xem giao dịch nào, vì sao cần xem, và cần xem bằng chứng gì.
>
> Sau đây, nhóm em xin trình bày cách hệ thống hoạt động.

*Thời lượng ước tính: khoảng 220 từ, khoảng 85–95 giây ở tốc độ nói bình thường.*

**Ghi chú khi nói:**
- Câu "chọn hai mươi giao dịch nào" là câu dẫn để chuyển sang slide 2 và slide 3.
- Không đọc con số 10.000 trong phần mở đầu nếu thời gian gấp. Nếu bỏ, cũng bỏ luôn câu "hai mươi giao dịch" và đổi thành "chỉ đủ thời gian để kiểm tra một phần nhỏ".
- Tránh các từ tuyên bố vượt trội. Nếu BGK hỏi về lượng tử, trả lời bằng nội dung mô phỏng trong `qa_bank.md`.

---

## B. Kết luận — khoảng 60 giây (NV-1)

*Người nói: thành viên NV-1. Slide 13 hiển thị ba ý trên màn hình.*

> Kính thưa Ban giám khảo, để tóm tắt, nhóm em muốn Ban giám khảo nhớ ba điều.
>
> Thứ nhất, hệ thống ghép các chứng từ rời rạc thành một chuỗi bằng chứng cho từng giao dịch doanh thu. Thay vì mở từng file riêng lẻ, kiểm toán viên thấy được bằng chứng nào có, bằng chứng nào thiếu, và sai lệch nằm ở đâu.
>
> Thứ hai, nhóm em đưa bài toán chọn mẫu kiểm toán vào dạng QUBO và thử nghiệm QAOA chạy mô phỏng, đối chiếu với Greedy và ILP. Điều nhóm em đo là khoảng cách chất lượng nghiệm và sự đánh đổi giữa các phương pháp. Nhóm em không kết luận rằng phương pháp lượng tử vượt trội ở quy mô hiện tại. Với bài toán lớn hơn, nhiều ràng buộc hơn, đây là hướng cần được đánh giá tiếp.
>
> Thứ ba, AI cảnh báo, kiểm toán viên kết luận. Đây là nguyên tắc nhóm em giữ xuyên suốt dự án.
>
> Nhóm em xin nói thẳng về số đo, tất cả trên dữ liệu tổng hợp. Khi chọn 100 mẫu trên 4.000 giao dịch có cài sẵn 300 lỗi, chọn theo điểm rủi ro đưa được 96 giao dịch lỗi vào mẫu, so với 20 của MUS và 6 của chọn ngẫu nhiên. QAOA mô phỏng cho nghiệm gần tối ưu với 8 đến 12 ứng viên, nhưng với 20 ứng viên vẫn vi phạm ràng buộc trong khoảng một phần năm số lần chạy.
>
> Nhóm em xin cảm ơn Ban tổ chức và Ban giám khảo đã lắng nghe. Nhóm em sẵn sàng trả lời câu hỏi.

*Thời lượng ước tính: khoảng 205 từ, khoảng 75–85 giây (đoạn số đo dài hơn câu giữ chỗ cũ khoảng 55 từ).*

**Ghi chú khi nói:**
- Số trong đoạn số đo lấy từ EXP-SAMP-L1 (`data/processed/sampling_large.csv`) và EXP-SAMP-L2 (`docs/results/phase5_qaoa_sampling.md`, cấu hình ứng viên rút từ toàn bộ 4.000 giao dịch: 2/9 bài vi phạm ở n = 20). Cập nhật 12/11/2026.
- Nếu thiếu thời gian, chỉ đọc câu về 96 giao dịch lỗi và bỏ câu về QAOA; không đổi con số.
- MUS trong thí nghiệm là bản đơn giản (xác suất chọn tỷ lệ với giá trị). Nếu BGK hỏi, xem `qa_bank.md` câu Q19 và Q20.
- OCR trên DocILE và trên ảnh scan hóa đơn thật chưa có số đo; nếu bị hỏi, dùng câu Q34 trong `qa_bank.md`. OCR trên chứng từ tự sinh (`docs/results/ocr_bench_v3.md`), luồng chứng từ đối chiếu sổ (`docs/results/docflow_real_data.md`), ghép chứng từ và học máy (`docs/results/matching_ml_eval.md`) đã có số đo.

---

## C. Ghi chú về hai câu quan trọng cần nhớ

- **Không khẳng định vượt trội:** Với bài toán 8–20 ứng viên, ILP là nghiệm tham chiếu. Mục tiêu của QAOA là đo khoảng cách và trade-off (Master 6.3, 7.3).
- **Không nói kết quả chưa đo:** Mọi số liệu về OCR, matching, phát hiện lỗi, optimality gap phải lấy từ thí nghiệm đã chạy (bảng "Trạng thái thí nghiệm" trong `slide_outline.md`). Phần chưa có số thì nói thẳng là chưa đo (`qa_bank.md`, câu Q34).
