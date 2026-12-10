# VietRevAudit: kế hoạch bài báo dataset (NeurIPS Datasets & Benchmarks 2027)

Chốt với người dùng ngày 09/12/2026:
- Hội nghị đích: NeurIPS D&B 2027, hạn nộp dự kiến khoảng tháng 5–6/2027.
- Dữ liệu thật công ty C01 chỉ dùng thống kê tổng hợp để hiệu chỉnh và kiểm chứng, không phát hành bản ghi nào.
- Phạm vi đa phương thức: chứng từ (ảnh/PDF) + sổ cái + nhãn sai sót.
- Có 2–5 kiểm toán viên tham gia đánh giá.

## Câu hỏi nghiên cứu
1. Có thể sinh dữ liệu kiểm toán doanh thu đa phương thức đủ giống dữ liệu thật để dùng làm benchmark mà không làm lộ dữ liệu khách hàng không?
2. Các phương pháp hiện có (rule, ML dạng bảng, mô hình đọc tài liệu, LLM) phát hiện được những loại sai sót nào, và hiệu năng giảm bao nhiêu khi lỗi đổi biến thể hoặc đổi kỳ?

## Đóng góp
- **C1. Dataset**: 3 quy mô S/M/L (khoảng 10k / 100k / 1M giao dịch), nhiều công ty giả lập thuộc nhiều ngành và nhiều năm.
- **C2. Phân loại sai sót** khoảng 12 loại, gắn với cơ sở dẫn liệu theo VSA 315/240, mỗi loại có 3 mức khó (sơ đồ ở dưới).
- **C3. Bộ sinh dữ liệu hiệu chỉnh theo dữ liệu thật**, có đo mức rò rỉ riêng tư (DCR, membership inference).
- **C4. Bốn tác vụ có baseline**: T1 trích xuất trường chứng từ, T2 ghép chứng từ với sổ, T3 phát hiện sai sót (giao dịch/khách hàng), T4 chọn mẫu kiểm toán có ràng buộc.
- **C5. Kiểm chứng**: so thống kê với dữ liệu thật và nghiên cứu với kiểm toán viên (phân biệt thật/tổng hợp, đánh giá độ hợp lý của sai sót).

## Phân loại sai sót (bản nháp)
| Mã | Mô tả | Cơ sở dẫn liệu | Phương thức để phát hiện |
|---|---|---|---|
| CUT-01 | Ghi doanh thu sai kỳ (giao hàng kỳ sau) | Đúng kỳ | sổ + phiếu giao |
| CUT-02 | Đẩy doanh thu cuối năm rồi đảo đầu năm sau | Đúng kỳ, Phát sinh | sổ đa kỳ |
| EXI-01 | Hóa đơn không có giao hàng | Phát sinh | sổ + phiếu giao |
| EXI-02 | Khách hàng ma (mới, không thanh toán) | Phát sinh | sổ + công nợ |
| DUP-01 | Ghi trùng hóa đơn | Phát sinh | sổ |
| ACC-01 | Sai số tiền giữa hóa đơn và sổ | Chính xác | chứng từ + sổ |
| ACC-02 | Sai đơn giá hoặc số lượng trên chứng từ | Chính xác | chứng từ |
| ACC-03 | Sai thuế suất VAT | Chính xác | chứng từ |
| CLS-01 | Ghi nhầm tài khoản (511 với 711/3387) | Phân loại | sổ |
| REL-01 | Bán cho bên liên quan với giá bất thường | Trình bày | sổ + danh mục khách |
| DOC-01 | Chứng từ bị sửa (số tiền/ngày) | Phát sinh, Chính xác | ảnh |
| ROT-01 | Xoay vòng hóa đơn hoặc credit note sau kỳ | Phát sinh | sổ đa kỳ + công nợ |

Mức khó: L1 lộ rõ, L2 bị che một phần (dưới ngưỡng trọng yếu, ngày sát kỳ), L3 có ngụy trang (chứng từ khớp nhau nhưng sai về kinh tế).

## Các giai đoạn
| # | Việc | Ra gì | Mốc |
|---|---|---|---|
| P0 | Tổng quan tài liệu: các dataset kiểm toán/gian lận (PaySim, ERP fraud của Schreyer, DocILE, CORD, Vi-receipt), xác định khoảng trống | `related_work.md` | 01/2027 |
| P1 | Trích hồ sơ thống kê công ty C01 (chỉ số tổng hợp, có làm nhiễu DP) | `real_profile.json` | 01/2027 |
| P2 | Bộ sinh v3: nhiều công ty, nhiều năm, hiệu chỉnh theo P1 | `revenue_audit/data/gen_v3/` | 02/2027 |
| P3 | Cài 12 loại sai sót, 3 mức khó, chia OOD | ground truth v3 | 02/2027 |
| P4 | Dựng chứng từ đa phương thức: PDF/ảnh từ giao dịch, nhiễu chụp, sửa ảnh cho DOC-01 | ảnh + nhãn trường | 03/2027 |
| P5 | Kiểm chứng độ thật: thống kê, C2ST, DCR; nghiên cứu với kiểm toán viên | `fidelity_report.md` | 03–04/2027 |
| P6 | Baseline cho T1–T4 (rule, LightGBM, GNN, LayoutLM/VLM, LLM, ILP/QAOA) | bảng kết quả | 04/2027 |
| P7 | Datasheet, Croissant metadata, giấy phép CC BY 4.0, host (HF/Zenodo), viết bài | bản thảo | 05/2027 |

## Nghiên cứu với kiểm toán viên (2–5 người)
- Bài A, phân biệt thật/tổng hợp: 100 cặp giao dịch hoặc bút toán đã ẩn danh hiển thị, chấm thang 1–5. Dữ liệu thật chỉ hiển thị cục bộ, không lưu ra ngoài.
- Bài B, độ hợp lý của sai sót: mỗi loại lỗi lấy 10 mẫu, chuyên gia chấm mức hợp lý và mức khó.
- Đo độ đồng thuận giữa người chấm (Krippendorff α). Cần mẫu đồng ý tham gia.

## Rủi ro
- Phản biện chê dữ liệu tổng hợp: giảm bằng C3/C5 và thí nghiệm "train trên tổng hợp, test trên dữ liệu thật", báo cáo tổng hợp số liệu trên công ty C01 cho REV-DUP và ghép chứng từ.
- Rò rỉ riêng tư: chỉ dùng thống kê đã làm nhiễu, công bố kết quả DCR.
- Thiếu tài nguyên tính toán cho bản L: sinh dữ liệu theo luồng, baseline chạy trên S/M.
