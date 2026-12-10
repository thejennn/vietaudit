# Datasheet cho VietRevAudit v3.0 (theo khung Gebru và cộng sự, "Datasheets for Datasets")

## Mục đích
- **Tạo ra để làm gì:** có một benchmark công khai cho bài toán phát hiện sai sót doanh thu trong kiểm toán tài chính ở bối cảnh Việt Nam (hóa đơn điện tử, VAT 8%/10%/5%, sổ cái theo Thông tư 200). Các bộ công khai hiện có hoặc là giao dịch ngân hàng (PaySim), sổ cái ERP nước ngoài, hoặc là ảnh chứng từ không có sổ cái.
- **Dùng cho:** nghiên cứu phương pháp phát hiện bất thường, đọc chứng từ, ghép chứng từ với sổ và chọn mẫu kiểm toán.

## Thành phần
- 6 công ty giả lập (C01–C06), 5 ngành (nhiên liệu, phân phối, sản xuất, xây dựng, dược), hai năm 2024–2025.
- Bảng: `companies, customers, invoices, lines, deliveries, ledger, payments, ground_truth, doc_tamper`, cùng `manifest.json`.
- Quy mô: S ≈ 36 nghìn hóa đơn (773 sai sót); M ≈ 366 nghìn hóa đơn (9.066 sai sót). Bộ sinh có hỗ trợ bản L (khoảng 3,6 triệu hóa đơn) nhưng chưa chạy kiểm chứng nên chưa phát hành.
- **Nhãn:** 12 loại sai sót x 3 mức khó (L1 lộ rõ, L2 che một phần, L3 ngụy trang), mỗi nhãn kèm cơ sở dẫn liệu, phương thức chứng cứ cần để phát hiện và số tiền sai lệch giả định. Có thêm 6 kiểu "ca khó hợp lệ" (hard negative) có hình dạng giống sai sót nhưng đúng.
- **Chia tập:** `train`/`val` (công ty trong phân phối, năm 2024), `test_temporal` (cùng công ty, năm 2025), `test_company` (hai công ty chưa thấy, một cùng ngành với công ty đã thấy, một ngành mới).
- Toàn bộ dữ liệu là **tổng hợp**: tên doanh nghiệp, mã số thuế (đúng chữ số kiểm tra nhưng ngẫu nhiên) và số hóa đơn đều được sinh. Không có bản ghi nào sao chép từ dữ liệu thật.

## Quy trình thu thập
- Bộ sinh `vietrevaudit/generate.py` lấy mẫu số tiền, tháng, thứ trong tuần, tỷ trọng bán lẻ, hóa đơn điều chỉnh và độ tập trung khách hàng từ **hồ sơ thống kê** `profiles/c01_fuel.json`. Hồ sơ này trích từ sổ hóa đơn bán ra năm 2025 của một doanh nghiệp bán lẻ/bán buôn xăng dầu Việt Nam, được phép dùng cho mục đích nghiên cứu. Cần xác nhận bằng văn bản trước khi công bố bài.
- Hồ sơ chỉ gồm histogram và tỷ lệ có cộng nhiễu Laplace (epsilon = 1 cho mỗi thống kê, bỏ ô có dưới 10 bản ghi). **Đây không phải bảo đảm riêng tư vi phân chặt chẽ.** Số thống kê khoảng 20; ngưỡng k_min dùng đếm thô nên phụ thuộc dữ liệu; một số giá trị chỉ làm tròn chứ chưa thêm nhiễu (số khách, chữ số đầu Benford, số thanh toán trung bình mỗi khách).
- Bốn ngành còn lại là biến thể tham số của hồ sơ nhiên liệu theo hiểu biết nghiệp vụ (dịch phân phối số tiền, đổi mùa vụ, điều khoản thanh toán), **không được hiệu chỉnh bằng dữ liệu thật**.
- Sai sót được tiêm sau khi sinh, ground truth ghi tại lúc tiêm.

## Tiền xử lý
- Sau khi sinh và tiêm, `finalize` đánh lại số hóa đơn tăng dần theo ngày trong từng ký hiệu và xáo trộn mã định danh, để thứ tự sinh không lộ nhãn.

## Cách dùng
- **Nên:** so sánh phương pháp phát hiện bất thường, ablation theo phương thức chứng cứ, kiểm tra khái quát hóa sang công ty/năm chưa thấy.
- **Không nên:** kết luận về tỷ lệ sai sót thực tế của doanh nghiệp Việt Nam (tỷ lệ 3% là tham số do người tạo chọn); đưa hệ thống huấn luyện trên bộ này vào kiểm toán thật mà chưa kiểm chứng trên dữ liệu thật; suy luận về một doanh nghiệp cụ thể.

## Hạn chế đã biết
1. Một nguồn dữ liệu thật duy nhất, một ngành. Độ giống thật chỉ đo được cho ngành nhiên liệu.
2. Bộ phân loại LightGBM vẫn phân biệt được bản ghi tổng hợp với bản ghi thật (AUC khoảng 0,84 trên đặc trưng từng bản ghi, gần 1,0 khi thêm tần suất khách hàng), dù mô hình tuyến tính trên đặc trưng bản ghi thì không (AUC khoảng 0,50). Chưa thể nói là "không phân biệt được".
3. Loại sai sót và mức khó do nhóm tác giả thiết kế, chưa được kiểm toán viên độc lập xác nhận.
4. Bộ luật baseline được viết khi đã biết cách tiêm lỗi, nên điểm số của nó là cận trên lạc quan, không phản ánh năng lực thực.
5. Chỉ gồm doanh thu và công nợ phải thu; không có chi phí, hàng tồn kho.
6. Ảnh chứng từ chỉ có hóa đơn, được dựng khi chạy `t1_docs.py`, chưa phát hành kèm ảnh.

## Phân phối và bảo trì
- Giấy phép đề xuất: CC BY 4.0 cho dữ liệu, MIT cho mã. Lưu trên kho công khai (Hugging Face hoặc Zenodo), kèm mã nguồn để tái lập từ seed.
- Dữ liệu thật không được phân phối và không có đường dẫn nào tới nó.
