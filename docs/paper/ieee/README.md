# Bản IEEE của bài báo VietRevAudit

Các file cần tải lên Overleaf (cùng một thư mục): `paper.tex`, `refs.bib`, `fig_ablation.pdf`.

- `paper.tex`: nguồn LaTeX theo mẫu `IEEEtran` chế độ conference. Lớp này tự đặt phông Times 10pt, hai cột, lề và kiểu tiêu đề theo quy định IEEE, nên không chỉnh phông bằng tay.
- `refs.bib`: tài liệu tham khảo, định dạng bằng `IEEEtran.bst` (`\bibliographystyle{IEEEtran}`). Mỗi mục đã được đối chiếu qua tìm kiếm ngày 10/12/2026; chỉ ghi DOI khi tìm được nguồn xác nhận.
- `fig_ablation.pdf`: hình do `make_fig.py` tạo từ `docs/paper/results/`, dùng phông Times New Roman nhúng kiểu TrueType (Type 42), qua được kiểm tra nhúng phông của IEEE PDF eXpress.

## Biên dịch

Trên Overleaf: New Project → Upload Project, chọn ba file trên, Menu → Compiler = pdfLaTeX, Main document = `paper.tex`. Overleaf tự chạy BibTeX.

Cục bộ: `pdflatex paper && bibtex paper && pdflatex paper && pdflatex paper`.

Tên tác giả có dấu tiếng Việt (ễ, ư, ơ…): pdfLaTeX báo lỗi "Unicode character … not set up for use with LaTeX". Có hai cách: đổi Compiler sang **XeLaTeX** (bài tự dùng phông TeX Gyre Termes, bản sao Times có đủ dấu tiếng Việt), hoặc giữ pdfLaTeX và viết tên không dấu (Nguyen Van A), cách nhiều bài IEEE vẫn dùng.

Máy này chưa có LaTeX, nên **bản này chưa được biên dịch thử**. Lần biên dịch đầu có thể còn cảnh báo nhỏ (ví dụ overfull hbox trong bảng); số trang chưa biết chính xác, ước khoảng 9–10 trang.

## Việc tác giả phải làm trước khi nộp

1. Bài không còn chỗ `[TO FILL]`. Đã bỏ mục Practitioner Review, Data and Code Availability và Acknowledgment theo yêu cầu.
2. Chọn hội nghị, xem giới hạn số trang; nếu bị giới hạn 6 trang thì cần rút gọn (đề xuất: chuyển bảng mô hình và mục QAOA sang phụ lục hoặc rút ngắn).
3. Bài đã ghi tên tác giả (Vu The Dien, Bui Nhat Quyet). Nếu hội nghị chấm ẩn danh thì phải tạm thay khối tác giả bằng dòng ẩn danh.
4. Trước khi nộp bản cuối, chạy file PDF qua IEEE PDF eXpress (nếu hội nghị yêu cầu).
5. Văn bản pháp quy đã kiểm tra ngày 10/12/2026: Thông tư 200/2014 áp dụng cho kỳ 2024–2025 mà dữ liệu mô phỏng; từ 01/01/2026 được thay bằng Thông tư 99/2025/TT-BTC. Nghị định 123/2020 đã được sửa bởi Nghị định 70/2025/NĐ-CP (hiệu lực 01/06/2025). Bài đã ghi cả hai.
6. Hồ sơ thống kê đã đổi tên thành `vietrevaudit/profiles/c01_fuel.json` để không lộ tên công ty.
7. Thứ tự nhiệm vụ trong bài: T1 = đối chiếu chứng từ với hóa đơn điện tử, T2 = phát hiện sai sót (script `vietrevaudit/benchmark.py`, `t3_extra.py`, file kết quả `t3_*`), T3 = chọn mẫu có ràng buộc (script `t4_sampling.py`, `t4_random_bitstrings.py`, file kết quả `t4_*`).
