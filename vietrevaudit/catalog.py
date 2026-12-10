"""Danh mục ngành, mặt hàng và tên doanh nghiệp tổng hợp cho VietRevAudit.

Ngành `fuel` được neo trực tiếp vào hồ sơ thống kê thật (profiles/c01_fuel.json). Các ngành
khác là biến thể tham số của hồ sơ đó (dịch phân phối số tiền, đổi mùa vụ, đổi độ trễ giao hàng và
điều khoản thanh toán) theo hiểu biết nghiệp vụ; điều này được ghi rõ trong datasheet.

Thuế suất: 10% chuẩn, 8% là mức giảm theo các nghị quyết giảm thuế GTGT 2022-2025 (không áp dụng
cho một số nhóm hàng, ví dụ sản phẩm hóa chất, kim loại), 5% cho thuốc/thiết bị y tế.
"""
from __future__ import annotations

# (tên, đơn vị, đơn giá cơ sở VNĐ, thuế suất chuẩn, được giảm còn 8%?)
PRODUCTS = {
    "fuel": [
        ("Xăng RON 95-III", "Lít", 23_500, 10, True),
        ("Xăng E5 RON 92-II", "Lít", 22_300, 10, True),
        ("Dầu DO 0,05S-II", "Lít", 20_600, 10, True),
        ("Dầu hỏa 2-K", "Lít", 20_900, 10, True),
        ("Dầu nhờn động cơ 4T", "Can", 115_000, 10, False),
        ("Dầu thủy lực AW68", "Phuy", 6_900_000, 10, False),
    ],
    "distribution": [
        ("Nước giải khát có ga 330ml", "Thùng", 185_000, 10, True),
        ("Mì ăn liền gói 75g", "Thùng", 112_000, 10, True),
        ("Sữa tiệt trùng 180ml", "Thùng", 336_000, 10, True),
        ("Dầu ăn đậu nành 5L", "Bình", 189_000, 10, True),
        ("Nước rửa chén 3,6kg", "Can", 98_000, 10, False),
        ("Bột giặt 6kg", "Túi", 245_000, 10, False),
    ],
    "manufacturing": [
        ("Ống nhựa HDPE D110", "Mét", 182_000, 10, True),
        ("Hạt nhựa PP tái sinh", "Kg", 28_500, 10, False),
        ("Thùng nhựa công nghiệp 120L", "Cái", 640_000, 10, True),
        ("Pallet nhựa 1200x1000", "Cái", 1_150_000, 10, True),
        ("Màng PE quấn pallet", "Cuộn", 265_000, 10, False),
    ],
    "construction": [
        ("Xi măng PCB40", "Tấn", 1_420_000, 10, True),
        ("Thép cuộn CB240 D8", "Kg", 15_600, 10, False),
        ("Thép thanh vằn CB400 D16", "Kg", 15_900, 10, False),
        ("Cát vàng xây dựng", "M3", 420_000, 10, True),
        ("Gạch tuynel 2 lỗ", "Viên", 1_250, 10, True),
        ("Bê tông thương phẩm M300", "M3", 1_350_000, 10, True),
    ],
    "pharma": [
        ("Paracetamol 500mg hộp 10 vỉ", "Hộp", 38_000, 5, False),
        ("Amoxicillin 500mg hộp 10 vỉ", "Hộp", 72_000, 5, False),
        ("Vitamin C 1000mg tuýp 20 viên", "Tuýp", 45_000, 5, False),
        ("Khẩu trang y tế 4 lớp", "Hộp", 42_000, 5, False),
        ("Nước muối sinh lý 500ml", "Chai", 9_500, 5, False),
        ("Máy đo huyết áp điện tử", "Cái", 790_000, 5, False),
    ],
}

# Biến thể tham số so với hồ sơ thật (ngành fuel = hồ sơ gốc).
#   amount_shift: dịch log10 số tiền; amount_scale: co giãn độ rộng phân phối log
#   month_weights: None = dùng hồ sơ; lag: khoảng (min, max) ngày từ giao hàng tới hóa đơn
#   terms: điều khoản thanh toán (ngày); credit_share: tỷ lệ hóa đơn điều chỉnh/trả hàng tự nhiên
INDUSTRIES = {
    "fuel": dict(amount_shift=0.0, amount_scale=1.0, month_weights=None, retail_share=None,
                 lag=(0, 1), terms=(15, 30), credit_share=None, unpaid=0.04,
                 max_lines=1, reduced_share="profile", round_total="profile"),
    "distribution": dict(amount_shift=-0.2, amount_scale=0.8,
                         month_weights=[11, 6, 7, 7, 8, 8, 8, 8, 8, 8, 9, 12], retail_share=0.0,
                         lag=(0, 2), terms=(30, 45), credit_share=0.05, unpaid=0.05, max_lines=3, reduced_share=None, round_total=0.05),
    "manufacturing": dict(amount_shift=0.7, amount_scale=0.9,
                          month_weights=[7, 5, 8, 8, 8, 8, 8, 8, 9, 10, 10, 11], retail_share=0.0,
                          lag=(0, 3), terms=(30, 60), credit_share=0.03, unpaid=0.05, max_lines=3, reduced_share=None, round_total=0.02),
    "construction": dict(amount_shift=1.0, amount_scale=1.1,
                         month_weights=[7, 4, 8, 9, 9, 9, 8, 8, 8, 9, 10, 11], retail_share=0.0,
                         lag=(0, 5), terms=(45, 90), credit_share=0.03, unpaid=0.08, max_lines=2, reduced_share=None, round_total=0.1),
    "pharma": dict(amount_shift=0.1, amount_scale=0.8,
                   month_weights=[9, 8, 8, 8, 8, 8, 8, 8, 8, 8, 9, 10], retail_share=0.1,
                   lag=(0, 2), terms=(30, 30), credit_share=0.04, unpaid=0.03, max_lines=3, reduced_share=None, round_total=0.02),
}

FORMS = ["CÔNG TY TNHH", "CÔNG TY CỔ PHẦN", "CÔNG TY TNHH MTV", "DOANH NGHIỆP TƯ NHÂN", "HỢP TÁC XÃ"]
SECTOR_WORDS = {
    "fuel": ["VẬN TẢI", "XÂY DỰNG", "THỦY SẢN", "CƠ KHÍ", "LOGISTICS", "NÔNG NGHIỆP", "KHAI THÁC ĐÁ"],
    "distribution": ["THƯƠNG MẠI", "BÁN LẺ", "SIÊU THỊ", "TẠP HÓA", "PHÂN PHỐI", "DỊCH VỤ ĂN UỐNG"],
    "manufacturing": ["SẢN XUẤT", "BAO BÌ", "THỰC PHẨM", "HÓA CHẤT", "CÔNG NGHIỆP", "KHO VẬN"],
    "construction": ["XÂY DỰNG", "ĐẦU TƯ XÂY DỰNG", "HẠ TẦNG", "BÊ TÔNG", "KIẾN TRÚC", "CÔNG TRÌNH"],
    "pharma": ["DƯỢC PHẨM", "NHÀ THUỐC", "THIẾT BỊ Y TẾ", "PHÒNG KHÁM", "Y DƯỢC"],
}
BRAND_SYLL = ["AN", "BÌNH", "PHÁT", "THỊNH", "HƯNG", "MINH", "TÂN", "PHÚ", "ĐẠI", "VIỆT", "HÒA", "THÀNH",
              "LỘC", "KHANG", "NAM", "HẢI", "SƠN", "TRƯỜNG", "QUANG", "TIẾN", "ĐỨC", "HOÀNG", "LONG", "PHƯƠNG"]
PLACES = ["HÀ NỘI", "BA VÌ", "SƠN TÂY", "HẢI PHÒNG", "BẮC NINH", "THANH HÓA", "NGHỆ AN", "ĐÀ NẴNG",
          "QUẢNG NAM", "BÌNH DƯƠNG", "ĐỒNG NAI", "LONG AN", "CẦN THƠ", "VĨNH PHÚC", "PHÚ THỌ", "HÒA BÌNH"]
REGIONS = {"HÀ NỘI": "Bắc", "BA VÌ": "Bắc", "SƠN TÂY": "Bắc", "HẢI PHÒNG": "Bắc", "BẮC NINH": "Bắc",
           "VĨNH PHÚC": "Bắc", "PHÚ THỌ": "Bắc", "HÒA BÌNH": "Bắc", "THANH HÓA": "Trung", "NGHỆ AN": "Trung",
           "ĐÀ NẴNG": "Trung", "QUẢNG NAM": "Trung", "BÌNH DƯƠNG": "Nam", "ĐỒNG NAI": "Nam",
           "LONG AN": "Nam", "CẦN THƠ": "Nam"}
SELLERS = {
    "fuel": "CÔNG TY TNHH XĂNG DẦU HỒNG LĨNH",
    "distribution": "CÔNG TY CỔ PHẦN PHÂN PHỐI SAO MAI",
    "manufacturing": "CÔNG TY CỔ PHẦN NHỰA KIM PHÁT",
    "construction": "CÔNG TY TNHH VẬT LIỆU XÂY DỰNG TRƯỜNG AN",
    "pharma": "CÔNG TY CỔ PHẦN DƯỢC PHẨM BẢO CHÂU",
}
ASSET_DISPOSALS = ["Thanh lý xe tải Hino 8 tấn đã qua sử dụng", "Thanh lý máy phát điện 250KVA cũ",
                   "Thanh lý xe nâng Komatsu 2,5 tấn", "Bán phế liệu sắt thép thu hồi"]


def mst_check_digit(first9: str) -> int | None:
    """Chữ số kiểm tra của mã số thuế 10 số (trọng số 31,29,23,19,17,13,7,5,3)."""
    w = (31, 29, 23, 19, 17, 13, 7, 5, 3)
    r = 10 - sum(int(c) * k for c, k in zip(first9, w)) % 11
    return None if r == 10 else (r % 10 if r < 10 else None)


def valid_mst(mst: str) -> bool:
    if not (isinstance(mst, str) and len(mst) >= 10 and mst[:10].isdigit()):
        return False
    return mst_check_digit(mst[:9]) == int(mst[9])
