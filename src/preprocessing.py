"""Các phép tiền xử lý ảnh lá.

Triển khai các bước được cấu hình trong thí nghiệm, chẳng hạn resize, chuyển
không gian màu, CLAHE, chuẩn hóa, khử nhiễu và segmentation HSV. Giữ kích thước,
thứ tự và miền giá trị đầu vào/đầu ra nhất quán giữa train và inference. Các
phép biến đổi học được từ dữ liệu chỉ được fit trên train; kiểm tra ảnh trước/
sau và lưu ví dụ vào results/figures/.
"""
