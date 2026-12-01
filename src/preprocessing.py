"""Các phép tiền xử lý ảnh lá.

Triển khai resize, chuyển không gian màu, CLAHE, chuẩn hóa, khử nhiễu và/hoặc
segmentation HSV theo cấu hình thí nghiệm. Giữ thứ tự và miền giá trị nhất
quán giữa train và inference; chỉ fit các phép biến đổi học được trên train.
"""
