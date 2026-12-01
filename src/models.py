"""Khai báo các mô hình phân loại ảnh.

Các kiến trúc dự kiến: CNN tự xây, ResNet transfer learning và mô hình cải tiến
(ví dụ segmentation/attention). Dùng cùng quy ước đầu ra logits có số chiều
bằng số lớp; lưu ánh xạ lớp và cấu hình kiến trúc cùng checkpoint để inference
không phụ thuộc thứ tự thư mục.
"""
