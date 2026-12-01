"""Augmentation dùng trong giai đoạn huấn luyện.

Chỉ áp dụng ngẫu nhiên cho train (không áp dụng vào validation/test). Chọn các
biến đổi hợp lý với ảnh lá như lật, xoay nhỏ, crop, thay đổi sáng/tương phản;
không biến đổi quá mức làm đổi đặc trưng bệnh. Lưu cấu hình và seed để tái lập.
"""
