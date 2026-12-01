"""Augmentation cho tập huấn luyện.

Chỉ áp dụng ngẫu nhiên trên train, không áp dụng lên validation/test. Có thể thử
lật, xoay nhỏ, crop và điều chỉnh sáng/tương phản; tránh biến đổi làm mất triệu
chứng bệnh. Ghi cấu hình và seed để tái lập.
"""
