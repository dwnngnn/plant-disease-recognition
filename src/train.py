"""Vòng lặp huấn luyện và lưu checkpoint.

Triển khai train/validation loop, optimizer, scheduler (nếu dùng), early
stopping và lưu checkpoint tốt nhất theo metric validation đã chọn. Ghi loss,
metric, seed, cấu hình và thời gian chạy; không chọn mô hình dựa trên test.
"""
