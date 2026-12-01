"""Đánh giá mô hình trên validation/test và các bộ robustness.

Tính accuracy, precision, recall, F1 (micro/macro/weighted khi phù hợp),
confusion matrix và FPS/latency. Truyền rõ thứ tự class names để metric theo
lớp và ma trận nhầm lẫn không bị lệch. Lưu metric dạng CSV/JSON trong
results/metrics/ và hình trong results/confusion_matrix/.
"""
