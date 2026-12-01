"""Đánh giá trên validation/test và các bộ robustness.

Tính accuracy, precision, recall, F1 (macro/weighted khi phù hợp), confusion
matrix và FPS/latency. Truyền class names theo đúng thứ tự; lưu metric CSV/JSON
trong results/metrics/ và hình trong results/confusion_matrix/.
"""
