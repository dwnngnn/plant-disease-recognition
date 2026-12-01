"""Tạo bản đồ Grad-CAM cho mô hình CNN.

Chọn layer convolution phù hợp với kiến trúc, giữ đúng preprocessing của mô
hình, và hiển thị ảnh gốc cùng heatmap/overlay. Kiểm tra ví dụ dự đoán đúng lẫn
sai; ghi nhãn thật, nhãn dự đoán và confidence. Lưu ảnh vào results/gradcam/.
"""
