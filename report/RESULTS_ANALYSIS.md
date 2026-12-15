# 4. PHÂN TÍCH KẾT QUẢ THỰC NGHIỆM

Tài liệu này định nghĩa khung phân tích định lượng và nhận xét kết quả cho hai mô hình **`SimpleCNN`** và **`ResNet-18 Improved`** dựa trực tiếp trên 5 file dữ liệu kết quả dưới `results/metrics/` (`training_history.csv`, `training_summary.json`, `evaluation_metrics.json`, `classification_report.txt`, `performance_metrics.json`).

> **Trạng thái dữ liệu:** Do bộ checkpoint và kết quả cũ đã được xóa để chạy huấn luyện lại trên mã nguồn đã tinh giản, hiện **chưa có số liệu thực nghiệm mới**. Các mục nhận xét định lượng bên dưới sẽ được điền trực tiếp từ 5 file kết quả sau khi chạy xong `03_cnn.ipynb` và `04_resnet.ipynb` — tuyệt đối không suy đoán hoặc điền số liệu chưa kiểm chứng.

---

## 4.1. Phân tích quá trình hội tụ & huấn luyện
*(Nguồn: `results/metrics/training/training_history.csv` & `training_summary.json`)*

- **`SimpleCNN` (`max_epochs=50`, `patience=7`):**
  - Đánh giá tốc độ giảm của `train_loss`, `val_loss` và tốc độ tăng của `train_accuracy`, `val_accuracy` khi huấn luyện từ đầu.
  - Xác định `best_epoch`, epoch dừng sớm do Early Stopping và tổng thời gian huấn luyện (`training_time_seconds`).
- **`ResNet-18 Improved` (`max_epochs=15`, `patience=5`):**
  - Đánh giá tốc độ hội tụ nhanh ở các epoch đầu nhờ trọng số pretrained ImageNet và lịch giảm LR mượt `CosineAnnealingLR`.
  - **Lưu ý kỹ thuật khi đọc Loss:** Vì `ResNet-18 Improved` sử dụng `label_smoothing = 0.05`, hàm mất mát có ngưỡng sàn dương (không tiệm cận `0` như CrossEntropy thường). Do đó chỉ đánh giá xu hướng giảm nội bộ của chính `ResNet-18`, **không so sánh trực tiếp trị số loss tuyệt đối giữa hai mô hình**.

---

## 4.2. Phân tích Overfitting / Underfitting & Khả năng tổng quát hóa
*(Nguồn: đối chiếu `training_history.csv`, `training_summary.json` và `evaluation_metrics.json`)*

1. **Khoảng cách Train – Validation tại `best_epoch`:** Nếu `|train_accuracy - val_accuracy|` nhỏ (`< 1%`) và `val_loss` không tăng đột biến ở các epoch cuối → mô hình không bị overfitting nặng nhờ `TrainAugmenter`, `Dropout`, `weight_decay` và `Early Stopping`.
2. **Khoảng cách Validation – Test:** Đối chiếu `best_validation_accuracy` / `best_validation_macro_f1` với `accuracy` / `macro_f1` trên `3.094` ảnh Test độc lập để xác nhận mô hình tổng quát hóa ổn định sang dữ liệu chưa từng thấy.

---

## 4.3. Phân tích hiệu năng phân loại tổng thể & theo từng lớp
*(Nguồn: `results/metrics/evaluation/evaluation_metrics.json` & `classification_report.txt`)*

- **Tổng thể:** So sánh `accuracy`, `macro_precision`, `macro_recall`, `macro_f1`, `weighted_f1`; đối chiếu `macro_f1` với `weighted_f1` để kiểm tra tính công bằng trên các lớp ít mẫu. Quy đổi chênh lệch độ chính xác sang **số ảnh dự đoán sai thực tế** trên `3.094` mẫu Test ($\text{số lỗi} \approx \text{round}((1 - \text{accuracy}) \times 3094)$).
- **Theo từng lớp (`classification_report.txt`):**
  - Ghi nhận các lớp đạt `F1 ≈ 1.000` (kèm lưu ý thống kê đối với lớp ít mẫu như `Potato___healthy` có `support = 23`).
  - Phân tích các lớp có F1 thấp nhất (thường thuộc nhóm bệnh đốm lá trên cà chua có triệu chứng gần giống nhau như `Tomato_Early_blight`, `Tomato_Late_blight`, `Tomato__Target_Spot`, `Tomato_Septoria_leaf_spot`), phân biệt lỗi do `Precision` thấp hay `Recall` thấp.

---

## 4.4. Phân tích đánh đổi Độ chính xác – Tốc độ – Tài nguyên
*(Nguồn: `results/metrics/performance/performance_metrics.json`)*

- Đối chiếu trực tiếp giữa hai mô hình trên cùng điều kiện `benchmark_conditions` (`batch_size=1`, `224×224`, cùng thiết bị):
  - **Quy mô:** `SimpleCNN` (`392.751` tham số) nhẹ hơn `~28,5×` so với `ResNet-18 Improved` (`11.184.207` tham số); đối chiếu `model_size_mb` thực tế của 2 file `.pth`.
  - **Tốc độ:** Đối chiếu `inference_time_ms_per_image`, `fps` và `training_time_seconds` để nhận xét tính phù hợp khi triển khai thực tế trên ứng dụng Streamlit (`app/app.py`).

---

## 4.5. Nhận xét bối cảnh dữ liệu & giới hạn thực nghiệm

1. **Bối cảnh độ chính xác cao trên PlantVillage (nếu đạt `99.x%` hoặc có lớp `Precision = 1.0000`):** Ảnh PlantVillage được chụp trong điều kiện phòng thí nghiệm (1 lá đơn đặt phẳng trên nền trơn, ánh sáng ổn định), nên độ chính xác cao là kết quả bình thường và nhất quán với các công trình công bố trên cùng bộ dữ liệu; tuy nhiên **không đồng nghĩa** mô hình sẽ giữ nguyên mức điểm này trên ảnh chụp ngoài đồng ruộng thực tế (nền phức tạp, nhiều lá chồng lấp, ánh sáng thay đổi).
2. **Giới hạn kiểm tra trùng lặp:** Quy trình chia tập đã loại ảnh trùng byte 100% bằng mã băm MD5 (`train ∩ val ∩ test = 0`), nhưng chưa kiểm tra các ảnh gần trùng (*near-duplicates*) có thể tồn tại trong PlantVillage gốc.
3. **Giới hạn đánh giá cải tiến:** Vì không thực hiện Ablation Study tách riêng từng kỹ thuật, kết quả phản ánh hiệu quả tổng thể của tổ hợp cải tiến trên `ResNet-18 Improved` so với `SimpleCNN`.
