"""Đọc dữ liệu và tạo các split cho dự án.

Hướng dẫn triển khai:
- Đọc các thư mục lớp trong data/raw/PlantVillage hoặc các CSV trong data/splits/.
- Kiểm tra file tồn tại, nhãn hợp lệ, lớp nhất quán và ảnh trùng trước khi train.
- Tạo train/val/test theo seed cố định; tách ảnh gốc trước mọi augmentation.
- Nếu cùng một lá/cây có nhiều ảnh, nhóm theo plant/image group để tránh leakage.
- Khi tích hợp PyTorch, cung cấp Dataset/DataLoader với transform chỉ áp dụng
  augmentation cho train; validation/test dùng preprocessing xác định.
- Lưu CSV có cột path,label và ghi rõ quy ước đường dẫn tương đối.
"""
