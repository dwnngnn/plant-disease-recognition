"""Đọc dữ liệu và tạo các split cho dự án.

Triển khai:
- Đọc thư mục lớp trong data/raw/PlantVillage hoặc CSV trong data/splits/.
- Kiểm tra file, nhãn, lớp và ảnh trùng trước khi huấn luyện.
- Tạo train/val/test theo seed cố định, tách ảnh gốc trước augmentation.
- Nếu cùng lá/cây có nhiều ảnh, nhóm theo plant/image group để tránh leakage.
- Cung cấp Dataset/DataLoader; augmentation chỉ áp dụng cho train.
- Lưu CSV có cột path,label và quy ước đường dẫn tương đối rõ ràng.
"""
