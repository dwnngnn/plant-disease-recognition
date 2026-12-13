# Đánh giá tổng quan dự án — Plant Disease Recognition

## Phạm vi và cách đánh giá

Tài liệu này rà soát toàn bộ repo hiện có: dữ liệu và tiền xử lý, mã huấn luyện và đánh giá, notebook cùng các kết quả đã lưu, Grad-CAM, kiểm tra độ bền vững, ứng dụng Streamlit và tài liệu dự án. Đây là đánh giá tĩnh dựa trên source và artifact hiện có; trong lần rà soát này không chạy lại notebook, huấn luyện mô hình, khởi chạy ứng dụng hay chạy bộ kiểm thử tự động.

## Nhận xét chung

Repo đã có một prototype đầu-cuối để phân loại 15 nhóm lá trong PlantVillage: dữ liệu được chia thành các tập train/validation/test, các module PyTorch có thể tái sử dụng, checkpoint CNN và ResNet đã huấn luyện, artifact đánh giá và phân tích, cùng ứng dụng Streamlit hỗ trợ tải ảnh và xem lịch sử. Bằng chứng định lượng tốt nhất hiện có là kết quả trên 3.094 ảnh test đã lưu: cả hai mô hình đều đạt accuracy trên 98%, trong đó checkpoint ResNet có kết quả cao hơn.

Dự án phù hợp cho trình diễn học phần và các thử nghiệm có kiểm soát tiếp theo. Không nên xem điểm số trên test hiện tại là mức hiệu quả dự kiến với mọi ảnh chụp thực tế: tập test lấy từ cùng nguồn PlantVillage và điều kiện ảnh hẹp hơn môi trường ngoài đồng ruộng. Baseline học máy truyền thống hiện đã chạy và có artifact, nhưng đạt macro-F1 thấp hơn đáng kể so với CNN/ResNet. Ứng dụng còn có lỗi đã xác nhận khi phân tích tên một số lớp Tomato. Một số tài liệu dự án vẫn mô tả kế hoạch notebook và mô hình cũ; notebook so sánh tổng hợp cần chạy lại để đưa baseline mới vào bảng.

## Thành phần và bằng chứng hiện có

| Hạng mục | Hiện trạng | Nhận xét |
|---|---|---|
| Dữ liệu | `data/splits/` có thư mục `train`, `val`, `test` cùng các file CSV manifest. Tài liệu bàn giao dữ liệu ghi nhận 20.624 ảnh đã làm sạch thuộc 15 lớp, chia theo tỷ lệ 70/15/15. | Việc tách riêng xử lý dữ liệu khỏi mã mô hình khá rõ ràng. Dữ liệu bị Git bỏ qua nên cần cung cấp riêng khi clone repo mới. |
| Tiền xử lý | `src/preprocessing.py`, `src/dataset.py`, `src/dataloader.py` và `src/augmentation.py` triển khai chuẩn bị ảnh, chuẩn hóa, nạp dữ liệu và tăng cường dữ liệu khi train. | Luồng train và inference ghi kích thước ảnh cùng thông tin chuẩn hóa vào checkpoint; inference đọc các thiết lập này từ checkpoint. |
| Mô hình và huấn luyện | `src/models.py`, `src/train.py`, `src/optimization.py`, `src/pipeline.py`, `src/checkpoint.py`; có checkpoint SimpleCNN và `resnet18_improved` trong `checkpoints/`. | Có mã huấn luyện dùng lại được và metadata trong checkpoint. Nên lấy tên thí nghiệm và thiết lập hiện tại làm căn cứ thay cho kế hoạch cũ trong `MODEL.md`. |
| Đánh giá | Có metric và dự đoán test cho SimpleCNN/ResNet; SimpleCNN có thêm confusion matrix, metric theo lớp, cặp nhầm lẫn, trường hợp dự đoán sai và tốc độ. Notebook 03 đã tạo metric validation/test, confusion matrix và cache đặc trưng cho baseline truyền thống. | Có kết quả tổng hợp, nhưng artifact chi tiết của CNN/ResNet chưa đồng đều; bảng so sánh tổng hợp hiện chưa được tái tạo sau khi có baseline. |
| Giải thích mô hình | Có `src/gradcam.py`, `notebooks/07_gradcam.ipynb` và kết quả trong `results/gradcam/`. | Đã có quy trình và nơi lưu ảnh Grad-CAM. Heatmap cho thấy vùng ảnh mô hình chú ý, nhưng không chứng minh quan hệ nhân quả về sinh học hay bệnh học. |
| Độ bền vững | Có `notebooks/08_robustness_ablation.ipynb` và metric biến đổi ảnh/ablation tiền xử lý cho ResNet. | Phân tích độ nhạy hữu ích nhưng mới có cho một mô hình; chưa phải so sánh robustness giữa các mô hình hoặc kiểm định độc lập trên ảnh thực địa. |
| Ứng dụng | `app/app.py` có tải ảnh, chọn mô hình, xem kết quả và lưu lịch sử cục bộ bằng SQLite. `README.md` hướng dẫn chạy ứng dụng. | Có giao diện thực tế để demo. Cần sửa cách hiển thị thông tin lớp và trình bày kết quả như dự đoán của mô hình, không phải chẩn đoán xác định. |
| Tài liệu | Có `README.md`, `report/DATA_PIPELINE_HANDOFF.md` và `report/MODEL.md`. | Tài liệu bàn giao dữ liệu khá chi tiết, nhưng `MODEL.md` còn tên đường dẫn, notebook, mô hình và trạng thái chạy cũ, không khớp artifact hiện tại. |

## Kết quả mô hình trên tập test

Các giá trị dưới đây được đọc từ artifact đã lưu. CNN và ResNet được đánh giá trên 3.094 ảnh test, benchmark trên NVIDIA GeForce RTX 2050, batch size 1, 20 lượt warm-up, 100 lượt đo, bật AMP. Baseline cổ điển được chọn bằng macro-F1 validation rồi đánh giá trên cùng 3.094 ảnh test.

| Mô hình | Accuracy | Macro precision | Macro recall | Macro-F1 | Độ trễ / ảnh | Tốc độ | Kích thước checkpoint |
|---|---:|---:|---:|---:|---:|---:|---:|
| SimpleCNN | 98,84% | 98,92% | 98,75% | 98,83% | 1,63 ms | 612,58 ảnh/giây | 4,53 MiB |
| Improved ResNet18 | 99,64% | 99,70% | 99,62% | 99,66% | 4,09 ms | 244,65 ảnh/giây | 128,13 MiB |
| Baseline LinearSVC (HOG + màu + LBP) | 70,62% | 63,88% | 64,69% | 64,16% | 0,005 ms* | 192.740 ảnh/giây* | — |

Trên tập test này, ResNet18 cao hơn SimpleCNN khoảng 0,81 điểm phần trăm accuracy và 0,83 điểm macro-F1. SimpleCNN nhanh hơn khoảng 2,5 lần trong benchmark batch 1 đã lưu, checkpoint cũng nhỏ hơn khoảng 28 lần. Tốc độ phụ thuộc phần cứng và môi trường chạy. Đây không phải phép so sánh chỉ thay đổi một yếu tố: hai checkpoint khác kiến trúc, chuẩn hóa và chiến lược huấn luyện (ResNet có class weighting và label smoothing). Vì vậy bảng này giúp so sánh hai cấu hình đã lưu, nhưng không xác định riêng yếu tố nào tạo ra chênh lệch metric.

Baseline được chọn theo validation (accuracy 70,56%, macro-F1 64,52%). Metric test cho thấy đặc trưng thủ công hiện kém đáng kể so với hai mạng tích chập trên bộ dữ liệu này. Số đo có dấu * chỉ tính `predict` trên ma trận đặc trưng đã trích xuất, không tính giải mã ảnh và trích xuất HOG/màu/LBP; do đó không thể so trực tiếp với độ trễ CNN/ResNet. Ngoài ra, `LinearSVC_combined_C1.0` mất khoảng 677 giây để fit trên cấu hình hiện tại, nên thời gian huấn luyện của baseline vẫn là điểm cần tối ưu nếu cần chạy lặp thường xuyên.

Các F1 theo lớp thấp nhất trong artifact là khoảng 94,59% cho SimpleCNN trên `Tomato_Early_blight`, và 98,58% cho ResNet18 trên `Tomato__Target_Spot` (kế tiếp là 98,65% trên `Tomato_Early_blight`). Lớp `Potato___healthy` chỉ có 23 ảnh test, nên điểm hoàn hảo của lớp này có ít mẫu hỗ trợ hơn đáng kể so với các lớp có hàng trăm ảnh.

## Độ bền vững và tiền xử lý

Artifact robustness hiện có chỉ đánh giá checkpoint Improved ResNet18. Trên ảnh test nguyên bản, accuracy là 99,64% và macro-F1 là 99,66%. Với các biến đổi tổng hợp được lưu trong cấu hình thí nghiệm:

| Điều kiện | Accuracy | Macro-F1 |
|---|---:|---:|
| Gaussian blur, kernel 5 | 99,16% | 99,17% |
| Gaussian blur, kernel 9 | 93,73% | 92,90% |
| Làm tối, factor 0.50 | 98,19% | 98,26% |
| Gaussian noise, sigma 10 | 98,51% | 98,59% |
| Gaussian noise, sigma 25 | 46,86% | 50,63% |
| Xoay, ±15° | 99,48–99,58% | 99,46–99,57% |
| Xoay, ±30° | 99,06–99,26% | 99,03–99,23% |

Kết quả cho thấy mô hình chịu được các góc xoay đã thử và thay đổi ánh sáng ở mức vừa phải, nhưng suy giảm mạnh khi ảnh có nhiễu tổng hợp lớn hoặc mờ nhiều. Những kết quả này chưa chứng minh mô hình hoạt động tốt với khác biệt camera thực tế, nền phức tạp, nhiều lá trong ảnh, giai đoạn bệnh không có trong tập dữ liệu hoặc ảnh chụp ngoài đồng. Tham số mức nhiễu là cấu hình của thí nghiệm, không nên diễn giải trực tiếp thành một điều kiện camera ngoài đời cụ thể.

Ablation tiền xử lý tại thời điểm inference ghi nhận baseline accuracy/F1 là 99,64%/99,66%; Gaussian blur (kernel 5) là 99,26%/99,24%; CLAHE là 95,73%/96,37%; và Gaussian blur kết hợp CLAHE là 95,44%/95,42%. Đây là phép thử biến đổi ảnh lúc inference, không phải ablation của tăng cường dữ liệu lúc train, kiến trúc hay attention. Vì phân tích dùng cùng tập test với kết quả chính, nên xem đây là chẩn đoán mô tả; không dùng nó để tinh chỉnh mô hình rồi tiếp tục gọi tập này là test cuối cùng chưa từng đụng đến.

## Rà soát ứng dụng và lỗi đã xác nhận

Ứng dụng chấp nhận JPG/JPEG/PNG/WEBP tối đa 10 MB, nạp checkpoint qua các tiện ích inference dùng chung, hiển thị dự đoán và độ tin cậy, đồng thời lưu lịch sử dự đoán cùng ảnh tải lên trong `results/app_history.sqlite3`. Database cục bộ được loại khỏi Git bằng `.gitignore`.

Có lỗi không khớp quy tắc tách nhãn trong `app/app.py`: hàm `_disease_details()` chỉ tách tên lớp theo `___`, trong khi một số tên lớp hợp lệ dùng dấu gạch dưới đơn, gồm `Tomato_healthy`, `Tomato_Early_blight` và `Tomato_Bacterial_spot`. Với các nhãn này, ứng dụng xem toàn bộ chuỗi là tên cây, để trống tên tình trạng và không nhận ra `Tomato_healthy` là lớp khỏe mạnh. Nhãn dự đoán và confidence có thể vẫn đúng, nhưng thông tin cây, trạng thái và hướng dẫn kèm theo có thể gây hiểu nhầm. Cần sửa cách tách theo đúng quy ước tên lớp thực tế, tốt nhất là dùng ánh xạ lớp tường minh.

Ứng dụng hiện đưa ra hướng dẫn chung, không phải phác đồ riêng cho từng bệnh. Điều này phù hợp với bằng chứng hiện có của bộ phân loại; không nên trình bày kết quả như chẩn đoán xác định hoặc đề xuất xử lý cụ thể khi chưa có nguồn hướng dẫn được kiểm chứng riêng.

