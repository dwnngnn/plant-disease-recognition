"""Điểm vào Streamlit cho demo nhận diện bệnh cây.

Chạy từ thư mục gốc bằng `streamlit run app/app.py`.
TODO: nạp checkpoint đã chọn, khôi phục class mapping và preprocessing giống
pipeline huấn luyện, nhận ảnh upload, chạy inference và hiển thị kết quả. Báo
lỗi rõ ràng nếu chưa có checkpoint; không trả nhãn giả hoặc confidence mặc định.
"""

import streamlit as st


st.set_page_config(page_title="Nhận diện bệnh cây", page_icon="🌿")
st.title("Nhận diện bệnh cây trồng")
st.info(
    "Giao diện khung đã sẵn sàng. Hãy huấn luyện mô hình, đặt checkpoint vào "
    "`models/` và hoàn thiện pipeline inference trước khi sử dụng dự đoán."
)
