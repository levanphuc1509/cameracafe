# CameraCafe - Project Context

## Mục tiêu

CameraCafe là ứng dụng web cục bộ giúp quản lý quán cà phê ước tính số khách,
mức độ đông đúc và trạng thái từng bàn từ ảnh hoặc video. Ứng dụng cũng theo dõi
thời gian ngồi theo phiên và hiển thị cảnh báo khi vượt ngưỡng cấu hình.

## Kiến trúc hiện tại

- `app.py`: Flask dashboard và REST API; nhận ảnh/video qua `POST /api/scan`.
- `detector.py`: YOLOv8n chạy CPU, lấy mẫu video mỗi 3 giây, xử lý vùng bàn và
  tạo ảnh kết quả.
- `camera_monitor.py`: đọc luồng IP Webcam/RTSP riêng trên LAN ở nền và phân tích
  mỗi 3 giây.
- `database.py`: lưu lịch sử quét trong SQLite (`cafe_crowd.db`).
- `templates/index.html`: giao diện HTML, JavaScript thuần và Tailwind CSS CDN.
- `tests/`: kiểm tra URL camera, phiên bàn và order theo phiên.
- `requirements.txt`: các dependency Python của ứng dụng.
- `.gitignore`: loại trừ virtualenv, bytecode và ảnh upload/kết quả runtime.
- `tables.json`: cấu hình vùng bàn chuẩn hóa (được tạo khi lưu vùng bàn).
- `static/uploads/`, `static/results/`: tệp đầu vào và ảnh kết quả/preview.

Ứng dụng nhận ảnh JPG/JPEG, PNG, BMP, WEBP, video MP4 và luồng camera HTTP/RTSP
qua địa chỉ IPv4 riêng trong LAN. Trạng thái khách được gắn ẩn danh theo bàn; order
được nhân viên ghi thủ công.

## Môi trường và hiệu năng

- Python 3.12, Flask, PyTorch CPU, Ultralytics, OpenCV và NumPy.
- YOLOv8n chạy với `device="cpu"`, `imgsz=512`, `conf=0.4`; model dùng lại giữa
  các yêu cầu và suy luận được khóa để tránh chạy đồng thời.
- Video được lấy mẫu mỗi 3 giây; số frame phân tích có giới hạn trong
  `detector.py`.
- Cảnh báo bàn vàng sau 45 phút từ order gần nhất (hoặc từ lúc ngồi nếu chưa có
  order); cảnh báo đông khách bắt đầu ở 75% công suất.
- Không lưu dữ liệu nhận diện khuôn mặt; ảnh gốc và ảnh kết quả chỉ phục vụ demo.

## Chạy ứng dụng

Tạo môi trường `.venv`, cài PyTorch CPU cùng các gói trong `requirements.txt`,
sau đó chạy `python app.py` khi đã kích hoạt môi trường. Mở
`http://127.0.0.1:5000`. Xem `README.md` để biết hướng dẫn cài đặt chi tiết.

## Ghi chú giao diện

Tailwind CSS hiện được tải từ CDN để đơn giản hóa ứng dụng demo cục bộ. CDN có
thể in cảnh báo rằng cách này không dành cho production; đây không phải lỗi
JavaScript hay lỗi upload. Nếu triển khai production, nên build CSS tĩnh.
