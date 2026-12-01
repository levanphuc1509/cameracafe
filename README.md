# CameraCafe

Ứng dụng Flask cục bộ dùng YOLOv8n để phân tích mức độ đông đúc của quán cà phê
từ ảnh/video, theo dõi trạng thái các bàn và thời gian ngồi. Hỗ trợ cấu hình vùng
bàn, cảnh báo ngồi quá lâu và lưu lịch sử quét bằng SQLite.

## Công nghệ

- Python, Flask và SQLite
- YOLOv8n (Ultralytics), OpenCV và NumPy
- HTML, JavaScript thuần và Tailwind CSS CDN

## Cài đặt và chạy

Yêu cầu Python 3.12 và PowerShell. Trong thư mục dự án:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python app.py
```

Mở [http://127.0.0.1:5000](http://127.0.0.1:5000). Model `yolov8n.pt` đã có
trong dự án. Lần chạy đầu tiên có thể mất thêm thời gian để khởi tạo model.
Nếu PowerShell chặn kích hoạt venv, chạy trực tiếp
`.venv\Scripts\python.exe app.py`.

## Sử dụng

1. Chọn ảnh JPG/JPEG, PNG, BMP, WEBP hoặc video MP4 rồi bấm **Quét & Phân tích**.
2. Tùy chỉnh sức chứa và ngưỡng cảnh báo trước khi quét.
3. Nếu cần theo dõi từng bàn, mở **Vẽ vùng bàn (ROI)**, chọn ảnh để làm nền,
   vẽ các vùng bàn và lưu cấu hình.
4. Xem kết quả, trạng thái bàn và lịch sử ngay trên dashboard.

## Camera điện thoại và theo dõi order

1. Cài ứng dụng **IP Webcam** trên điện thoại Android, kết nối điện thoại và máy
   chạy CameraCafe vào cùng Wi-Fi, rồi chọn **Start server** trong ứng dụng.
2. Nhập địa chỉ video mà IP Webcam hiển thị, thường có dạng
   `http://192.168.1.50:8080/video`, rồi bấm **Kết nối**. Flask lấy luồng từ
   camera và phân tích một frame mỗi 3 giây; không cần tải video lên liên tục.
3. Để xem từng bàn, vẽ và lưu vùng bàn trước khi kết nối camera. Đổi vùng bàn thì
   ngắt camera, lưu cấu hình mới rồi kết nối lại.
4. Khi camera đang chạy, quản lý nhập món đã gọi ngay trong thẻ bàn. Cảnh báo
   chuyển vàng khi bàn có khách đã 45 phút chưa có order mới; nếu chưa ghi order
   nào, thời gian được tính từ lúc bắt đầu phiên ngồi.

URL camera chỉ chấp nhận địa chỉ IPv4 riêng trong mạng LAN. Tình trạng khách
được gắn với vùng bàn ẩn danh, không nhận diện khuôn mặt. Khi công suất đạt 75%,
dashboard hiện cảnh báo để quản lý chủ động điều phối; hệ thống không tự từ chối
khách. Trạng thái và cảnh báo hiển thị trên dashboard, chưa gửi qua Telegram hay
kênh ngoài.

Video và camera được lấy mẫu mỗi 3 giây để giảm tải CPU. Model chạy trên CPU với
`imgsz=512` và `conf=0.4`. Tailwind CSS được tải từ CDN nên cần Internet để hiển
thị đúng kiểu dáng; cảnh báo CDN về production không ảnh hưởng chức năng quét.

## Cấu trúc chính

```text
app.py                  Flask server và REST API
detector.py             YOLOv8n, xử lý ảnh/video và theo dõi bàn
camera_monitor.py       Kết nối và lấy mẫu camera trong mạng LAN
database.py             Lưu lịch sử quét bằng SQLite
templates/index.html    Dashboard và luồng upload
requirements.txt        Dependency Python
tables.json             Cấu hình vùng bàn (tạo khi lưu)
static/uploads/         Ảnh/video đầu vào và preview
static/results/         Ảnh phân tích
tests/                  Kiểm thử logic camera và phiên bàn
```
