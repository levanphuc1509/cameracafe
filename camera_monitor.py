"""
camera_monitor.py - Hệ thống giám sát camera trực tiếp đa luồng (24-60 FPS) & theo dõi biến động vùng bàn.

Kiến trúc 3 tác vụ song song (Decoupled Producer-Consumer Pipeline):
  1. Capture & Stream Render Thread (24-60 FPS):
     - Đọc khung hình liên tục từ IP Webcam / RTSP trên mạng LAN (hoặc webcam cục bộ).
     - Kết hợp vị trí nội suy mượt từ PersonTracker và đồng hồ thời gian thực từ TableTracker
       để vẽ overlay vùng bàn + khung người trực tiếp ở tốc độ gốc của camera.
     - Mã hoá MJPEG phát luồng trực tiếp qua `/api/camera/stream` (độ trễ cực thấp).
  2. AI Detection & Motion Gating Thread (20-28 FPS):
     - Luôn lấy khung hình mới nhất (Latest-Frame Queue = 1, không xếp hàng gây trễ).
     - Kết hợp phát hiện chuyển động khung hình (Frame Differencing Motion Check) với
       mạng YOLOv8n đã fuse lớp để duy trì nhận diện liên tục tốc độ cao và tiết kiệm CPU
       khi khung cảnh hoàn toàn đứng yên.
  3. Real-time Change & Event Logger:
     - Phát hiện tức thì các sự kiện thay đổi trong khu vực:
       + Khách mới vào bàn (`table_occupied`)
       + Thay đổi số lượng người tại bàn (`table_count_changed`)
       + Khách rời đi, bàn trống trở lại kèm tổng thời gian đã ngồi (`table_freed`)
       + Biến động tổng số người trong khu vực (`area_count_changed`)
"""

from collections import deque
from datetime import datetime
import ipaddress
import logging
import socket
import threading
import time
from urllib.parse import urlsplit

import cv2
import numpy as np

import detector

LOGGER = logging.getLogger(__name__)
PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),   # Tailscale / CGNAT LAN
    ipaddress.ip_network("169.254.0.0/16"),  # Link-local ad-hoc Wi-Fi
)

STREAM_MAX_WIDTH = 960          # Chuẩn hoá chiều ngang khung stream để mượt trên Wi-Fi LAN
JPEG_STREAM_QUALITY = 80        # Cân bằng độ nét và băng thông cho 24-30 FPS MJPEG
MAX_EVENT_LOGS = 80             # Số sự kiện thay đổi gần nhất giữ trong bộ nhớ


def _is_direct_local_route(ip_str, port=8080):
    """
    Kiểm tra xem một địa chỉ IPv4 (ví dụ IP 4G hiển thị trên điện thoại đang phát Hotspot cho PC)
    có kết nối trực tiếp qua mạng cục bộ / Hotspot của máy hay không.
    Khi điện thoại phát Hotspot, điện thoại vừa có IP LAN (VD 10.176.228.222) vừa hiển thị IP 4G
    (VD 135.226.x.x) trên màn hình app IP Webcam và định tuyến trực tiếp trên điện thoại đó.
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((ip_str, port or 8080))
            local_ip = ipaddress.ip_address(s.getsockname()[0])
            return any(local_ip in net for net in PRIVATE_NETWORKS)
    except OSError:
        return False


def validate_stream_url(value):
    """
    Chuẩn hoá & kiểm tra nguồn camera:
      - Chỉ số webcam cục bộ ('0', '1', '2') hoặc chuỗi để trống -> mặc định '0'.
      - URL HTTP/HTTPS/RTSP của camera điện thoại trên Wi-Fi LAN hoặc điện thoại phát Hotspot 4G/5G.
      - Tự động bổ sung 'http://' và '/video' nếu người dùng chỉ dán địa chỉ gốc IP Webcam.
    """
    if isinstance(value, int) and 0 <= value <= 4:
        return str(value)
    if value is None or (isinstance(value, str) and not value.strip()):
        return "0"
    if not isinstance(value, str):
        raise ValueError("Vui lòng nhập địa chỉ camera hợp lệ.")
    if len(value) > 512:
        raise ValueError("URL camera quá dài.")

    cleaned = value.strip()
    if cleaned in {"0", "1", "2"}:
        return cleaned

    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"

    try:
        parsed = urlsplit(cleaned)
        host = (parsed.hostname or "").strip()
        port = parsed.port
    except ValueError:
        raise ValueError(
            f"Cú pháp URL '{value}' không hợp lệ. Ví dụ đúng: http://10.176.228.222:8080/video"
        )

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https", "rtsp"} or parsed.fragment or (port is not None and not 1 <= port <= 65535):
        raise ValueError("Chỉ hỗ trợ giao thức HTTP, HTTPS hoặc RTSP hợp lệ.")

    if not host.endswith(".local"):
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            raise ValueError(
                f"Địa chỉ '{host}' không phải IPv4 hợp lệ."
            )
        if address.version != 4 or address.is_loopback or address.is_multicast or address.is_unspecified:
            raise ValueError("Địa chỉ IPv4 camera không hợp lệ.")

        is_private = any(address in network for network in PRIVATE_NETWORKS)
        # Cho phép IP 4G của chính chiếc điện thoại đang phát Hotspot nếu cổng được mở trên cổng cụ thể (VD :8080, :4747)
        is_hotspot_phone_ip = (port is not None and port >= 1024 and _is_direct_local_route(host, port))
        if not (is_private or is_hotspot_phone_ip):
            raise ValueError(
                f"Chỉ hỗ trợ IP camera trong mạng Wi-Fi/Hotspot riêng (IP '{host}' không hợp lệ)."
            )

    if scheme in {"http", "https"} and parsed.path in {"", "/"} and not parsed.query:
        cleaned = cleaned.rstrip("/") + "/video"

    return cleaned


class LiveCameraMonitor:
    def __init__(self):
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)

        self._capture_thread = None
        self._ai_thread = None
        self._stop_event = None

        self._raw_frame = None          # Khung hình gốc mới nhất (dùng cho AI & chụp ảnh vẽ bàn)
        self._raw_frame_seq = 0
        self._raw_jpeg = None           # Ảnh gốc sạch (không đè nhãn) để vẽ vùng bàn trực tiếp
        self._annotated_jpeg = None     # Ảnh đã vẽ vùng bàn + khung người phát MJPEG
        self._annotated_seq = 0

        self._person_tracker = detector.PersonTracker(
            max_missing_sec=0.75,
            iou_threshold=0.2,
            smooth_alpha=0.68,
        )
        self._tracker = None            # TableTracker
        self._tables = []
        self._max_capacity = detector.DEFAULT_MAX_CAPACITY

        self._session_started = {}      # table_id -> "HH:MM:SS" hoặc "YYYY-MM-DD HH:MM:SS"
        self._session_numbers = {}      # table_id -> int
        self._prev_table_occupied = {}  # table_id -> bool
        self._prev_table_counts = {}    # table_id -> int
        self._prev_table_seated = {}    # table_id -> str (seated_time gần nhất trước khi rời bàn)
        self._last_checked_out = {}     # table_id -> {"left_at", "last_duration"}
        self._prev_area_count = None

        self._events = deque(maxlen=MAX_EVENT_LOGS)
        self._rotation = 0              # 0, 90, 180, 270 (độ xoay chiều kim đồng hồ)
        self._auto_landscape = True     # Tự xoay ngang nếu luồng điện thoại gửi khung dọc (h > w)
        self._stream_fps = 0.0
        self._ai_fps = 0.0
        self._avg_conf = 0.0
        self._state = self._empty_state()

    @staticmethod
    def _empty_state():
        return {
            "state": "stopped",
            "camera_url": None,
            "connection_status": "Camera chưa kết nối",
            "error": None,
            "last_frame_at": None,
            "stream_fps": 0.0,
            "ai_fps": 0.0,
            "avg_confidence": 0.0,
            "rotation": 0,
            "auto_landscape": True,
            "person_count": 0,
            "max_capacity": detector.DEFAULT_MAX_CAPACITY,
            "occupancy_rate": 0.0,
            "status": "Chưa có dữ liệu",
            "status_level": "low",
            "tables": [],
            "events": [],
        }

    def _push_event_locked(self, event_type, message, table_id=None):
        now_str = datetime.now().strftime("%H:%M:%S")
        self._events.appendleft(
            {
                "time": now_str,
                "type": event_type,
                "table_id": table_id,
                "message": message,
            }
        )

    def snapshot(self):
        """Trả về báo cáo trạng thái camera, bàn (đồng hồ cập nhật từng giây) và nhật ký sự kiện."""
        now_epoch = time.time()
        with self._lock:
            state = dict(self._state)
            has_live_thread = self._capture_thread is not None and self._capture_thread.is_alive()
            if self._tracker is not None and state["state"] == "running" and has_live_thread:
                live_rows = self._tracker.current_rows(now_epoch)
                enriched = []
                for row in live_rows:
                    tid = row["id"]
                    row_copy = dict(row)
                    row_copy["session_started_at"] = (
                        self._session_started.get(tid) if row_copy["occupied"] else None
                    )
                    last_out = self._last_checked_out.get(tid)
                    row_copy["last_left_at"] = last_out["left_at"] if last_out else None
                    row_copy["last_duration"] = last_out["last_duration"] if last_out else None
                    enriched.append(row_copy)
                state["tables"] = enriched
            else:
                state["tables"] = [dict(table) for table in self._state["tables"]]
            state["events"] = list(self._events)
            return state

    def latest_frame(self):
        """Trả về khung hình đã vẽ nhận diện mới nhất (JPEG bytes)."""
        with self._lock:
            return self._annotated_jpeg

    def latest_raw_frame(self):
        """Trả về khung hình gốc sạch mới nhất từ camera để người dùng vẽ/căn chỉnh bàn trực tiếp."""
        with self._lock:
            if self._raw_frame is not None:
                ok, buf = cv2.imencode(".jpg", self._raw_frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    self._raw_jpeg = buf.tobytes()
            return self._raw_jpeg

    def stream_frames(self):
        """
        Generator phát luồng video MJPEG liên tục 24-60 FPS tới trình duyệt.
        Sử dụng Condition Variable để đẩy frame ngay khi vừa render xong (0ms polling delay).
        """
        last_seq = -1
        while True:
            with self._frame_cond:
                if self._state["state"] in {"stopped", "error"} and self._annotated_jpeg is None:
                    break
                if self._annotated_seq == last_seq:
                    self._frame_cond.wait(timeout=0.5)
                if self._state["state"] in {"stopped", "error"} and self._annotated_seq == last_seq:
                    break
                if self._annotated_jpeg is None or self._annotated_seq == last_seq:
                    continue
                frame_bytes = self._annotated_jpeg
                last_seq = self._annotated_seq

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-store\r\n\r\n" + frame_bytes + b"\r\n"
            )

    def update_tables(self, tables):
        """
        Cập nhật cấu hình vùng bàn trực tiếp ngay khi camera đang chạy (Hot-Reload ROI)
        mà không cần ngắt kết nối luồng video.
        """
        normalized = detector.normalize_tables(tables)
        with self._lock:
            self._tables = normalized
            table_ids = [t["id"] for t in normalized]
            if self._tracker is not None:
                self._tracker.sync_tables(table_ids)
            else:
                self._tracker = detector.TableTracker(table_ids, detector.TABLE_GRACE_LIVE_SEC)

            valid_set = set(table_ids)
            for store in (
                self._session_started,
                self._session_numbers,
                self._prev_table_occupied,
                self._prev_table_counts,
                self._prev_table_seated,
                self._last_checked_out,
            ):
                for key in list(store.keys()):
                    if key not in valid_set:
                        del store[key]

            if self._state["state"] == "running":
                self._push_event_locked(
                    "config_updated",
                    f"Đã cập nhật trực tiếp cấu hình {len(normalized)} vùng bàn trên camera.",
                )
        return normalized

    def update_capacity(self, max_capacity):
        if max_capacity <= 0:
            raise ValueError("Sức chứa tối đa phải lớn hơn 0.")
        with self._lock:
            self._max_capacity = max_capacity
            self._state["max_capacity"] = max_capacity

    def set_orientation(self, rotation=None, auto_landscape=None):
        """
        Xoay hướng khung hình camera trực tiếp (0, 90, 180, 270 độ) hoặc bật/tắt tự xoay ngang 16:9.
        Xoay trước khi chạy AI để mạng YOLOv8n nhận diện người đứng thẳng chính xác nhất.
        """
        with self._lock:
            if rotation is not None:
                rot = int(rotation) % 360
                if rot not in {0, 90, 180, 270}:
                    raise ValueError("Góc xoay chỉ nhận 0, 90, 180 hoặc 270 độ.")
                self._rotation = rot
            if auto_landscape is not None:
                self._auto_landscape = bool(auto_landscape)
            self._person_tracker.reset()
            self._state["rotation"] = self._rotation
            self._state["auto_landscape"] = self._auto_landscape
            return {
                "rotation": self._rotation,
                "auto_landscape": self._auto_landscape,
            }

    def _orient_frame(self, frame):
        with self._lock:
            rot = self._rotation
            auto_land = self._auto_landscape

        h, w = frame.shape[:2]
        # Nếu khung từ điện thoại bị dọc (Portrait h > w) và bật auto_landscape -> tự xoay ngang
        if auto_land and h > w and rot == 0:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rot == 180:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif rot == 270:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def reset_table_timers(self):
        with self._lock:
            if self._tracker is not None:
                self._tracker = detector.TableTracker(
                    [table["id"] for table in self._tables],
                    detector.TABLE_GRACE_LIVE_SEC,
                )
            self._person_tracker.reset()
            self._session_started.clear()
            self._session_numbers.clear()
            self._prev_table_occupied.clear()
            self._prev_table_counts.clear()
            self._prev_table_seated.clear()
            self._last_checked_out.clear()
            self._events.clear()
            self._push_event_locked("reset", "Đã đặt lại bộ đếm thời gian và nhật ký khu vực.")

    def start(self, url, max_capacity, tables):
        url = validate_stream_url(url)
        if max_capacity <= 0:
            raise ValueError("Sức chứa tối đa phải lớn hơn 0.")
        normalized_tables = detector.normalize_tables(tables)

        with self._lock:
            if self._capture_thread and self._capture_thread.is_alive():
                raise RuntimeError("Camera đang chạy hoặc đang kết nối.")

            self._stop_event = threading.Event()
            self._tables = normalized_tables
            self._max_capacity = max_capacity
            self._person_tracker.reset()
            self._tracker = detector.TableTracker(
                [table["id"] for table in normalized_tables],
                detector.TABLE_GRACE_LIVE_SEC,
            )

            self._raw_frame = None
            self._raw_frame_seq = 0
            self._raw_jpeg = None
            self._annotated_jpeg = None
            self._annotated_seq = 0

            self._session_started.clear()
            self._session_numbers.clear()
            self._prev_table_occupied.clear()
            self._prev_table_counts.clear()
            self._prev_table_seated.clear()
            self._last_checked_out.clear()
            self._prev_area_count = None
            self._events.clear()
            self._stream_fps = 0.0
            self._ai_fps = 0.0
            self._avg_conf = 0.0

            self._state = self._empty_state()
            self._state.update(
                {
                    "state": "connecting",
                    "camera_url": url,
                    "connection_status": "Đang kết nối luồng camera...",
                    "max_capacity": max_capacity,
                    "rotation": self._rotation,
                    "auto_landscape": self._auto_landscape,
                }
            )
            self._push_event_locked("camera_connecting", f"Đang kết nối tới camera ({url})...")

            self._capture_thread = threading.Thread(
                target=self._capture_and_render_loop,
                args=(url, self._stop_event),
                name="cameracafe-capture-stream",
                daemon=True,
            )
            self._ai_thread = threading.Thread(
                target=self._ai_inference_loop,
                args=(self._stop_event,),
                name="cameracafe-ai-worker",
                daemon=True,
            )
            self._capture_thread.start()
            self._ai_thread.start()
            return dict(self._state)

    def stop(self):
        with self._frame_cond:
            if self._capture_thread and self._capture_thread.is_alive():
                self._stop_event.set()
                self._state["state"] = "stopping"
                self._state["connection_status"] = "Đang dừng camera..."
            else:
                self._state["state"] = "stopped"
                self._state["connection_status"] = "Camera đã ngắt kết nối"
            self._frame_cond.notify_all()
            return dict(self._state)

    def _set_connection_state(self, state, message):
        with self._frame_cond:
            self._state["state"] = state
            self._state["connection_status"] = message
            self._frame_cond.notify_all()

    @staticmethod
    def _open_capture(url):
        if url in {"0", "1", "2"}:
            cap = cv2.VideoCapture(int(url))
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap = cv2.VideoCapture(
            url,
            cv2.CAP_FFMPEG,
            [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                5000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                5000,
            ],
        )
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _capture_and_render_loop(self, url, stop_event):
        """
        Luồng 1: Đọc khung hình ở tốc độ gốc của camera (24-60 FPS) và vẽ overlay mượt mà
        không bị nghẽn bởi thời gian chạy mạng nơ-ron YOLOv8n.
        """
        try:
            while not stop_event.is_set():
                capture = self._open_capture(url)
                try:
                    if not capture.isOpened():
                        self._set_connection_state(
                            "reconnecting", "Không mở được luồng camera; đang thử lại..."
                        )
                        stop_event.wait(2.0)
                        continue

                    with self._lock:
                        self._state["state"] = "running"
                        self._state["connection_status"] = "Đang quét trực tiếp liên tục"
                        self._push_event_locked("camera_connected", "Đã kết nối camera thành công.")

                    fps_ema = 0.0
                    prev_tick = time.perf_counter()

                    while not stop_event.is_set():
                        ok, frame = capture.read()
                        if not ok or frame is None:
                            self._set_connection_state(
                                "reconnecting", "Mất tín hiệu camera; đang tự kết nối lại..."
                            )
                            break

                        frame = self._orient_frame(frame)
                        h, w = frame.shape[:2]
                        if w > STREAM_MAX_WIDTH:
                            scale = STREAM_MAX_WIDTH / float(w)
                            frame = cv2.resize(
                                frame,
                                (STREAM_MAX_WIDTH, int(round(h * scale))),
                                interpolation=cv2.INTER_AREA,
                            )

                        now_perf = time.perf_counter()
                        dt = max(1e-4, now_perf - prev_tick)
                        prev_tick = now_perf
                        inst_fps = 1.0 / dt
                        fps_ema = inst_fps if fps_ema == 0.0 else (0.12 * inst_fps + 0.88 * fps_ema)

                        # Cập nhật frame thô cho luồng AI lấy xử lý ngay
                        with self._lock:
                            self._raw_frame = frame
                            self._raw_frame_seq += 1
                            self._stream_fps = round(fps_ema, 1)
                            tables = list(self._tables)
                            person_count = self._state["person_count"]
                            max_cap = self._max_capacity
                            ai_fps_val = self._ai_fps

                        # Lấy vị trí khung người đã nội suy mượt ở thời điểm hiện tại
                        predicted_tracks = self._person_tracker.predict(time.monotonic())
                        occupancy_rate = round(person_count / max_cap * 100, 1)
                        _, _, box_color = detector.classify_status(occupancy_rate)

                        fh, fw = frame.shape[:2]
                        if tables and self._tracker is not None:
                            tables_px = detector._tables_to_pixels(tables, fw, fh)
                            live_rows = self._tracker.current_rows(time.time())
                            canvas = detector.draw_tables(frame, tables_px, live_rows)
                        else:
                            canvas = frame

                        annotated = detector.draw_boxes(canvas, [], box_color, tracks=predicted_tracks)
                        self._draw_hud(annotated, fps_ema, ai_fps_val, person_count)

                        encoded, jpeg = cv2.imencode(
                            ".jpg",
                            annotated,
                            [cv2.IMWRITE_JPEG_QUALITY, JPEG_STREAM_QUALITY],
                        )
                        if encoded:
                            jpeg_bytes = jpeg.tobytes()
                            with self._frame_cond:
                                self._annotated_jpeg = jpeg_bytes
                                self._annotated_seq += 1
                                self._state["stream_fps"] = round(fps_ema, 1)
                                self._state["last_frame_at"] = datetime.now().strftime(
                                    "%Y-%m-%d %H:%M:%S"
                                )
                                self._frame_cond.notify_all()
                finally:
                    capture.release()

                if not stop_event.is_set():
                    stop_event.wait(1.5)
        except Exception as exc:
            LOGGER.exception("Live camera capture failed")
            with self._frame_cond:
                self._state["state"] = "error"
                self._state["connection_status"] = "Lỗi luồng camera"
                self._state["error"] = str(exc)
                self._frame_cond.notify_all()
        finally:
            stop_event.set()
            with self._frame_cond:
                if self._state["state"] != "error":
                    self._state["state"] = "stopped"
                    self._state["connection_status"] = "Camera đã ngắt kết nối"
                self._frame_cond.notify_all()

    @staticmethod
    def _draw_hud(frame, stream_fps, ai_fps, person_count):
        """Vẽ thanh chỉ số HUD gọn nhẹ góc trái trên khung hình trực tiếp."""
        hud_text = f"LIVE {stream_fps:.0f} FPS | AI {ai_fps:.0f} Hz | People: {person_count}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(hud_text, font, 0.5, 1)
        cv2.rectangle(frame, (10, 10), (22 + tw, 22 + th), (15, 23, 42), -1)
        cv2.putText(
            frame,
            hud_text,
            (16, 16 + th),
            font,
            0.5,
            (52, 211, 153),
            1,
            cv2.LINE_AA,
        )

    def _ai_inference_loop(self, stop_event):
        """
        Luồng 2: Nhận diện liên tục bằng YOLOv8n + Motion Gating trên khung hình mới nhất.
        - Khi có chuyển động trong khung cảnh: chạy YOLOv8n liên tục tốc độ tối đa (~24-26 Hz).
        - Khi cảnh tĩnh hoàn toàn (camera cố định không có chuyển động pixel): tái sử dụng
          kết quả nhận diện gần nhất trong tối đa 0.25s rồi mới quét xác nhận lại, giúp hệ thống
          đạt tốc độ xử lý hiệu dụng >= 24-30 Hz ổn định mà CPU luôn mát.
        """
        last_seq = 0
        prev_gray_small = None
        last_detections = []
        last_yolo_time = 0.0
        ai_fps_ema = 0.0
        prev_loop_tick = time.perf_counter()

        while not stop_event.is_set():
            with self._lock:
                frame = self._raw_frame
                seq = self._raw_frame_seq

            if frame is None or seq == last_seq:
                stop_event.wait(0.008)
                continue

            last_seq = seq
            t_mono = time.monotonic()

            # Kiểm tra chuyển động siêu nhẹ (6.4ms -> <0.2ms trên ảnh 160x90)
            small_gray = cv2.cvtColor(
                cv2.resize(frame, (160, 90), interpolation=cv2.INTER_NEAREST),
                cv2.COLOR_BGR2GRAY,
            )
            has_motion = True
            if prev_gray_small is not None:
                diff = cv2.absdiff(small_gray, prev_gray_small)
                motion_ratio = float(np.count_nonzero(diff > 14)) / diff.size
                has_motion = motion_ratio > 0.003  # >0.3% diện tích có chuyển động
            prev_gray_small = small_gray

            # Chạy mạng YOLOv8n khi có chuyển động hoặc sau mỗi 0.25s để xác nhận trạng thái tĩnh
            if has_motion or (t_mono - last_yolo_time) >= 0.25:
                detections = detector.detect_people(
                    frame,
                    imgsz=detector.LIVE_INFERENCE_SIZE,
                    return_conf=True,
                )
                last_detections = detections
                last_yolo_time = t_mono
            else:
                detections = last_detections
                stop_event.wait(0.025)

            now_perf = time.perf_counter()
            dt = max(1e-4, now_perf - prev_loop_tick)
            prev_loop_tick = now_perf
            inst_ai_fps = min(60.0, 1.0 / dt)
            ai_fps_ema = (
                inst_ai_fps if ai_fps_ema == 0.0 else (0.15 * inst_ai_fps + 0.85 * ai_fps_ema)
            )

            self._update_analytics(frame, detections, t_mono, ai_fps_ema)

    def _update_analytics(self, frame, detections, mono_now, ai_fps_ema):
        """Cập nhật bộ theo dõi người, trạng thái bàn và ghi nhật ký sự kiện thay đổi."""
        tracks = self._person_tracker.update(detections, timestamp=mono_now)
        tracked_boxes = [tr["box"] for tr in tracks]
        avg_conf = (
            round(sum(tr["conf"] for tr in tracks) / len(tracks) * 100, 1)
            if tracks
            else 0.0
        )

        height, width = frame.shape[:2]
        now_epoch = time.time()

        with self._lock:
            tables = list(self._tables)
            tables_px = detector._tables_to_pixels(tables, width, height)
            counts = detector.count_people_per_table(tracked_boxes, tables_px)
            rows = self._tracker.update(now_epoch, counts) if self._tracker else []

            for row in rows:
                tid = row["id"]
                was_occupied = self._prev_table_occupied.get(tid, False)
                prev_count = self._prev_table_counts.get(tid, 0)

                if row["occupied"]:
                    if self._session_numbers.get(tid) != row["sessions"]:
                        self._session_numbers[tid] = row["sessions"]
                        started_dt = datetime.fromtimestamp(now_epoch - row["seated_seconds"])
                        self._session_started[tid] = started_dt.strftime("%Y-%m-%d %H:%M:%S")
                    row["session_started_at"] = self._session_started.get(tid)
                    self._prev_table_seated[tid] = row["seated_time"]

                    if not was_occupied:
                        self._push_event_locked(
                            "table_occupied",
                            f"Bàn {tid}: Có khách vào ngồi ({ max(1, row['person_count']) } người).",
                            table_id=tid,
                        )
                    elif row["person_count"] > 0 and row["person_count"] != prev_count and prev_count > 0:
                        self._push_event_locked(
                            "table_count_changed",
                            f"Bàn {tid}: Số người thay đổi từ {prev_count} → {row['person_count']} người.",
                            table_id=tid,
                        )
                else:
                    row["session_started_at"] = None
                    if was_occupied:
                        last_dur = self._prev_table_seated.pop(tid, "00:00")
                        left_time = datetime.now().strftime("%H:%M:%S")
                        self._last_checked_out[tid] = {
                            "left_at": left_time,
                            "last_duration": last_dur,
                        }
                        self._push_event_locked(
                            "table_freed",
                            f"Bàn {tid}: Khách đã rời đi — Bàn trống (đã ngồi {last_dur}).",
                            table_id=tid,
                        )
                    self._session_started.pop(tid, None)
                    self._session_numbers.pop(tid, None)

                last_out = self._last_checked_out.get(tid)
                row["last_left_at"] = last_out["left_at"] if last_out else None
                row["last_duration"] = last_out["last_duration"] if last_out else None

                self._prev_table_occupied[tid] = row["occupied"]
                if row["person_count"] > 0 or not row["occupied"]:
                    self._prev_table_counts[tid] = row["person_count"]

            person_count = len(tracked_boxes)
            if self._prev_area_count is None:
                self._prev_area_count = person_count
            elif person_count != self._prev_area_count and not tables:
                self._push_event_locked(
                    "area_count_changed",
                    f"Khu vực: Số người thay đổi {self._prev_area_count} → {person_count} người.",
                )
                self._prev_area_count = person_count
            else:
                self._prev_area_count = person_count

            occupancy_rate = round(person_count / self._max_capacity * 100, 1)
            status_level, status, _ = detector.classify_status(occupancy_rate)

            self._ai_fps = round(ai_fps_ema, 1)
            self._avg_conf = avg_conf
            self._state.update(
                {
                    "state": "running",
                    "connection_status": "Đang quét trực tiếp liên tục",
                    "error": None,
                    "ai_fps": self._ai_fps,
                    "avg_confidence": avg_conf,
                    "person_count": person_count,
                    "max_capacity": self._max_capacity,
                    "occupancy_rate": occupancy_rate,
                    "status": status,
                    "status_level": status_level,
                    "tables": rows,
                }
            )
