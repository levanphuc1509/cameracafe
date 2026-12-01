"""Background CPU monitor for a phone camera on the local network."""

import ipaddress
import logging
import threading
import time
from datetime import datetime
from urllib.parse import urlsplit

import cv2

import detector

LOGGER = logging.getLogger(__name__)
PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)


def validate_stream_url(value):
    """Only allow HTTP/RTSP streams addressed directly on a private IPv4 LAN."""
    if not isinstance(value, str) or not value or len(value) > 512:
        raise ValueError("Vui lòng nhập URL camera hợp lệ.")
    try:
        parsed = urlsplit(value)
        address = ipaddress.ip_address(parsed.hostname or "")
        port = parsed.port
    except ValueError:
        raise ValueError("URL phải dùng địa chỉ IPv4 riêng trong mạng LAN.")

    if (
        parsed.scheme.lower() not in {"http", "https", "rtsp"}
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
        or address.version != 4
        or not any(address in network for network in PRIVATE_NETWORKS)
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError("Chỉ hỗ trợ URL HTTP/RTSP của camera trong mạng LAN riêng.")
    return value


class LiveCameraMonitor:
    def __init__(self):
        self._lock = threading.Lock()
        self._thread = None
        self._stop_event = None
        self._frame_jpeg = None
        self._tracker = None
        self._tables = []
        self._max_capacity = detector.DEFAULT_MAX_CAPACITY
        self._session_started = {}
        self._session_numbers = {}
        self._state = self._empty_state()

    @staticmethod
    def _empty_state():
        return {
            "state": "stopped",
            "camera_url": None,
            "connection_status": "Camera chưa kết nối",
            "error": None,
            "last_frame_at": None,
            "person_count": 0,
            "max_capacity": detector.DEFAULT_MAX_CAPACITY,
            "occupancy_rate": 0.0,
            "status": "Chưa có dữ liệu",
            "status_level": "low",
            "tables": [],
        }

    def snapshot(self):
        with self._lock:
            state = dict(self._state)
            state["tables"] = [dict(table) for table in self._state["tables"]]
            return state

    def latest_frame(self):
        with self._lock:
            return self._frame_jpeg

    def reset_table_timers(self):
        with self._lock:
            if self._tracker is not None:
                self._tracker = detector.TableTracker(
                    [table["id"] for table in self._tables],
                    detector.TABLE_GRACE_VIDEO_SEC,
                )
            self._session_started.clear()
            self._session_numbers.clear()

    def start(self, url, max_capacity, tables):
        url = validate_stream_url(url)
        if max_capacity <= 0:
            raise ValueError("Sức chứa tối đa phải lớn hơn 0.")
        normalized_tables = detector.normalize_tables(tables)

        with self._lock:
            if self._thread and self._thread.is_alive():
                raise RuntimeError("Camera đang chạy hoặc đang kết nối.")
            self._stop_event = threading.Event()
            self._tables = normalized_tables
            self._max_capacity = max_capacity
            self._tracker = detector.TableTracker(
                [table["id"] for table in normalized_tables],
                detector.TABLE_GRACE_VIDEO_SEC,
            )
            self._session_started = {}
            self._session_numbers = {}
            self._frame_jpeg = None
            self._state = self._empty_state()
            self._state.update(
                {
                    "state": "connecting",
                    "camera_url": url,
                    "connection_status": "Đang kết nối camera",
                    "max_capacity": max_capacity,
                }
            )
            self._thread = threading.Thread(
                target=self._run,
                args=(url, self._stop_event),
                name="cameracafe-live-camera",
                daemon=True,
            )
            self._thread.start()
            return dict(self._state)

    def stop(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                self._stop_event.set()
                self._state["state"] = "stopping"
                self._state["connection_status"] = "Đang dừng camera"
            else:
                self._state["state"] = "stopped"
                self._state["connection_status"] = "Camera đã ngắt kết nối"
            return dict(self._state)

    def _set_connection_state(self, state, message):
        with self._lock:
            self._state["state"] = state
            self._state["connection_status"] = message

    def _run(self, url, stop_event):
        try:
            while not stop_event.is_set():
                capture = cv2.VideoCapture(
                    url,
                    cv2.CAP_FFMPEG,
                    [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                        5000,
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                        5000,
                    ],
                )
                try:
                    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                    if not capture.isOpened():
                        self._set_connection_state(
                            "reconnecting", "Không mở được luồng camera; đang thử lại"
                        )
                        stop_event.wait(2)
                        continue

                    self._set_connection_state("running", "Camera đang hoạt động")
                    last_inference = 0.0
                    while not stop_event.is_set():
                        ok, frame = capture.read()
                        if not ok or frame is None:
                            self._set_connection_state(
                                "reconnecting", "Mất tín hiệu camera; đang kết nối lại"
                            )
                            break
                        now = time.monotonic()
                        if now - last_inference >= detector.VIDEO_FRAME_INTERVAL_SEC:
                            self._process_frame(frame)
                            last_inference = now
                finally:
                    capture.release()

                if not stop_event.is_set():
                    stop_event.wait(2)
        except Exception as exc:
            LOGGER.exception("Live camera processing failed")
            with self._lock:
                self._state["state"] = "error"
                self._state["connection_status"] = "Lỗi xử lý camera"
                self._state["error"] = str(exc)
        finally:
            with self._lock:
                if self._state["state"] != "error":
                    self._state["state"] = "stopped"
                    self._state["connection_status"] = "Camera đã ngắt kết nối"

    def _process_frame(self, frame):
        boxes = detector.detect_people(frame)
        height, width = frame.shape[:2]
        tables_px = detector._tables_to_pixels(self._tables, width, height)
        counts = detector.count_people_per_table(boxes, tables_px)
        now = time.time()
        with self._lock:
            rows = self._tracker.update(now, counts)
            for row in rows:
                table_id = row["id"]
                if not row["occupied"]:
                    self._session_started.pop(table_id, None)
                    self._session_numbers.pop(table_id, None)
                    row["session_started_at"] = None
                else:
                    if self._session_numbers.get(table_id) != row["sessions"]:
                        self._session_numbers[table_id] = row["sessions"]
                        self._session_started[table_id] = datetime.fromtimestamp(
                            now - row["seated_seconds"]
                        ).strftime("%Y-%m-%d %H:%M:%S")
                    row["session_started_at"] = self._session_started[table_id]

        person_count = len(boxes)
        occupancy_rate = round(person_count / self._max_capacity * 100, 1)
        status_level, status, color = detector.classify_status(occupancy_rate)
        canvas = detector.draw_tables(frame, tables_px, rows) if self._tables else frame
        annotated = detector.draw_boxes(canvas, boxes, color)
        encoded, jpeg = cv2.imencode(
            ".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 85]
        )
        if not encoded:
            raise RuntimeError("Không mã hóa được ảnh camera.")

        with self._lock:
            self._frame_jpeg = jpeg.tobytes()
            self._state.update(
                {
                    "state": "running",
                    "connection_status": "Camera đang hoạt động",
                    "error": None,
                    "last_frame_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "person_count": person_count,
                    "max_capacity": self._max_capacity,
                    "occupancy_rate": occupancy_rate,
                    "status": status,
                    "status_level": status_level,
                    "tables": rows,
                }
            )
