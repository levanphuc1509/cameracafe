"""
detector.py - Module AI nhận diện và đánh giá mức độ đông đúc của quán cà phê.

Chức năng chính:
  - Nhận ảnh (.jpg/.png/...) hoặc video (.mp4, lấy 1 frame mỗi 3 giây).
  - Chỉ phát hiện class "person" (ID = 0) với conf = 0.4 bằng YOLOv8n (chạy CPU).
  - Vùng loại trừ (exclude_zones) để bỏ qua người đi đường ngoài cửa kính.
  - Tính tỷ lệ lấp đầy = số người / sức chứa tối đa, phân loại 3 mức.

Tính năng mới (ROI từng bàn + thời gian ngồi):
  - Mỗi bàn là một đa giác (toạ độ chuẩn hoá 0..1), có ID riêng (T1, T2, ...).
  - Công cụ vẽ bàn bằng chuột ngay trên ảnh (define_tables_interactive).
  - Xác định bàn nào đang có người, mỗi bàn có bao nhiêu người.
  - Đếm thời gian ngồi liên tục và tổng thời gian có người của từng bàn:
      + Video: dùng mốc thời gian của video (frame_index / fps).
      + Ảnh: dùng giờ thực, cộng dồn qua các lần quét liên tiếp (phiên làm việc).

Cách dùng dòng lệnh:
    # 1) Vẽ các bàn bằng chuột rồi lưu ra tables.json
    python detector.py anh_quan.jpg --define-tables --tables-file tables.json

    # 2) Phân tích với các bàn đã vẽ
    python detector.py anh_quan.jpg --capacity 30 --tables-file tables.json
    python detector.py video_quan.mp4 --capacity 30 --tables-file tables.json
"""

import argparse
import json
import os
import threading
import time
import uuid

import cv2
import numpy as np
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# CẤU HÌNH
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS_DIR = os.path.join(BASE_DIR, "static", "uploads")
RESULTS_DIR = os.path.join(BASE_DIR, "static", "results")
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_NAME = "yolov8n.pt"       # Bản nhẹ nhất, tự tải ở lần chạy đầu tiên
PERSON_CLASS_ID = 0             # Class "person" trong COCO
CONF_THRESHOLD = 0.4            # Cân bằng giữa nhận diện người và giảm phát hiện nhầm
INFERENCE_SIZE = 512            # Giảm tải CPU so với 640, vẫn giữ độ phân giải phù hợp
DEFAULT_MAX_CAPACITY = 30       # Sức chứa mặc định

VIDEO_FRAME_INTERVAL_SEC = 3    # Lấy 1 frame mỗi 3 giây
MAX_VIDEO_FRAMES = 20           # Giới hạn frame/video khi KHÔNG dùng bàn
MAX_VIDEO_FRAMES_TABLES = 100   # Giới hạn frame/video khi theo dõi bàn (~5 phút video)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4"}

# Ngưỡng phân loại trạng thái (đơn vị: %)
LOW_THRESHOLD = 30
HIGH_THRESHOLD = 75

# Màu khung theo trạng thái (định dạng BGR của OpenCV)
STATUS_COLORS = {
    "low": (94, 197, 34),       # Xanh lá
    "medium": (8, 179, 234),    # Vàng
    "high": (68, 68, 239),      # Đỏ
}
STATUS_LABELS = {
    "low": "Vắng",
    "medium": "Vừa phải",
    "high": "Đông đúc",
}

# --- Cấu hình riêng cho theo dõi bàn ---
# Điểm dùng để quyết định một người thuộc bàn nào:
#   "center": tâm khung người (hợp với camera nhìn chếch từ trên xuống)
#   "foot"  : giữa cạnh dưới khung (hợp khi cần xét chỗ chân đứng)
TABLE_ANCHOR = "center"

# Thời gian "chịu đựng" khi AI bỏ sót người. Nếu bàn vắng người ngắn hơn mức này
# thì vẫn coi là lượt ngồi liên tục (tránh đứt phiên do nhận diện hụt 1 frame).
TABLE_GRACE_VIDEO_SEC = VIDEO_FRAME_INTERVAL_SEC * 2    # 6 giây
TABLE_GRACE_IMAGE_SEC = 300                             # 5 phút giữa 2 lần quét ảnh

TABLE_FREE_COLOR = (94, 197, 34)    # Bàn trống: xanh lá
TABLE_BUSY_COLOR = (246, 130, 59)   # Bàn có người: xanh dương

# Cửa sổ vẽ bàn bằng chuột sẽ tự thu nhỏ ảnh cho vừa màn hình
DISPLAY_MAX_W = 1280
DISPLAY_MAX_H = 720

# ---------------------------------------------------------------------------
# MODEL (chỉ load 1 lần, dùng lại cho mọi request)
# ---------------------------------------------------------------------------
_model = None
_model_lock = threading.Lock()  # Flask chạy đa luồng nên cần khóa khi suy luận


def get_model():
    """Trả về model YOLO; chỉ load lần đầu tiên được gọi."""
    global _model
    if _model is None:
        _model = YOLO(MODEL_NAME)
    return _model


# ---------------------------------------------------------------------------
# HÀM PHỤ TRỢ CHUNG
# ---------------------------------------------------------------------------
def classify_status(occupancy_rate):
    """
    Phân loại theo tỷ lệ lấp đầy (%).
    Trả về (level, label, color_bgr):
      < 30%      -> Vắng
      30% - 75%  -> Vừa phải
      > 75%      -> Đông đúc
    """
    if occupancy_rate < LOW_THRESHOLD:
        level = "low"
    elif occupancy_rate <= HIGH_THRESHOLD:
        level = "medium"
    else:
        level = "high"
    return level, STATUS_LABELS[level], STATUS_COLORS[level]


def format_duration(seconds):
    """Đổi số giây sang chuỗi 'mm:ss' hoặc 'h:mm:ss'."""
    seconds = int(max(seconds, 0))
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _to_pixel_polygons(exclude_zones, width, height):
    """
    Đổi vùng loại trừ từ toạ độ chuẩn hoá (0..1) sang pixel.

    exclude_zones: danh sách đa giác, mỗi đa giác là danh sách điểm [x, y]
    Ví dụ, loại trừ dải bên trái ảnh (phía cửa kính):
        [[[0, 0], [0.3, 0], [0.3, 1], [0, 1]]]
    """
    polygons = []
    for zone in exclude_zones or []:
        if len(zone) < 3:
            continue  # Đa giác cần ít nhất 3 điểm
        pts = np.array([[x * width, y * height] for x, y in zone], dtype=np.float32)
        polygons.append(pts.reshape(-1, 1, 2))
    return polygons


def detect_people(frame, exclude_zones=None):
    """
    Phát hiện người trong 1 frame.
    Trả về danh sách khung (x1, y1, x2, y2) của những người nằm NGOÀI vùng loại trừ.
    """
    model = get_model()
    with _model_lock:
        results = model.predict(
            frame,
            classes=[PERSON_CLASS_ID],
            conf=CONF_THRESHOLD,
            imgsz=INFERENCE_SIZE,
            device="cpu",
            verbose=False,
        )

    height, width = frame.shape[:2]
    polygons = _to_pixel_polygons(exclude_zones, width, height)

    boxes = []
    for box in results[0].boxes:
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())

        # Dùng điểm chân (giữa cạnh dưới khung) để xác định người ở trong hay ngoài vùng loại trừ
        foot = (float((x1 + x2) / 2), float(y2))
        if any(cv2.pointPolygonTest(poly, foot, False) >= 0 for poly in polygons):
            continue

        boxes.append((x1, y1, x2, y2))
    return boxes


def draw_boxes(frame, boxes, color, exclude_zones=None):
    """Vẽ khung gọn gàng (không label chữ) và phủ mờ vùng loại trừ nếu có."""
    output = frame.copy()
    height, width = output.shape[:2]

    polygons = _to_pixel_polygons(exclude_zones, width, height)
    if polygons:
        overlay = output.copy()
        cv2.fillPoly(overlay, [p.astype(np.int32) for p in polygons], (128, 128, 128))
        output = cv2.addWeighted(overlay, 0.35, output, 0.65, 0)

    thickness = max(2, int(round(min(width, height) / 400)))
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
    return output


def _iter_video_frames(video_path, max_frames):
    """
    Sinh lần lượt (timestamp_giây, frame), mỗi frame cách nhau 3 giây.
    Timestamp tính theo thời gian của video (frame_index / fps).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError("Không mở được file video.")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(int(round(fps * VIDEO_FRAME_INTERVAL_SEC)), 1)

        index, produced = 0, 0
        while produced < max_frames:
            if total_frames > 0 and index >= total_frames:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if not ok:
                break
            yield index / fps, frame
            produced += 1
            index += step
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# ROI TỪNG BÀN: chuẩn hoá, lưu/đọc, quy đổi pixel
# ---------------------------------------------------------------------------
def normalize_tables(tables):
    """
    Kiểm tra và chuẩn hoá danh sách bàn. Chấp nhận 2 dạng đầu vào:
      1) [{"id": "T1", "polygon": [[x, y], ...]}, ...]
      2) [[[x, y], ...], ...]   (tự đặt ID là T1, T2, ...)
    Toạ độ là chuẩn hoá 0..1 (x theo chiều rộng, y theo chiều cao ảnh).
    Trả về list[dict] đã làm sạch, hoặc ném ValueError nếu dữ liệu sai.
    """
    if tables is None:
        return []
    if not isinstance(tables, list):
        raise ValueError("Danh sách bàn không hợp lệ.")

    cleaned, used_ids = [], set()
    for index, item in enumerate(tables, start=1):
        if isinstance(item, dict):
            table_id = str(item.get("id") or f"T{index}")
            polygon = item.get("polygon") or item.get("points")
        else:
            table_id, polygon = f"T{index}", item

        if not isinstance(polygon, (list, tuple)) or len(polygon) < 3:
            raise ValueError(f"Bàn {table_id} cần ít nhất 3 điểm.")
        if table_id in used_ids:
            raise ValueError(f"ID bàn bị trùng: {table_id}")

        try:
            points = [
                [min(max(float(x), 0.0), 1.0), min(max(float(y), 0.0), 1.0)]
                for x, y in polygon
            ]
        except (TypeError, ValueError):
            raise ValueError(f"Toạ độ của bàn {table_id} không hợp lệ.")

        used_ids.add(table_id)
        cleaned.append({"id": table_id, "polygon": points})
    return cleaned


def save_tables(tables, path):
    """Lưu danh sách bàn ra file JSON."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"tables": normalize_tables(tables)}, f, ensure_ascii=False, indent=2)


def load_tables(path):
    """Đọc danh sách bàn từ file JSON (dạng {"tables": [...]} hoặc list trực tiếp)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("tables", [])
    return normalize_tables(data)


def _tables_to_pixels(tables, width, height):
    """Đổi bàn sang pixel: list[(table_id, contour float32 Nx1x2)]."""
    result = []
    for table in tables:
        pts = np.array(
            [[x * width, y * height] for x, y in table["polygon"]], dtype=np.float32
        )
        result.append((table["id"], pts.reshape(-1, 1, 2)))
    return result


def _anchor_point(box, anchor=TABLE_ANCHOR):
    """Điểm đại diện của một người dùng để xét thuộc bàn nào."""
    x1, y1, x2, y2 = box
    if anchor == "foot":
        return (float((x1 + x2) / 2), float(y2))
    return (float((x1 + x2) / 2), float((y1 + y2) / 2))


def count_people_per_table(boxes, tables_px, anchor=TABLE_ANCHOR):
    """
    Đếm số người trong từng bàn.
    Mỗi người chỉ thuộc tối đa 1 bàn (bàn đầu tiên chứa điểm đại diện của họ).
    Trả về dict {table_id: số_người}.
    """
    counts = {table_id: 0 for table_id, _ in tables_px}
    for box in boxes:
        point = _anchor_point(box, anchor)
        for table_id, polygon in tables_px:
            if cv2.pointPolygonTest(polygon, point, False) >= 0:
                counts[table_id] += 1
                break
    return counts


# ---------------------------------------------------------------------------
# ĐẾM THỜI GIAN NGỒI
# ---------------------------------------------------------------------------
class TableTracker:
    """
    Theo dõi thời gian ngồi của từng bàn qua các lần quan sát.

    Mỗi bàn có "lượt ngồi" (session):
      - Bắt đầu khi lần đầu thấy có người.
      - Kéo dài chừng nào bàn không vắng quá `grace_sec` giây.
      - Kết thúc khi bàn vắng người lâu hơn `grace_sec`.

    Với mỗi bàn, tracker báo cáo:
      occupied        : bàn đang trong một lượt ngồi (đã làm mượt bằng grace)
      person_count    : số người thấy ở lần quan sát gần nhất
      seated_seconds  : thời gian ngồi của lượt hiện tại
      total_seconds   : tổng thời gian có người (các lượt cũ + lượt hiện tại)
      sessions        : số lượt ngồi đã ghi nhận
    """

    def __init__(self, table_ids, grace_sec):
        self.table_ids = list(table_ids)
        self.grace_sec = grace_sec
        self._lock = threading.Lock()
        self._state = {
            table_id: {"start": None, "last_seen": None, "done": 0.0, "sessions": 0}
            for table_id in self.table_ids
        }

    def update(self, timestamp, counts):
        """
        Cập nhật trạng thái tại thời điểm `timestamp` (giây).
        counts: dict {table_id: số người đang ở bàn}.
        Trả về snapshot (list[dict]) của tất cả bàn.
        """
        with self._lock:
            for table_id, st in self._state.items():
                if counts.get(table_id, 0) > 0:
                    if st["start"] is None:          # Bắt đầu lượt ngồi mới
                        st["start"] = timestamp
                        st["sessions"] += 1
                    elif timestamp - st["last_seen"] > self.grace_sec:
                        st["done"] += st["last_seen"] - st["start"]
                        st["start"] = timestamp
                        st["sessions"] += 1
                    st["last_seen"] = timestamp
                elif st["start"] is not None and timestamp - st["last_seen"] > self.grace_sec:
                    # Vắng quá lâu: chốt lượt ngồi vừa rồi
                    st["done"] += st["last_seen"] - st["start"]
                    st["start"] = None
                    st["last_seen"] = None
            return self._snapshot(counts)

    def _snapshot(self, counts):
        rows = []
        for table_id in self.table_ids:
            st = self._state[table_id]
            active = st["start"] is not None
            current = (st["last_seen"] - st["start"]) if active else 0.0
            rows.append(
                {
                    "id": table_id,
                    "occupied": active,
                    "person_count": counts.get(table_id, 0),
                    "seated_seconds": round(current, 1),
                    "seated_time": format_duration(current),
                    "total_seconds": round(st["done"] + current, 1),
                    "total_time": format_duration(st["done"] + current),
                    "sessions": st["sessions"],
                }
            )
        return rows


# Tracker dùng chung cho chế độ ảnh: cộng dồn thời gian qua nhiều lần quét liên tiếp
_session_tracker = None
_session_lock = threading.Lock()


def get_session_tracker(table_ids):
    """Lấy tracker phiên hiện tại; tự tạo mới nếu danh sách bàn thay đổi."""
    global _session_tracker
    with _session_lock:
        if _session_tracker is None or _session_tracker.table_ids != list(table_ids):
            _session_tracker = TableTracker(table_ids, TABLE_GRACE_IMAGE_SEC)
        return _session_tracker


def reset_session_tracker():
    """Xoá toàn bộ thời gian ngồi đã cộng dồn (dùng khi bắt đầu ca mới)."""
    global _session_tracker
    with _session_lock:
        _session_tracker = None


# ---------------------------------------------------------------------------
# VẼ BÀN LÊN ẢNH
# ---------------------------------------------------------------------------
def draw_tables(frame, tables_px, snapshot):
    """
    Vẽ đa giác từng bàn: xanh lá = trống, xanh dương = có người.
    Nhãn chỉ dùng ký tự ASCII (ID + thời gian ngồi) vì font OpenCV không hỗ trợ tiếng Việt.
    """
    output = frame.copy()
    height, width = output.shape[:2]
    info = {row["id"]: row for row in snapshot}

    # Lớp tô mờ bên trong từng bàn
    overlay = output.copy()
    for table_id, polygon in tables_px:
        color = TABLE_BUSY_COLOR if info[table_id]["occupied"] else TABLE_FREE_COLOR
        cv2.fillPoly(overlay, [polygon.astype(np.int32)], color)
    output = cv2.addWeighted(overlay, 0.25, output, 0.75, 0)

    thickness = max(2, int(round(min(width, height) / 400)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.5, min(width, height) / 900)

    for table_id, polygon in tables_px:
        row = info[table_id]
        color = TABLE_BUSY_COLOR if row["occupied"] else TABLE_FREE_COLOR
        contour = polygon.astype(np.int32)
        cv2.polylines(output, [contour], True, color, thickness)

        text = f"{table_id} {row['seated_time']}" if row["occupied"] else table_id

        # Đặt nhãn tại trọng tâm đa giác
        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        else:
            cx, cy = contour[:, 0, 0].mean(), contour[:, 0, 1].mean()

        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
        x = int(min(max(cx - tw / 2, 4), width - tw - 4))
        y = int(min(max(cy + th / 2, th + 4), height - baseline - 4))
        cv2.rectangle(output, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 2), color, -1)
        cv2.putText(output, text, (x, y), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    return output


# ---------------------------------------------------------------------------
# HÀM CHÍNH
# ---------------------------------------------------------------------------
def analyze(file_path, max_capacity=DEFAULT_MAX_CAPACITY, exclude_zones=None,
            tables=None, tracker=None):
    """
    Phân tích 1 ảnh hoặc video.

    Tham số:
      max_capacity : sức chứa tối đa của quán
      exclude_zones: vùng loại trừ (đa giác chuẩn hoá) để bỏ qua người ngoài cửa kính
      tables       : danh sách bàn (xem normalize_tables); None = không theo dõi bàn
      tracker      : (chỉ áp dụng cho ảnh) TableTracker tự cấp; mặc định dùng tracker
                     chung của phiên để cộng dồn thời gian qua các lần quét

    Với video: phân tích từng frame (mỗi 3 giây), lấy frame có NHIỀU người nhất làm
    đại diện cho trạng thái chung. Khi có bàn, ảnh kết quả hiển thị nhãn thời gian
    ngồi tại đúng thời điểm đó, còn trường `tables` trả về số liệu cuối video.

    Trả về dict:
      person_count, max_capacity, occupancy_rate, status, status_level,
      result_image, preview_image (chỉ video), frames_analyzed,
      peak_time_sec (chỉ video, mốc của frame đại diện),
      tables         : list thống kê từng bàn (rỗng nếu không dùng bàn)
      tables_summary : {"total", "occupied", "free"}
    """
    if max_capacity <= 0:
        raise ValueError("Sức chứa tối đa phải lớn hơn 0.")

    tables = normalize_tables(tables) if tables else []
    table_ids = [t["id"] for t in tables]

    ext = os.path.splitext(file_path)[1].lower()
    preview_name = None
    peak_time = None
    best_snapshot, final_snapshot = [], []

    if ext in IMAGE_EXTS:
        frame = cv2.imread(file_path)
        if frame is None:
            raise ValueError("Không đọc được file ảnh.")
        best_frame = frame
        best_boxes = detect_people(frame, exclude_zones)
        frames_analyzed = 1

        if tables:
            # Ảnh không có mốc thời gian nên dùng giờ thực, cộng dồn qua các lần quét
            tracker = tracker or get_session_tracker(table_ids)
            h, w = frame.shape[:2]
            counts = count_people_per_table(best_boxes, _tables_to_pixels(tables, w, h))
            best_snapshot = final_snapshot = tracker.update(time.time(), counts)

    elif ext in VIDEO_EXTS:
        best_frame, best_boxes, frames_analyzed = None, [], 0
        video_tracker = TableTracker(table_ids, TABLE_GRACE_VIDEO_SEC) if tables else None
        max_frames = MAX_VIDEO_FRAMES_TABLES if tables else MAX_VIDEO_FRAMES

        for timestamp, frame in _iter_video_frames(file_path, max_frames):
            boxes = detect_people(frame, exclude_zones)
            frames_analyzed += 1

            snapshot = []
            if video_tracker:
                h, w = frame.shape[:2]
                counts = count_people_per_table(boxes, _tables_to_pixels(tables, w, h))
                snapshot = video_tracker.update(timestamp, counts)
                final_snapshot = snapshot

            if best_frame is None or len(boxes) > len(best_boxes):
                best_frame, best_boxes = frame, boxes
                best_snapshot, peak_time = snapshot, timestamp

        if best_frame is None:
            raise ValueError("Không trích xuất được frame nào từ video.")

        # Lưu frame gốc để giao diện hiển thị bên trái
        preview_name = f"frame_{uuid.uuid4().hex[:12]}.jpg"
        cv2.imwrite(os.path.join(UPLOADS_DIR, preview_name), best_frame)

    else:
        raise ValueError(f"Định dạng '{ext}' không được hỗ trợ.")

    person_count = len(best_boxes)
    occupancy_rate = round(person_count / max_capacity * 100, 1)
    level, label, color = classify_status(occupancy_rate)

    # Vẽ bàn trước, rồi vẽ khung người đè lên trên
    canvas = best_frame
    if tables:
        h, w = best_frame.shape[:2]
        canvas = draw_tables(best_frame, _tables_to_pixels(tables, w, h), best_snapshot)
    annotated = draw_boxes(canvas, best_boxes, color, exclude_zones)

    result_name = f"result_{uuid.uuid4().hex[:12]}.jpg"
    cv2.imwrite(os.path.join(RESULTS_DIR, result_name), annotated)

    occupied_tables = sum(1 for row in final_snapshot if row["occupied"])
    return {
        "person_count": person_count,
        "max_capacity": max_capacity,
        "occupancy_rate": occupancy_rate,
        "status": label,
        "status_level": level,
        "result_image": result_name,
        "preview_image": preview_name,
        "frames_analyzed": frames_analyzed,
        "peak_time_sec": None if peak_time is None else round(peak_time, 1),
        "tables": final_snapshot,
        "tables_summary": {
            "total": len(tables),
            "occupied": occupied_tables,
            "free": len(tables) - occupied_tables,
        },
    }


# ---------------------------------------------------------------------------
# CÔNG CỤ VẼ BÀN BẰNG CHUỘT
# ---------------------------------------------------------------------------
def _read_first_frame(path):
    """Đọc ảnh, hoặc frame đầu tiên nếu là video."""
    ext = os.path.splitext(path)[1].lower()
    if ext in VIDEO_EXTS:
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        return frame if ok else None
    return cv2.imread(path)


def define_tables_interactive(image_path, save_path=None):
    """
    Mở cửa sổ OpenCV để vẽ đa giác cho từng bàn trực tiếp trên ảnh.

    Điều khiển:
      Chuột trái    : thêm một điểm của đa giác
      Chuột phải / z: xoá điểm vừa thêm
      Enter / n     : hoàn tất bàn hiện tại (cần >= 3 điểm), bắt đầu bàn mới
      d             : xoá bàn vừa vẽ xong gần nhất
      s             : lưu và thoát (tự hoàn tất đa giác đang vẽ nếu đủ 3 điểm)
      q / Esc       : thoát, KHÔNG lưu

    Trả về list bàn (toạ độ chuẩn hoá) nếu đã lưu, hoặc None nếu thoát không lưu.
    Nếu truyền save_path thì tự ghi ra file JSON.
    """
    image = _read_first_frame(image_path)
    if image is None:
        raise ValueError("Không đọc được ảnh/video để vẽ bàn.")

    height, width = image.shape[:2]
    scale = min(1.0, DISPLAY_MAX_W / width, DISPLAY_MAX_H / height)
    disp_w, disp_h = int(width * scale), int(height * scale)
    base = cv2.resize(image, (disp_w, disp_h)) if scale < 1 else image.copy()

    tables = []     # Các bàn đã hoàn tất (toạ độ chuẩn hoá)
    current = []    # Điểm của bàn đang vẽ (toạ độ pixel trên cửa sổ)
    window = "Ve vung ban (ROI)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and current:
            current.pop()

    def finish_current():
        """Chốt đa giác đang vẽ thành một bàn mới."""
        if len(current) < 3:
            return False
        tables.append(
            {
                "id": f"T{len(tables) + 1}",
                "polygon": [[round(x / disp_w, 4), round(y / disp_h, 4)] for x, y in current],
            }
        )
        current.clear()
        return True

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    font = cv2.FONT_HERSHEY_SIMPLEX
    help_text = ("LMB: add point | RMB/z: undo | Enter/n: finish table | "
                 "d: delete last table | s: save+quit | q: quit")
    saved = False

    while True:
        canvas = base.copy()

        # Các bàn đã hoàn tất
        overlay = canvas.copy()
        done_px = [
            np.array([[x * disp_w, y * disp_h] for x, y in t["polygon"]], dtype=np.int32)
            for t in tables
        ]
        for poly in done_px:
            cv2.fillPoly(overlay, [poly], TABLE_FREE_COLOR)
        canvas = cv2.addWeighted(overlay, 0.25, canvas, 0.75, 0)
        for table, poly in zip(tables, done_px):
            cv2.polylines(canvas, [poly], True, TABLE_FREE_COLOR, 2)
            center = poly.mean(axis=0).astype(int)
            cv2.putText(canvas, table["id"], (int(center[0]) - 10, int(center[1])),
                        font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        # Bàn đang vẽ
        if current:
            pts = np.array(current, dtype=np.int32)
            cv2.polylines(canvas, [pts], False, TABLE_BUSY_COLOR, 2)
            for point in current:
                cv2.circle(canvas, point, 4, TABLE_BUSY_COLOR, -1)

        # Thanh hướng dẫn
        cv2.rectangle(canvas, (0, 0), (disp_w, 26), (0, 0, 0), -1)
        cv2.putText(canvas, help_text, (8, 18), font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF

        # Người dùng bấm nút đóng cửa sổ -> thoát không lưu
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break

        if key in (13, ord("n")):
            finish_current()
        elif key == ord("z") and current:
            current.pop()
        elif key == ord("d") and tables:
            tables.pop()
        elif key == ord("s"):
            finish_current()
            saved = True
            break
        elif key in (ord("q"), 27):
            break

    cv2.destroyAllWindows()
    cv2.waitKey(1)  # Giúp cửa sổ đóng hẳn trên Windows

    if not saved:
        return None
    if save_path:
        save_tables(tables, save_path)
    return tables


# ---------------------------------------------------------------------------
# CHẠY THỬ BẰNG DÒNG LỆNH
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nhận diện độ đông và theo dõi bàn của quán cà phê")
    parser.add_argument("path", help="Đường dẫn ảnh hoặc video .mp4")
    parser.add_argument("--capacity", type=int, default=DEFAULT_MAX_CAPACITY,
                        help="Sức chứa tối đa của quán (mặc định 30)")
    parser.add_argument("--tables-file", default=None,
                        help="File JSON chứa các bàn (đọc khi phân tích, ghi khi --define-tables)")
    parser.add_argument("--define-tables", action="store_true",
                        help="Mở cửa sổ để vẽ bàn bằng chuột, lưu vào --tables-file")
    args = parser.parse_args()

    if args.define_tables:
        out_file = args.tables_file or "tables.json"
        result_tables = define_tables_interactive(args.path, out_file)
        if result_tables is None:
            print("Đã thoát, không lưu.")
        else:
            print(f"Đã lưu {len(result_tables)} bàn vào {out_file}")
    else:
        table_list = load_tables(args.tables_file) if args.tables_file else None
        info = analyze(args.path, max_capacity=args.capacity, tables=table_list)

        print(f"Số người: {info['person_count']} | Tỷ lệ: {info['occupancy_rate']}% | "
              f"Trạng thái: {info['status']}")
        if info["tables"]:
            summary = info["tables_summary"]
            print(f"Bàn: {summary['occupied']}/{summary['total']} có người")
            for row in info["tables"]:
                state = "CÓ NGƯỜI" if row["occupied"] else "trống"
                print(f"  {row['id']}: {state:<9} | {row['person_count']} người | "
                      f"ngồi liên tục {row['seated_time']} | tổng {row['total_time']} | "
                      f"{row['sessions']} lượt")
        print("Ảnh kết quả:", os.path.join(RESULTS_DIR, info["result_image"]))
