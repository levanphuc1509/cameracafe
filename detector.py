"""
detector.py - Module AI nhận diện con người, theo dõi đối tượng và phân tích vùng bàn.

Chức năng chính:
  1. Chế độ nhận diện Ảnh / Video tĩnh:
     - Nhận ảnh (.jpg/.png/.webp/...) hoặc video (.mp4).
     - Phát hiện con người (class "person", ID = 0 trong tập COCO) bằng mạng nơ-ron tích chập
       YOLOv8n đã hợp nhất lớp (Conv2d + BatchNorm2d Layer Fusion).
  2. Chế độ Camera trực tiếp thời gian thực (>= 24 FPS):
     - Suy luận nhanh với kích thước ảnh động (LIVE_INFERENCE_SIZE) và giới hạn luồng CPU tối ưu.
     - Kết hợp thuật toán Centroid + IoU Multi-Object Tracker (EMA Bounding Box Smoothing)
       giúp bám sát từng người mượt mà qua từng khung hình liên tiếp.
  3. Theo dõi vùng bàn (ROI Polygon) & thời gian lưu trú (Dwell Time):
     - Xác định người thuộc bàn nào bằng phép kiểm tra điểm trong đa giác (Point-in-Polygon).
     - Ghi nhận trạng thái Bàn trống / Đang có người, thời điểm khách vào, thời gian ngồi
       liên tục, tổng thời gian sử dụng và số lượt khách.
"""

import argparse
import json
import os
import threading
import time
import uuid

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Tối ưu số luồng tính toán song song của PyTorch theo số nhân vật lý để giảm tranh chấp luồng
_PHYSICAL_THREADS = max(2, (os.cpu_count() or 4) // 2)
try:
    torch.set_num_threads(_PHYSICAL_THREADS)
except RuntimeError:
    pass

# ---------------------------------------------------------------------------
# CẤU HÌNH HỆ THỐNG & SIÊU THAM SỐ MÔ HÌNH (HYPERPARAMETERS)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOADS_DIR = os.path.join(BASE_DIR, "static", "uploads")
RESULTS_DIR = os.path.join(BASE_DIR, "static", "results")
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_NAME = "yolov8n.pt"          # Mô hình YOLOv8 Nano (3.15M tham số)
PERSON_CLASS_ID = 0                # Nhãn "person" trong bộ dữ liệu COCO-80
CONF_THRESHOLD = 0.38              # Ngưỡng độ tin cậy (Confidence Score Threshold)
IOU_NMS_THRESHOLD = 0.45           # Ngưỡng Non-Maximum Suppression (NMS IoU)
INFERENCE_SIZE = 512               # Kích thước tensor cho chế độ quét ảnh độ chính xác cao
LIVE_INFERENCE_SIZE = 288          # Kích thước tensor cho camera live đạt ~24-28 FPS trên CPU
DEFAULT_MAX_CAPACITY = 30          # Sức chứa mặc định của khu vực

VIDEO_FRAME_INTERVAL_SEC = 1.0     # Lấy mẫu video upload mỗi 1 giây
MAX_VIDEO_FRAMES = 30
MAX_VIDEO_FRAMES_TABLES = 150

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4"}

# Ngưỡng phân loại mật độ khu vực (đơn vị: %)
LOW_THRESHOLD = 30
HIGH_THRESHOLD = 75

# Bảng màu BGR cho OpenCV
STATUS_COLORS = {
    "low": (94, 197, 34),          # Xanh lá - Thông thoáng
    "medium": (8, 179, 234),       # Vàng    - Vừa phải
    "high": (68, 68, 239),         # Đỏ      - Đông đúc
}
STATUS_LABELS = {
    "low": "Thông thoáng",
    "medium": "Vừa phải",
    "high": "Đông đúc",
}

TABLE_ANCHOR = "center"            # "center" hoặc "foot"
TABLE_GRACE_LIVE_SEC = 2.5         # Độ trễ chống nhấp nháy trên camera live (2.5 giây)
TABLE_GRACE_VIDEO_SEC = 3.0        # Độ trễ chống nhấp nháy khi phân tích file video
TABLE_GRACE_IMAGE_SEC = 300        # Độ trễ giữa các lần quét ảnh tĩnh (5 phút)

TABLE_FREE_COLOR = (94, 197, 34)   # Bàn trống: xanh lá
TABLE_BUSY_COLOR = (246, 130, 59)  # Bàn có người: xanh dương

DISPLAY_MAX_W = 1280
DISPLAY_MAX_H = 720

# ---------------------------------------------------------------------------
# QUẢN LÝ MÔ HÌNH HỌC SÂU (SINGLETON + LAYER FUSION)
# ---------------------------------------------------------------------------
_model = None
_model_lock = threading.Lock()


def get_model():
    """
    Khởi tạo mô hình YOLOv8n một lần duy nhất và thực hiện hợp nhất lớp
    (Conv2d + BatchNorm2d Layer Fusion) để tăng tốc suy luận trên CPU.
    """
    global _model
    if _model is None:
        loaded = YOLO(MODEL_NAME)
        try:
            loaded.fuse()
        except Exception:
            pass
        _model = loaded
    return _model


# ---------------------------------------------------------------------------
# HÀM PHỤ TRỢ TOÁN HỌC & HÌNH HỌC
# ---------------------------------------------------------------------------
def classify_status(occupancy_rate):
    """Phân loại mức độ đông đúc theo tỷ lệ lấp đầy (%)."""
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


def compute_iou(box_a, box_b):
    """
    Tính chỉ số Intersection over Union (IoU) giữa 2 khung giới hạn (x1, y1, x2, y2).
    IoU = Area(Intersection) / Area(Union).
    """
    ax1, ay1, ax2, ay2 = box_a[:4]
    bx1, by1, bx2, by2 = box_b[:4]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


def _to_pixel_polygons(exclude_zones, width, height):
    """Quy đổi danh sách đa giác loại trừ từ toạ độ chuẩn hoá (0..1) sang pixel."""
    polygons = []
    for zone in exclude_zones or []:
        if len(zone) < 3:
            continue
        pts = np.array([[x * width, y * height] for x, y in zone], dtype=np.float32)
        polygons.append(pts.reshape(-1, 1, 2))
    return polygons


# ---------------------------------------------------------------------------
# SUY LUẬN MÔ HÌNH YOLOv8n (OBJECT DETECTION)
# ---------------------------------------------------------------------------
def detect_people(frame, exclude_zones=None, imgsz=INFERENCE_SIZE, return_conf=False):
    """
    Phát hiện con người trong một khung hình bằng YOLOv8n.
    - Nếu return_conf=False: trả về list[(x1, y1, x2, y2)] (tương thích ngược).
    - Nếu return_conf=True : trả về list[(x1, y1, x2, y2, confidence)].
    """
    model = get_model()
    with _model_lock, torch.inference_mode():
        results = model.predict(
            frame,
            classes=[PERSON_CLASS_ID],
            conf=CONF_THRESHOLD,
            iou=IOU_NMS_THRESHOLD,
            imgsz=imgsz,
            device="cpu",
            verbose=False,
        )

    height, width = frame.shape[:2]
    polygons = _to_pixel_polygons(exclude_zones, width, height)

    boxes = []
    result_boxes = results[0].boxes
    if result_boxes is None or len(result_boxes) == 0:
        return boxes

    xyxy_list = result_boxes.xyxy.tolist()
    conf_list = result_boxes.conf.tolist() if result_boxes.conf is not None else [1.0] * len(xyxy_list)

    for coords, conf in zip(xyxy_list, conf_list):
        x1, y1, x2, y2 = (int(v) for v in coords)
        foot = (float((x1 + x2) / 2), float(y2))
        if any(cv2.pointPolygonTest(poly, foot, False) >= 0 for poly in polygons):
            continue
        if return_conf:
            boxes.append((x1, y1, x2, y2, round(float(conf), 2)))
        else:
            boxes.append((x1, y1, x2, y2))
    return boxes


# ---------------------------------------------------------------------------
# THUẬT TOÁN THEO DÕI ĐA ĐỐI TƯỢNG (CENTROID + IOU TRACKER & EMA SMOOTHING)
# ---------------------------------------------------------------------------
class PersonTracker:
    """
    Bộ theo dõi người nhẹ cho luồng video thời gian thực:
      - Liên kết (Data Association) các khung phát hiện qua từng frame bằng điểm kết hợp
        giữa IoU và khoảng cách Euclid tâm (Centroid Distance).
      - Làm mượt toạ độ khung và vận tốc bằng Trung bình trượt hàm mũ (EMA - Exponential
        Moving Average) để khung hình hiển thị 24-60 FPS mượt mà, không bị rung giật.
      - Nội suy tuyến tính ngắn hạn (Kalman-like Constant Velocity Prediction) giữa các
        lần suy luận AI liên tiếp.
    """

    def __init__(self, max_missing_sec=0.8, iou_threshold=0.2, smooth_alpha=0.65):
        self.max_missing_sec = max_missing_sec
        self.iou_threshold = iou_threshold
        self.smooth_alpha = smooth_alpha
        self._next_id = 1
        self._tracks = {}  # track_id -> dict
        self._lock = threading.Lock()

    def reset(self):
        with self._lock:
            self._tracks.clear()
            self._next_id = 1

    def update(self, detections, timestamp=None):
        """
        Cập nhật danh sách detections: list[(x1, y1, x2, y2) hoặc (x1, y1, x2, y2, conf)].
        Trả về danh sách tracks hiện hành: list[{"track_id", "box", "conf"}].
        """
        now = time.monotonic() if timestamp is None else timestamp
        parsed = []
        for det in detections:
            x1, y1, x2, y2 = (float(v) for v in det[:4])
            conf = float(det[4]) if len(det) >= 5 else 1.0
            parsed.append(([x1, y1, x2, y2], conf))

        with self._lock:
            track_ids = list(self._tracks.keys())
            matched_tracks = set()
            matched_dets = set()

            # Ghép cặp tham lam (Greedy Matching) theo ma trận điểm IoU + khoảng cách tâm
            candidates = []
            for t_id in track_ids:
                tr = self._tracks[t_id]
                t_box = tr["box"]
                tcx = 0.5 * (t_box[0] + t_box[2])
                tcy = 0.5 * (t_box[1] + t_box[3])
                diag = max(20.0, np.hypot(t_box[2] - t_box[0], t_box[3] - t_box[1]))

                for d_idx, (d_box, _) in enumerate(parsed):
                    iou = compute_iou(t_box, d_box)
                    dcx = 0.5 * (d_box[0] + d_box[2])
                    dcy = 0.5 * (d_box[1] + d_box[3])
                    dist_ratio = np.hypot(tcx - dcx, tcy - dcy) / diag
                    if iou >= self.iou_threshold or dist_ratio <= 0.75:
                        score = iou + max(0.0, 1.0 - dist_ratio) * 0.5
                        candidates.append((score, t_id, d_idx))

            candidates.sort(key=lambda item: item[0], reverse=True)
            a = self.smooth_alpha
            for _, t_id, d_idx in candidates:
                if t_id in matched_tracks or d_idx in matched_dets:
                    continue
                matched_tracks.add(t_id)
                matched_dets.add(d_idx)

                tr = self._tracks[t_id]
                d_box, conf = parsed[d_idx]
                dt = max(1e-3, now - tr["updated_at"])
                old_box = tr["box"]

                # Làm mượt vị trí (EMA) và ước lượng vận tốc khung hình
                new_box = [a * d_box[i] + (1.0 - a) * old_box[i] for i in range(4)]
                vel = [0.5 * tr["vel"][i] + 0.5 * ((new_box[i] - old_box[i]) / dt) for i in range(4)]
                tr["box"] = new_box
                tr["vel"] = vel
                tr["conf"] = conf
                tr["updated_at"] = now
                tr["last_seen"] = now

            # Tạo track mới cho các detection chưa có cặp
            for d_idx, (d_box, conf) in enumerate(parsed):
                if d_idx in matched_dets:
                    continue
                t_id = self._next_id
                self._next_id += 1
                self._tracks[t_id] = {
                    "id": t_id,
                    "box": list(d_box),
                    "vel": [0.0, 0.0, 0.0, 0.0],
                    "conf": conf,
                    "updated_at": now,
                    "last_seen": now,
                }

            # Loại bỏ các track đã biến mất quá max_missing_sec
            expired = [
                t_id
                for t_id, tr in self._tracks.items()
                if now - tr["last_seen"] > self.max_missing_sec
            ]
            for t_id in expired:
                del self._tracks[t_id]

            return self._export_locked(now, predict=False)

    def predict(self, timestamp=None):
        """Dự đoán vị trí khung mượt mà ở thời điểm hiện tại cho luồng render 24-60 FPS."""
        now = time.monotonic() if timestamp is None else timestamp
        with self._lock:
            return self._export_locked(now, predict=True)

    def _export_locked(self, now, predict=False):
        exported = []
        for t_id, tr in self._tracks.items():
            if now - tr["last_seen"] > self.max_missing_sec:
                continue
            dt = min(0.12, max(0.0, now - tr["updated_at"])) if predict else 0.0
            box = [int(round(tr["box"][i] + tr["vel"][i] * dt)) for i in range(4)]
            exported.append(
                {
                    "track_id": t_id,
                    "box": tuple(box),
                    "conf": tr["conf"],
                }
            )
        return exported


# ---------------------------------------------------------------------------
# HIỂN THỊ TRỰC QUAN (BOUNDING BOX & OVERLAY)
# ---------------------------------------------------------------------------
def draw_boxes(frame, boxes, color, exclude_zones=None, tracks=None):
    """
    Vẽ khung nhận diện người lên ảnh.
    Hỗ trợ cả danh sách `boxes` đơn thuần hoặc danh sách `tracks` có ID và độ tin cậy.
    """
    output = frame.copy()
    height, width = output.shape[:2]

    polygons = _to_pixel_polygons(exclude_zones, width, height)
    if polygons:
        overlay = output.copy()
        cv2.fillPoly(overlay, [p.astype(np.int32) for p in polygons], (128, 128, 128))
        output = cv2.addWeighted(overlay, 0.35, output, 0.65, 0)

    thickness = max(2, int(round(min(width, height) / 380)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.42, min(width, height) / 1100)

    if tracks:
        for item in tracks:
            x1, y1, x2, y2 = item["box"]
            cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
            label = f"#{item['track_id']} {int(round(item.get('conf', 1.0) * 100))}%"
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
            ly = max(th + 6, y1)
            cv2.rectangle(output, (x1, ly - th - 6), (x1 + tw + 8, ly), color, -1)
            cv2.putText(
                output,
                label,
                (x1 + 4, ly - 4),
                font,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    else:
        for item in boxes:
            x1, y1, x2, y2 = item[:4]
            cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
            if len(item) >= 5:
                label = f"{int(round(item[4] * 100))}%"
                (tw, th), _ = cv2.getTextSize(label, font, font_scale, 1)
                ly = max(th + 6, y1)
                cv2.rectangle(output, (x1, ly - th - 6), (x1 + tw + 8, ly), color, -1)
                cv2.putText(
                    output,
                    label,
                    (x1 + 4, ly - 4),
                    font,
                    font_scale,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
    return output


def _iter_video_frames(video_path, max_frames):
    """Sinh lần lượt (timestamp_giây, frame) từ file video."""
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
# VÙNG QUAN TÂM TỪNG BÀN (ROI POLYGON)
# ---------------------------------------------------------------------------
def normalize_tables(tables):
    """
    Chuẩn hoá danh sách vùng bàn (toạ độ 0..1).
    Chấp nhận:
      1) [{"id": "T1", "polygon": [[x, y], ...]}, ...]
      2) [{"id": "T1", "points": [[x, y], ...]}, ...]
      3) [[[x, y], ...], ...]
    """
    if tables is None:
        return []
    if not isinstance(tables, list):
        raise ValueError("Danh sách bàn không hợp lệ.")

    cleaned, used_ids = [], set()
    for index, item in enumerate(tables, start=1):
        if isinstance(item, dict):
            table_id = str(item.get("id") or f"T{index}").strip() or f"T{index}"
            polygon = item.get("polygon") if item.get("polygon") is not None else item.get("points")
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
    """Đọc danh sách bàn từ file JSON."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("tables", [])
    return normalize_tables(data)


def _tables_to_pixels(tables, width, height):
    """Đổi đa giác bàn chuẩn hoá (0..1) sang toạ độ pixel thực tế của khung hình."""
    result = []
    for table in tables:
        pts = np.array(
            [[x * width, y * height] for x, y in table["polygon"]], dtype=np.float32
        )
        result.append((table["id"], pts.reshape(-1, 1, 2)))
    return result


def _anchor_point(box, anchor=TABLE_ANCHOR):
    """Tính điểm đại diện của đối tượng người để kiểm tra thuộc vùng bàn nào."""
    x1, y1, x2, y2 = box[:4]
    if anchor == "foot":
        return (float((x1 + x2) / 2), float(y2))
    return (float((x1 + x2) / 2), float((y1 + y2) / 2))


def count_people_per_table(boxes, tables_px, anchor=TABLE_ANCHOR):
    """
    Kiểm tra từng người thuộc đa giác bàn nào bằng thuật toán Ray-Casting / Winding Number
    (`cv2.pointPolygonTest`). Hỗ trợ kiểm tra cả tâm người và điểm 1/3 dưới thân người
    để nhận diện chính xác khi khách ngồi ghế sát mép bàn.
    """
    counts = {table_id: 0 for table_id, _ in tables_px}
    for box in boxes:
        x1, y1, x2, y2 = box[:4]
        primary_pt = _anchor_point(box, anchor)
        lower_torso_pt = (float((x1 + x2) / 2), float(y1 + 0.72 * (y2 - y1)))
        for table_id, polygon in tables_px:
            if (
                cv2.pointPolygonTest(polygon, primary_pt, False) >= 0
                or cv2.pointPolygonTest(polygon, lower_torso_pt, False) >= 0
            ):
                counts[table_id] += 1
                break
    return counts


# ---------------------------------------------------------------------------
# BỘ THEO DÕI PHIÊN NGỒI & THỜI GIAN LƯU TRÚ (TABLE DWELL-TIME TRACKER)
# ---------------------------------------------------------------------------
class TableTracker:
    """
    Theo dõi trạng thái và thời gian ngồi của từng bàn theo chuỗi thời gian:
      - Hysteresis / Grace Window (`grace_sec`): giữ phiên ngồi ổn định nếu mô hình
        bị che khuất tạm thời vài khung hình.
      - Tính chính xác thời gian khách ngồi liên tục đến thời điểm hiện tại (`timestamp`).
    """

    def __init__(self, table_ids, grace_sec):
        self.table_ids = list(table_ids)
        self.grace_sec = grace_sec
        self._lock = threading.Lock()
        self._state = {
            table_id: {
                "start": None,
                "last_seen": None,
                "done": 0.0,
                "sessions": 0,
                "last_count": 0,
            }
            for table_id in self.table_ids
        }

    def sync_tables(self, table_ids):
        """Cập nhật danh sách bàn động ngay khi camera đang chạy mà không mất phiên bàn cũ."""
        new_ids = list(table_ids)
        with self._lock:
            new_state = {}
            for table_id in new_ids:
                if table_id in self._state:
                    new_state[table_id] = self._state[table_id]
                else:
                    new_state[table_id] = {
                        "start": None,
                        "last_seen": None,
                        "done": 0.0,
                        "sessions": 0,
                        "last_count": 0,
                    }
            self.table_ids = new_ids
            self._state = new_state

    def update(self, timestamp, counts):
        """Cập nhật số người quan sát được tại từng bàn ở thời điểm `timestamp`."""
        with self._lock:
            for table_id, st in self._state.items():
                c = int(counts.get(table_id, 0))
                st["last_count"] = c
                if c > 0:
                    if st["start"] is None:
                        st["start"] = timestamp
                        st["sessions"] += 1
                    elif timestamp - st["last_seen"] > self.grace_sec:
                        st["done"] += st["last_seen"] - st["start"]
                        st["start"] = timestamp
                        st["sessions"] += 1
                    st["last_seen"] = timestamp
                elif st["start"] is not None and timestamp - st["last_seen"] > self.grace_sec:
                    st["done"] += st["last_seen"] - st["start"]
                    st["start"] = None
                    st["last_seen"] = None
            return self._snapshot_locked(timestamp)

    def current_rows(self, timestamp=None):
        """Lấy snapshot đồng hồ thời gian thực ngay tại `timestamp` mà không cần chạy AI lại."""
        now = time.time() if timestamp is None else timestamp
        with self._lock:
            return self._snapshot_locked(now)

    def _snapshot_locked(self, now):
        rows = []
        for table_id in self.table_ids:
            st = self._state[table_id]
            active = st["start"] is not None
            if active:
                # Khi đang có khách thì đồng hồ nhảy liên tục theo `now`;
                # nếu đang trong khoảng grace (tạm khuất) thì giữ ở `last_seen`.
                effective_end = now if st["last_count"] > 0 else st["last_seen"]
                current = max(0.0, effective_end - st["start"])
            else:
                current = 0.0
            total = st["done"] + current
            rows.append(
                {
                    "id": table_id,
                    "occupied": active,
                    "person_count": st["last_count"],
                    "seated_seconds": round(current, 1),
                    "seated_time": format_duration(current),
                    "total_seconds": round(total, 1),
                    "total_time": format_duration(total),
                    "sessions": st["sessions"],
                }
            )
        return rows


_session_tracker = None
_session_lock = threading.Lock()


def get_session_tracker(table_ids):
    """Lấy tracker phiên hiện tại cho chế độ quét ảnh tĩnh."""
    global _session_tracker
    with _session_lock:
        if _session_tracker is None or _session_tracker.table_ids != list(table_ids):
            _session_tracker = TableTracker(table_ids, TABLE_GRACE_IMAGE_SEC)
        return _session_tracker


def reset_session_tracker():
    """Xoá toàn bộ thời gian ngồi đã cộng dồn."""
    global _session_tracker
    with _session_lock:
        _session_tracker = None


# ---------------------------------------------------------------------------
# VẼ BÀN LÊN KHUNG HÌNH
# ---------------------------------------------------------------------------
def draw_tables(frame, tables_px, snapshot):
    """Vẽ đa giác vùng bàn: Xanh lá = Trống, Xanh dương = Có người + thời gian ngồi."""
    if not tables_px:
        return frame
    output = frame.copy()
    height, width = output.shape[:2]
    info = {row["id"]: row for row in snapshot}

    overlay = output.copy()
    for table_id, polygon in tables_px:
        row = info.get(table_id, {"occupied": False, "person_count": 0, "seated_time": "00:00"})
        color = TABLE_BUSY_COLOR if row["occupied"] else TABLE_FREE_COLOR
        cv2.fillPoly(overlay, [polygon.astype(np.int32)], color)
    output = cv2.addWeighted(overlay, 0.24, output, 0.76, 0)

    thickness = max(2, int(round(min(width, height) / 380)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.48, min(width, height) / 920)

    for table_id, polygon in tables_px:
        row = info.get(table_id, {"occupied": False, "person_count": 0, "seated_time": "00:00"})
        color = TABLE_BUSY_COLOR if row["occupied"] else TABLE_FREE_COLOR
        contour = polygon.astype(np.int32)
        cv2.polylines(output, [contour], True, color, thickness)

        if row["occupied"]:
            text = f"{table_id}: {row['person_count']}P | {row['seated_time']}"
        else:
            text = f"{table_id}: EMPTY"

        moments = cv2.moments(contour)
        if moments["m00"] != 0:
            cx, cy = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        else:
            cx, cy = contour[:, 0, 0].mean(), contour[:, 0, 1].mean()

        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, 1)
        x = int(min(max(cx - tw / 2, 4), width - tw - 4))
        y = int(min(max(cy + th / 2, th + 4), height - baseline - 4))
        cv2.rectangle(output, (x - 5, y - th - 5), (x + tw + 5, y + baseline + 3), color, -1)
        cv2.putText(output, text, (x, y), font, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

    return output


# ---------------------------------------------------------------------------
# HÀM PHÂN TÍCH CHẾ ĐỘ 1: NHẬN DIỆN HÌNH ẢNH / VIDEO TĨNH
# ---------------------------------------------------------------------------
def analyze(
    file_path,
    max_capacity=DEFAULT_MAX_CAPACITY,
    exclude_zones=None,
    tables=None,
    tracker=None,
):
    """Phân tích một file ảnh hoặc video tải lên và xuất báo cáo nhận diện."""
    if max_capacity <= 0:
        raise ValueError("Sức chứa tối đa phải lớn hơn 0.")

    tables = normalize_tables(tables) if tables else []
    table_ids = [t["id"] for t in tables]

    ext = os.path.splitext(file_path)[1].lower()
    preview_name = None
    peak_time = None
    best_snapshot, final_snapshot = [], []
    t_start = time.perf_counter()

    if ext in IMAGE_EXTS:
        frame = cv2.imread(file_path)
        if frame is None:
            raise ValueError("Không đọc được file ảnh.")
        best_frame = frame
        best_boxes = detect_people(frame, exclude_zones, imgsz=INFERENCE_SIZE, return_conf=True)
        frames_analyzed = 1

        if tables:
            tracker = tracker or get_session_tracker(table_ids)
            h, w = frame.shape[:2]
            counts = count_people_per_table(best_boxes, _tables_to_pixels(tables, w, h))
            best_snapshot = final_snapshot = tracker.update(time.time(), counts)

    elif ext in VIDEO_EXTS:
        best_frame, best_boxes, frames_analyzed = None, [], 0
        video_tracker = TableTracker(table_ids, TABLE_GRACE_VIDEO_SEC) if tables else None
        max_frames = MAX_VIDEO_FRAMES_TABLES if tables else MAX_VIDEO_FRAMES

        for timestamp, frame in _iter_video_frames(file_path, max_frames):
            boxes = detect_people(frame, exclude_zones, imgsz=INFERENCE_SIZE, return_conf=True)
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

        preview_name = f"frame_{uuid.uuid4().hex[:12]}.jpg"
        cv2.imwrite(os.path.join(UPLOADS_DIR, preview_name), best_frame)

    else:
        raise ValueError(f"Định dạng '{ext}' không được hỗ trợ.")

    inference_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
    person_count = len(best_boxes)
    avg_conf = (
        round(sum(b[4] for b in best_boxes) / person_count * 100, 1)
        if person_count > 0
        else 0.0
    )
    occupancy_rate = round(person_count / max_capacity * 100, 1)
    level, label, color = classify_status(occupancy_rate)

    canvas = best_frame
    if tables:
        h, w = best_frame.shape[:2]
        canvas = draw_tables(best_frame, _tables_to_pixels(tables, w, h), best_snapshot)
    annotated = draw_boxes(canvas, best_boxes, color, exclude_zones)

    result_name = f"result_{uuid.uuid4().hex[:12]}.jpg"
    cv2.imwrite(os.path.join(RESULTS_DIR, result_name), annotated)

    occupied_tables = sum(1 for row in final_snapshot if row["occupied"])
    free_tables = len(tables) - occupied_tables
    return {
        "person_count": person_count,
        "avg_confidence": avg_conf,
        "inference_ms": inference_ms,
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
            "free": free_tables,
            "empty": free_tables,
        },
    }


# ---------------------------------------------------------------------------
# CÔNG CỤ VẼ BÀN TRÊN DÒNG LỆNH (CLI)
# ---------------------------------------------------------------------------
def _read_first_frame(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in VIDEO_EXTS:
        cap = cv2.VideoCapture(path)
        ok, frame = cap.read()
        cap.release()
        return frame if ok else None
    return cv2.imread(path)


def define_tables_interactive(image_path, save_path=None):
    image = _read_first_frame(image_path)
    if image is None:
        raise ValueError("Không đọc được ảnh/video để vẽ bàn.")

    height, width = image.shape[:2]
    scale = min(1.0, DISPLAY_MAX_W / width, DISPLAY_MAX_H / height)
    disp_w, disp_h = int(width * scale), int(height * scale)
    base = cv2.resize(image, (disp_w, disp_h)) if scale < 1 else image.copy()

    tables = []
    current = []
    window = "Ve vung ban (ROI)"

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and current:
            current.pop()

    def finish_current():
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
    help_text = (
        "LMB: add point | RMB/z: undo | Enter/n: finish table | "
        "d: delete last table | s: save+quit | q: quit"
    )
    saved = False

    while True:
        canvas = base.copy()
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
            cv2.putText(
                canvas,
                table["id"],
                (int(center[0]) - 10, int(center[1])),
                font,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if current:
            pts = np.array(current, dtype=np.int32)
            cv2.polylines(canvas, [pts], False, TABLE_BUSY_COLOR, 2)
            for point in current:
                cv2.circle(canvas, point, 4, TABLE_BUSY_COLOR, -1)

        cv2.rectangle(canvas, (0, 0), (disp_w, 26), (0, 0, 0), -1)
        cv2.putText(canvas, help_text, (8, 18), font, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow(window, canvas)
        key = cv2.waitKey(30) & 0xFF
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
    cv2.waitKey(1)

    if not saved:
        return None
    if save_path:
        save_tables(tables, save_path)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Nhận diện con người và theo dõi vùng bàn")
    parser.add_argument("path", help="Đường dẫn ảnh hoặc video .mp4")
    parser.add_argument("--capacity", type=int, default=DEFAULT_MAX_CAPACITY)
    parser.add_argument("--tables-file", default=None)
    parser.add_argument("--define-tables", action="store_true")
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
        print(
            f"Số người: {info['person_count']} | Tỷ lệ: {info['occupancy_rate']}% | "
            f"Trạng thái: {info['status']} | Suy luận: {info['inference_ms']} ms"
        )
