"""
app.py - Backend Flask cho hệ thống Nhận diện & Giám sát Khu vực / Bàn bằng AI (YOLOv8n).

Hỗ trợ 2 chế độ chính:
  1. Chế độ Nhận diện Hình ảnh / Video tĩnh (`POST /api/scan`)
  2. Chế độ Camera Trực tiếp 24+ FPS & Theo dõi Biến động Khu vực:
     - `GET  /api/camera/stream`    : Luồng video MJPEG trực tiếp liên tục (>= 24 FPS)
     - `GET  /api/camera/raw-frame` : Chụp khung hình gốc từ camera để vẽ vùng bàn trực tiếp
     - `POST /api/tables`           : Lưu & áp dụng nóng (Hot-Reload) vùng bàn ngay trên camera live
     - `GET  /api/camera/status`    : Báo cáo nhận diện thời gian thực, trạng thái bàn & nhật ký sự kiện
"""

from datetime import datetime
import json
import os
import uuid

from flask import Flask, Response, jsonify, render_template, request, url_for

import camera_monitor
import database
import detector

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # Giới hạn upload 100 MB

ALLOWED_EXTS = detector.IMAGE_EXTS | detector.VIDEO_EXTS
TABLES_FILE = os.path.join(detector.BASE_DIR, "tables.json")
DEFAULT_OVERSTAY_MINUTES = 45


class TableConfigurationError(RuntimeError):
    """Raised when a saved table configuration cannot be read safely."""


database.init_db()
live_camera = camera_monitor.LiveCameraMonitor()


def error(message, status_code=400):
    """Trả lỗi dạng JSON thống nhất cho frontend."""
    return jsonify({"error": message}), status_code


def _load_saved_tables():
    """Đọc tables.json nếu tồn tại, ngược lại trả về danh sách rỗng."""
    if not os.path.exists(TABLES_FILE):
        return []
    try:
        return detector.load_tables(TABLES_FILE)
    except (OSError, TypeError, ValueError) as exc:
        app.logger.exception("Could not load table configuration")
        raise TableConfigurationError(
            "Không thể đọc cấu hình vùng bàn; hãy kiểm tra tables.json."
        ) from exc


def _remove_failed_upload(path):
    try:
        os.remove(path)
    except FileNotFoundError:
        return
    except OSError:
        app.logger.exception("Could not remove failed upload %s", path)


@app.errorhandler(413)
def too_large(_):
    return error("File quá lớn (tối đa 100 MB).", 413)


@app.route("/")
def index():
    return render_template("index.html")


@app.get("/api/tables")
def get_tables():
    try:
        return jsonify({"tables": _load_saved_tables()})
    except TableConfigurationError as exc:
        return error(str(exc), 500)


@app.post("/api/tables")
def save_tables_api():
    """
    Lưu danh sách vùng bàn và cập nhật trực tiếp (Hot-Reload) lên luồng camera
    ngay cả khi camera đang quay liên tục (không cần ngắt kết nối).
    """
    data = request.get_json(silent=True)
    if not data or "tables" not in data:
        return error("Dữ liệu gửi lên thiếu trường 'tables'.")
    try:
        normalized = detector.normalize_tables(data["tables"])
        detector.save_tables(normalized, TABLES_FILE)
        detector.reset_session_tracker()
        live_camera.update_tables(normalized)
        return jsonify(
            {
                "message": f"Đã lưu và áp dụng {len(normalized)} vùng bàn.",
                "tables": normalized,
            }
        )
    except ValueError as exc:
        app.logger.warning("Rejected save_tables request: %s", exc)
        return error(str(exc), 422)


@app.post("/api/tables/reset")
def reset_tables_timer():
    detector.reset_session_tracker()
    live_camera.reset_table_timers()
    return jsonify({"message": "Đã đặt lại bộ đếm thời gian tất cả các bàn."})


@app.post("/api/camera/start")
def start_camera():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error("Dữ liệu kết nối camera không hợp lệ.")
    try:
        max_capacity = int(data.get("max_capacity", detector.DEFAULT_MAX_CAPACITY))
    except (TypeError, ValueError):
        return error("Sức chứa phải là số nguyên.")
    try:
        tables = _load_saved_tables()
        state = live_camera.start(data.get("url"), max_capacity, tables)
        return jsonify(state), 202
    except TableConfigurationError as exc:
        return error(str(exc), 500)
    except ValueError as exc:
        app.logger.warning("Rejected camera/start request (payload=%r): %s", data, exc)
        return error(str(exc), 422)
    except RuntimeError as exc:
        return error(str(exc), 409)


@app.post("/api/camera/stop")
def stop_camera():
    return jsonify(live_camera.stop())


@app.post("/api/camera/orientation")
def camera_orientation():
    data = request.get_json(silent=True) or {}
    try:
        result = live_camera.set_orientation(
            rotation=data.get("rotation"),
            auto_landscape=data.get("auto_landscape"),
        )
        return jsonify(result)
    except (TypeError, ValueError) as exc:
        return error(str(exc), 422)


@app.get("/api/camera/status")
def camera_status():
    overstay_minutes = request.args.get("overstay_minutes", DEFAULT_OVERSTAY_MINUTES)
    try:
        overstay_minutes = max(1, int(overstay_minutes))
    except (TypeError, ValueError):
        overstay_minutes = DEFAULT_OVERSTAY_MINUTES

    state = live_camera.snapshot()
    now = datetime.now()
    overstay_sec = overstay_minutes * 60

    for table in state["tables"]:
        order = database.get_latest_table_order(
            table["id"], table.get("session_started_at")
        )
        reference_time = (
            order["ordered_at"] if order else table.get("session_started_at")
        )
        elapsed_seconds = int(table.get("seated_seconds") or 0)
        if table["occupied"] and reference_time:
            try:
                started_at = datetime.strptime(reference_time, "%Y-%m-%d %H:%M:%S")
                elapsed_seconds = max(0, int((now - started_at).total_seconds()))
            except ValueError:
                pass
        table["last_order"] = order["order_text"] if order else None
        table["last_order_at"] = order["ordered_at"] if order else None
        table["minutes_since_order"] = elapsed_seconds // 60
        table["overstay"] = bool(
            table["occupied"] and (table.get("seated_seconds", 0) >= overstay_sec or elapsed_seconds >= overstay_sec)
        )
        table["order_alert"] = bool(table["occupied"] and elapsed_seconds >= 45 * 60)

    state["crowd_alert"] = state["occupancy_rate"] >= 75
    return jsonify(state)


@app.get("/api/camera/stream")
def camera_stream():
    """Phát luồng video MJPEG trực tiếp liên tục (>= 24 FPS)."""
    return Response(
        live_camera.stream_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/api/camera/frame")
def camera_frame():
    frame = live_camera.latest_frame()
    if frame is None:
        return error("Camera chưa có khung hình.", 404)
    return Response(
        frame,
        mimetype="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.get("/api/camera/raw-frame")
def camera_raw_frame():
    """Trả khung hình gốc sạch mới nhất từ camera để đặt/vẽ vùng bàn trực tiếp."""
    frame = live_camera.latest_raw_frame()
    if frame is None:
        return error("Camera chưa có khung hình gốc. Hãy kết nối camera trước.", 404)
    return Response(
        frame,
        mimetype="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )


@app.post("/api/orders")
def add_table_order():
    """Giữ endpoint tương thích cho bộ kiểm thử hiện có."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return error("Dữ liệu order không hợp lệ.")
    table_id = data.get("table_id")
    order_text = data.get("order_text")
    if not isinstance(table_id, str) or not isinstance(order_text, str):
        return error("Vui lòng chọn bàn và nhập nội dung order.")
    table_id = table_id.strip()
    order_text = order_text.strip()
    if not table_id or not order_text:
        return error("Vui lòng chọn bàn và nhập nội dung order.")
    if len(order_text) > 500:
        return error("Nội dung order không được vượt quá 500 ký tự.")

    state = live_camera.snapshot()
    table = next((row for row in state["tables"] if row["id"] == table_id), None)
    if state["state"] != "running" or table is None or not table["occupied"]:
        return error("Chỉ ghi nhận cho bàn đang có khách trong camera live.", 409)

    order_id, ordered_at = database.insert_table_order(table_id, order_text)
    return jsonify(
        {
            "id": order_id,
            "table_id": table_id,
            "order_text": order_text,
            "ordered_at": ordered_at,
            "message": f"Đã ghi order cho bàn {table_id}.",
        }
    ), 201


@app.post("/api/scan")
def scan():
    file = request.files.get("file")
    if file is None or not file.filename:
        return error("Vui lòng chọn một file ảnh hoặc video.")

    original_name = os.path.basename(file.filename)
    ext = os.path.splitext(original_name)[1].lower()
    if ext not in ALLOWED_EXTS:
        return error("Chỉ hỗ trợ ảnh (jpg, png, bmp, webp) và video mp4.")

    try:
        max_capacity = int(request.form.get("max_capacity", detector.DEFAULT_MAX_CAPACITY))
        overstay_minutes = int(request.form.get("overstay_minutes", DEFAULT_OVERSTAY_MINUTES))
    except ValueError:
        return error("Sức chứa và thời gian cảnh báo phải là số nguyên.")
    if max_capacity <= 0 or overstay_minutes <= 0:
        return error("Sức chứa và thời gian cảnh báo phải lớn hơn 0.")

    exclude_zones = None
    raw_zones = request.form.get("exclude_zones")
    if raw_zones:
        try:
            exclude_zones = json.loads(raw_zones)
        except json.JSONDecodeError:
            return error("exclude_zones không phải JSON hợp lệ.")

    raw_tables = request.form.get("tables")
    if raw_tables:
        try:
            tables = detector.normalize_tables(json.loads(raw_tables))
        except (json.JSONDecodeError, ValueError) as exc:
            return error(f"Cấu hình bàn không hợp lệ: {exc}")
    else:
        try:
            tables = _load_saved_tables()
        except TableConfigurationError as exc:
            return error(str(exc), 500)

    saved_name = f"{uuid.uuid4().hex}{ext}"
    saved_path = os.path.join(detector.UPLOADS_DIR, saved_name)
    file.save(saved_path)

    try:
        result = detector.analyze(
            saved_path,
            max_capacity=max_capacity,
            exclude_zones=exclude_zones,
            tables=tables if tables else None,
        )
    except ValueError as exc:
        _remove_failed_upload(saved_path)
        return error(str(exc), 422)
    except Exception:
        app.logger.exception("Lỗi khi xử lý ảnh/video")
        _remove_failed_upload(saved_path)
        return error("Có lỗi khi xử lý, vui lòng thử lại.", 500)

    overstay_sec = overstay_minutes * 60
    active_durations = []
    for t in result["tables"]:
        t["overstay"] = bool(t["occupied"] and t["seated_seconds"] >= overstay_sec)
        if t["occupied"]:
            active_durations.append(t["seated_seconds"])

    avg_dwell_sec = (
        round(sum(active_durations) / len(active_durations), 1)
        if active_durations
        else 0.0
    )

    log_id, timestamp = database.insert_log(
        original_name,
        result["person_count"],
        result["max_capacity"],
        result["occupancy_rate"],
        result["status"],
        result["tables"],
    )

    original_file = result["preview_image"] or saved_name

    return jsonify(
        {
            "id": log_id,
            "timestamp": timestamp,
            "image_name": original_name,
            "person_count": result["person_count"],
            "avg_confidence": result.get("avg_confidence", 0.0),
            "inference_ms": result.get("inference_ms", 0.0),
            "max_capacity": result["max_capacity"],
            "occupancy_rate": result["occupancy_rate"],
            "status": result["status"],
            "status_level": result["status_level"],
            "frames_analyzed": result["frames_analyzed"],
            "peak_time_sec": result["peak_time_sec"],
            "tables": result["tables"],
            "tables_summary": result["tables_summary"],
            "avg_dwell_time": detector.format_duration(avg_dwell_sec),
            "overstay_minutes": overstay_minutes,
            "original_url": url_for("static", filename=f"uploads/{original_file}"),
            "result_url": url_for("static", filename=f"results/{result['result_image']}"),
        }
    )


@app.get("/api/history")
def history():
    try:
        limit = int(request.args.get("limit", 20))
    except ValueError:
        limit = 20
    limit = max(1, min(limit, 100))
    return jsonify(database.get_recent_logs(limit))


if __name__ == "__main__":
    detector.get_model()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True, use_reloader=False)
