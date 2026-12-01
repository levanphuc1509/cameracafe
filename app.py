"""
app.py - Backend Flask.

Luồng xử lý: upload file -> đọc cấu hình bàn -> detector.analyze() -> kiểm tra overstay -> lưu SQLite -> trả JSON.

Endpoint:
  GET  /                 : trang dashboard
  GET  /api/tables       : lấy danh sách vùng bàn từ tables.json
  POST /api/tables       : lưu danh sách vùng bàn vào tables.json
  POST /api/tables/reset : reset bộ đếm thời gian ngồi của phiên ảnh
  POST /api/camera/start : kết nối tới camera IP Webcam trong mạng LAN
  POST /api/camera/stop  : ngắt kết nối camera
  GET  /api/camera/status: trạng thái camera, bàn, order và cảnh báo
  POST /api/orders       : ghi order thủ công cho bàn đang có khách
  POST /api/scan         : nhận file + max_capacity + overstay_minutes, trả kết quả chi tiết
  GET  /api/history      : danh sách các lần quét gần nhất
"""

import json
import os
import uuid

from datetime import datetime

from flask import Flask, Response, jsonify, render_template, request, url_for

import camera_monitor
import database
import detector

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # Giới hạn upload 100 MB

ALLOWED_EXTS = detector.IMAGE_EXTS | detector.VIDEO_EXTS
TABLES_FILE = os.path.join(detector.BASE_DIR, "tables.json")
DEFAULT_OVERSTAY_MINUTES = 45  # Cảnh báo nếu khách ngồi quá 45 phút


class TableConfigurationError(RuntimeError):
    """Raised when a saved table configuration cannot be read safely."""


# Đảm bảo bảng SQLite đã tồn tại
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
    data = request.get_json(silent=True)
    if not data or "tables" not in data:
        return error("Dữ liệu gửi lên thiếu trường 'tables'.")
    if live_camera.snapshot()["state"] in {
        "connecting",
        "running",
        "reconnecting",
        "stopping",
    }:
        return error("Hãy ngắt camera trước khi thay đổi vùng bàn.", 409)
    try:
        normalized = detector.normalize_tables(data["tables"])
        detector.save_tables(normalized, TABLES_FILE)
        detector.reset_session_tracker()
        return jsonify({"message": "Đã lưu cấu hình bàn.", "tables": normalized})
    except ValueError as exc:
        return error(str(exc), 422)


@app.post("/api/tables/reset")
def reset_tables_timer():
    detector.reset_session_tracker()
    live_camera.reset_table_timers()
    return jsonify({"message": "Đã reset bộ đếm thời gian tất cả các bàn."})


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
        return error(str(exc), 422)
    except RuntimeError as exc:
        return error(str(exc), 409)


@app.post("/api/camera/stop")
def stop_camera():
    return jsonify(live_camera.stop())


@app.get("/api/camera/status")
def camera_status():
    state = live_camera.snapshot()
    now = datetime.now()
    for table in state["tables"]:
        order = database.get_latest_table_order(
            table["id"], table.get("session_started_at")
        )
        reference_time = (
            order["ordered_at"] if order else table.get("session_started_at")
        )
        elapsed_seconds = 0
        if table["occupied"] and reference_time:
            started_at = datetime.strptime(reference_time, "%Y-%m-%d %H:%M:%S")
            elapsed_seconds = max(0, int((now - started_at).total_seconds()))
        table["last_order"] = order["order_text"] if order else None
        table["last_order_at"] = order["ordered_at"] if order else None
        table["minutes_since_order"] = elapsed_seconds // 60
        table["order_alert"] = bool(table["occupied"] and elapsed_seconds >= 45 * 60)
    state["crowd_alert"] = state["occupancy_rate"] >= 75
    return jsonify(state)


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


@app.post("/api/orders")
def add_table_order():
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
        return error("Chỉ ghi order cho bàn đang có khách trong camera live.", 409)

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
    # 1. Kiểm tra file upload
    file = request.files.get("file")
    if file is None or not file.filename:
        return error("Vui lòng chọn một file ảnh hoặc video.")

    original_name = os.path.basename(file.filename)
    ext = os.path.splitext(original_name)[1].lower()
    if ext not in ALLOWED_EXTS:
        return error("Chỉ hỗ trợ ảnh (jpg, png, bmp, webp) và video mp4.")

    # 2. Đọc sức chứa tối đa & ngưỡng cảnh báo ngồi lâu
    try:
        max_capacity = int(request.form.get("max_capacity", detector.DEFAULT_MAX_CAPACITY))
        overstay_minutes = int(request.form.get("overstay_minutes", DEFAULT_OVERSTAY_MINUTES))
    except ValueError:
        return error("Sức chứa và thời gian cảnh báo phải là số nguyên.")
    if max_capacity <= 0 or overstay_minutes <= 0:
        return error("Sức chứa và thời gian cảnh báo phải lớn hơn 0.")

    # 3. Vùng loại trừ (tuỳ chọn)
    exclude_zones = None
    raw_zones = request.form.get("exclude_zones")
    if raw_zones:
        try:
            exclude_zones = json.loads(raw_zones)
        except json.JSONDecodeError:
            return error("exclude_zones không phải JSON hợp lệ.")

    # 4. Nạp danh sách bàn (ưu tiên từ form gửi lên, nếu không có thì đọc từ tables.json)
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

    # 5. Lưu file upload
    saved_name = f"{uuid.uuid4().hex}{ext}"
    saved_path = os.path.join(detector.UPLOADS_DIR, saved_name)
    file.save(saved_path)

    # 6. Gọi module AI phân tích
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

    # 7. Gắn cờ cảnh báo ngồi quá lâu (Overstay Alert) & tính thời gian ngồi trung bình
    overstay_sec = overstay_minutes * 60
    active_durations = []
    for t in result["tables"]:
        t["overstay"] = bool(t["occupied"] and t["seated_seconds"] >= overstay_sec)
        if t["occupied"]:
            active_durations.append(t["seated_seconds"])

    avg_dwell_sec = round(sum(active_durations) / len(active_durations), 1) if active_durations else 0.0

    # 8. Lưu lịch sử vào SQLite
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
    app.run(host="127.0.0.1", port=5000, debug=False, use_reloader=False)