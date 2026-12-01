"""
database.py - Quản lý SQLite lưu lịch sử các lần quét và trạng thái từng bàn.

Bảng scan_logs:
  id, timestamp, image_name, person_count, max_capacity, occupancy_rate, status, tables_json
"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "cafe_crowd.db")


def get_connection():
    """Mở kết nối SQLite; row_factory giúp truy cập cột theo tên."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Tạo bảng scan_logs nếu chưa tồn tại (gọi 1 lần khi khởi động app)."""
    with closing(get_connection()) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_logs (
                id             INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp      TEXT    NOT NULL,
                image_name     TEXT    NOT NULL,
                person_count   INTEGER NOT NULL,
                max_capacity   INTEGER NOT NULL,
                occupancy_rate REAL    NOT NULL,
                status         TEXT    NOT NULL,
                tables_json    TEXT    DEFAULT '[]'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS table_orders (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                table_id    TEXT    NOT NULL,
                order_text  TEXT    NOT NULL,
                ordered_at  TEXT    NOT NULL
            )
            """
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_table_orders_lookup "
            "ON table_orders(table_id, ordered_at DESC)"
        )
        # Tự động thêm cột tables_json nếu DB cũ chưa có
        columns = [row["name"] for row in conn.execute("PRAGMA table_info(scan_logs)").fetchall()]
        if "tables_json" not in columns:
            conn.execute("ALTER TABLE scan_logs ADD COLUMN tables_json TEXT DEFAULT '[]'")
        conn.commit()


def insert_log(image_name, person_count, max_capacity, occupancy_rate, status, tables=None):
    """Thêm 1 bản ghi; trả về (id, timestamp) của bản ghi vừa tạo."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    tables_str = json.dumps(tables or [], ensure_ascii=False)
    with closing(get_connection()) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scan_logs
                (timestamp, image_name, person_count, max_capacity, occupancy_rate, status, tables_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (timestamp, image_name, person_count, max_capacity, occupancy_rate, status, tables_str),
        )
        conn.commit()
        return cursor.lastrowid, timestamp


def get_recent_logs(limit=20):
    """Lấy các lần quét gần nhất (mới nhất trước) dưới dạng list[dict]."""
    with closing(get_connection()) as conn:
        rows = conn.execute(
            "SELECT * FROM scan_logs ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
    result = []
    for row in rows:
        item = dict(row)
        try:
            item["tables"] = json.loads(item.get("tables_json") or "[]")
        except json.JSONDecodeError:
            item["tables"] = []
        result.append(item)
    return result


def insert_table_order(table_id, order_text):
    """Lưu order thủ công và trả về timestamp của bản ghi."""
    ordered_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with closing(get_connection()) as conn:
        cursor = conn.execute(
            "INSERT INTO table_orders (table_id, order_text, ordered_at) VALUES (?, ?, ?)",
            (table_id, order_text, ordered_at),
        )
        conn.commit()
        return cursor.lastrowid, ordered_at


def get_latest_table_order(table_id, session_started_at=None):
    """Lấy order mới nhất của bàn, giới hạn trong phiên ngồi hiện tại nếu có."""
    query = "SELECT order_text, ordered_at FROM table_orders WHERE table_id = ?"
    params = [table_id]
    if session_started_at:
        query += " AND ordered_at >= ?"
        params.append(session_started_at)
    query += " ORDER BY ordered_at DESC, id DESC LIMIT 1"
    with closing(get_connection()) as conn:
        row = conn.execute(query, params).fetchone()
    return dict(row) if row else None