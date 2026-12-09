import io
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from contextlib import closing
from unittest.mock import patch

import database
import detector
from camera_monitor import validate_stream_url

TEST_DATABASE = tempfile.TemporaryDirectory(prefix="cameracafe-tests-")
database.DB_PATH = os.path.join(TEST_DATABASE.name, "test.db")
database.init_db()

import app as app_module


class LiveCameraTests(unittest.TestCase):
    def test_accepts_private_ip_webcam_url(self):
        url = "http://192.168.1.50:8080/video"
        self.assertEqual(validate_stream_url(url), url)
        self.assertEqual(validate_stream_url("192.168.1.50:8080"), url)
        self.assertEqual(validate_stream_url("http://192.168.1.50:8080/"), url)
        self.assertEqual(validate_stream_url("0"), "0")

    def test_person_tracker_smooths_and_assigns_consistent_id(self):
        tracker = detector.PersonTracker(max_missing_sec=1.0, iou_threshold=0.2, smooth_alpha=0.6)
        first = tracker.update([(100, 100, 200, 300, 0.88)], timestamp=10.0)
        second = tracker.update([(108, 102, 208, 302, 0.91)], timestamp=10.04)
        self.assertEqual(len(first), 1)
        self.assertEqual(len(second), 1)
        self.assertEqual(first[0]["track_id"], second[0]["track_id"])

    def test_hot_reload_tables_while_camera_running(self):
        client = app_module.app.test_client()
        original_tables_file = app_module.TABLES_FILE
        with tempfile.TemporaryDirectory() as temp_dir:
            app_module.TABLES_FILE = os.path.join(temp_dir, "tables.json")
            try:
                with app_module.live_camera._lock:
                    app_module.live_camera._state["state"] = "running"
                res = client.post(
                    "/api/tables",
                    json={"tables": [{"id": "T1", "points": [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]}]},
                )
                self.assertEqual(res.status_code, 200)
                self.assertEqual(len(res.get_json()["tables"]), 1)
            finally:
                app_module.TABLES_FILE = original_tables_file

    def test_rejects_non_lan_and_loopback_urls(self):
        for url in (
            "http://8.8.8.8/video",
            "http://127.0.0.1:8080/video",
            "file:///tmp/camera.mp4",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                validate_stream_url(url)

    def test_tracker_starts_a_new_session_after_a_long_observation_gap(self):
        tracker = detector.TableTracker(["T1"], grace_sec=6)
        first = tracker.update(100, {"T1": 1})[0]
        second = tracker.update(120, {"T1": 1})[0]

        self.assertEqual(first["sessions"], 1)
        self.assertEqual(second["sessions"], 2)
        self.assertEqual(second["seated_seconds"], 0.0)

    def test_table_normalizer_accepts_frontend_points(self):
        points = [[0, 0], [1, 0], [1, 1]]
        normalized = detector.normalize_tables([{"id": "T1", "points": points}])
        self.assertEqual(normalized[0]["polygon"], points)

    def test_table_normalizer_rejects_non_list_input(self):
        with self.assertRaises(ValueError):
            detector.normalize_tables({"tables": []})

    def test_latest_order_is_limited_to_the_current_table_session(self):
        previous_db_path = database.DB_PATH
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                database.DB_PATH = f"{temp_dir}\\orders.db"
                database.init_db()
                _, ordered_at = database.insert_table_order("T1", "Cà phê sữa")
                ordered_time = datetime.strptime(ordered_at, "%Y-%m-%d %H:%M:%S")

                self.assertEqual(
                    database.get_latest_table_order("T1", ordered_at)["order_text"],
                    "Cà phê sữa",
                )
                after_order = (ordered_time + timedelta(days=1)).strftime(
                    "%Y-%m-%d %H:%M:%S"
                )
                self.assertIsNone(database.get_latest_table_order("T1", after_order))
            finally:
                database.DB_PATH = previous_db_path


class ManagementApiTests(unittest.TestCase):
    def setUp(self):
        self.client = app_module.app.test_client()
        session_started_at = (datetime.now() - timedelta(minutes=46)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        with app_module.live_camera._lock:
            app_module.live_camera._state.update(
                {
                    "state": "running",
                    "error": None,
                    "last_frame_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "person_count": 2,
                    "max_capacity": 2,
                    "occupancy_rate": 100.0,
                    "status": "Đông đúc",
                    "status_level": "high",
                    "tables": [
                        {
                            "id": "T1",
                            "occupied": True,
                            "person_count": 2,
                            "seated_seconds": 46 * 60,
                            "seated_time": "46:00",
                            "sessions": 1,
                            "session_started_at": session_started_at,
                        }
                    ],
                }
            )
        with closing(database.get_connection()) as conn:
            conn.execute("DELETE FROM table_orders")
            conn.commit()

    def test_45_minute_no_order_and_crowd_alerts(self):
        response = self.client.get("/api/camera/status")
        status = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertTrue(status["crowd_alert"])
        self.assertTrue(status["tables"][0]["order_alert"])
        self.assertIsNone(status["tables"][0]["last_order"])

    def test_new_order_clears_the_45_minute_alert(self):
        response = self.client.post(
            "/api/orders",
            json={"table_id": "T1", "order_text": "Cà phê sữa"},
        )
        self.assertEqual(response.status_code, 201)

        status = self.client.get("/api/camera/status").get_json()
        self.assertEqual(status["tables"][0]["last_order"], "Cà phê sữa")
        self.assertFalse(status["tables"][0]["order_alert"])

    def test_camera_start_rejects_public_ip_addresses(self):
        response = self.client.post(
            "/api/camera/start",
            json={"url": "http://8.8.8.8/video"},
        )
        self.assertEqual(response.status_code, 422)

    def test_invalid_saved_table_configuration_returns_an_error(self):
        original_tables_file = app_module.TABLES_FILE
        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = os.path.join(temp_dir, "tables.json")
            with open(config_path, "w", encoding="utf-8") as config_file:
                config_file.write("{")
            app_module.TABLES_FILE = config_path
            try:
                response = self.client.get("/api/tables")
            finally:
                app_module.TABLES_FILE = original_tables_file

        self.assertEqual(response.status_code, 500)
        self.assertIn("error", response.get_json())

    def test_scan_removes_uploaded_file_when_analysis_fails(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            uploads_dir = os.path.join(temp_dir, "uploads")
            os.mkdir(uploads_dir)
            original_tables_file = app_module.TABLES_FILE
            app_module.TABLES_FILE = os.path.join(temp_dir, "missing-tables.json")
            try:
                with patch.object(detector, "UPLOADS_DIR", uploads_dir):
                    with patch.object(
                        detector, "analyze", side_effect=RuntimeError("test failure")
                    ):
                        response = self.client.post(
                            "/api/scan",
                            data={"file": (io.BytesIO(b"test"), "sample.png")},
                            content_type="multipart/form-data",
                        )
            finally:
                app_module.TABLES_FILE = original_tables_file

            self.assertEqual(response.status_code, 500)
            self.assertEqual(os.listdir(uploads_dir), [])


if __name__ == "__main__":
    unittest.main()
