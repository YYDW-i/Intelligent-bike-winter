import importlib.util
import json
import socket
import sys
import threading
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from urllib.request import Request, urlopen
from unittest.mock import patch

import numpy as np


class _EncodedFrame:
    def tobytes(self):
        return b"jpeg"


def _load_bike_task():
    cv2_stub = types.ModuleType("cv2")
    cv2_stub.VideoCapture = lambda *args: None
    cv2_stub.FONT_HERSHEY_SIMPLEX = 0
    cv2_stub.IMWRITE_JPEG_QUALITY = 1
    cv2_stub.COLOR_BGR2HSV = 2
    cv2_stub.circle = lambda frame, *args, **kwargs: frame
    cv2_stub.line = lambda frame, *args, **kwargs: frame
    cv2_stub.putText = lambda frame, *args, **kwargs: frame
    cv2_stub.polylines = lambda frame, *args, **kwargs: frame
    cv2_stub.imencode = lambda *args, **kwargs: (True, _EncodedFrame())
    cv2_stub.getPerspectiveTransform = lambda *args, **kwargs: np.eye(3)

    sklearn_stub = types.ModuleType("sklearn")
    cluster_stub = types.ModuleType("sklearn.cluster")
    cluster_stub.KMeans = object
    sklearn_stub.cluster = cluster_stub

    serial_stub = types.ModuleType("serial")
    serial_stub.Serial = object

    replacements = {
        "cv2": cv2_stub,
        "sklearn": sklearn_stub,
        "sklearn.cluster": cluster_stub,
        "serial": serial_stub,
    }
    original_modules = {name: sys.modules.get(name) for name in replacements}
    sys.modules.update(replacements)
    try:
        module_path = Path(__file__).resolve().parents[1] / "bike_task.py"
        spec = importlib.util.spec_from_file_location("bike_task_under_test", module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        for name, original_module in original_modules.items():
            if original_module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original_module


bike_task = _load_bike_task()


class _SerialRecorder:
    def __init__(self):
        self.writes = []

    def write(self, data):
        self.writes.append(data)

    def flushOutput(self):
        return None


class BikeTaskTests(unittest.TestCase):
    def make_bike(self):
        bike = bike_task.Bike_class.__new__(bike_task.Bike_class)
        bike.img_size = (640, 480)
        bike.dynamic_center_x = 320
        bike.bike_args = SimpleNamespace(find_current_x_delta_x=160)
        bike.leftx_mean = 180
        bike.rightx_mean = 460
        bike.left_detect_sign = 0
        bike.right_detect_sign = 0
        bike.waiting_for_green = False
        return bike

    def test_find_current_x_uses_bottom_and_rejects_empty_regions(self):
        bike = self.make_bike()
        bike.edges = np.zeros((480, 640), dtype=np.uint8)
        bike.edges[0:80, 200] = 255
        self.assertFalse(bike.img_find_current_x())
        self.assertEqual(bike.leftx_mean, 180)
        self.assertEqual(bike.rightx_mean, 460)

        bike.edges[400:480, 200] = 255
        bike.edges[400:480, 420] = 255
        self.assertTrue(bike.img_find_current_x())
        self.assertLessEqual(abs(bike.leftx_mean - 200), 2)
        self.assertLessEqual(abs(bike.rightx_mean - 420), 2)

    def test_hough_filter_leaves_final_error_decision_to_sliding_windows(self):
        bike = self.make_bike()
        bike.state = bike_task.State.center
        bike.double_line_sign = 0
        bike.line_points_x = [200]
        bike.left_line_x = []
        bike.right_line_x = []
        bike.warp_img = None
        bike.y = 160
        bike.error_flag = 1

        self.assertTrue(bike.img_HoughLines_filter())
        self.assertEqual(bike.error_flag, 1)
        self.assertEqual(bike.left_detect_sign, 1)
        self.assertEqual(bike.right_detect_sign, 0)

    def test_sliding_windows_keeps_previous_fit_when_one_side_is_missing(self):
        bike = self.make_bike()
        bike.state = bike_task.State.center
        bike.task = 0
        bike.y = 160
        bike.edges = np.zeros((480, 640), dtype=np.uint8)
        bike.edges[:, 200] = 255
        bike.leftx_mean = 200
        bike.rightx_mean = 420
        bike.left_fit = None
        bike.right_fit = np.array([0.0, 0.0, 420.0])
        previous_right_fit = bike.right_fit.copy()
        bike.left_point_source = None
        bike.right_point_source = (420, 160)
        bike.error_flag = 1
        bike.point_reverse_perspective = lambda point: (int(point[0]), int(point[1]))

        self.assertTrue(bike.img_swap_windows())
        self.assertEqual(bike.error_flag, 0)
        self.assertIsNotNone(bike.left_fit)
        np.testing.assert_array_equal(bike.right_fit, previous_right_fit)

    def test_sliding_windows_fails_when_center_has_no_usable_fit(self):
        bike = self.make_bike()
        bike.state = bike_task.State.center
        bike.task = 0
        bike.y = 160
        bike.edges = np.zeros((480, 640), dtype=np.uint8)
        bike.left_fit = None
        bike.right_fit = None
        bike.error_flag = 0
        bike.point_reverse_perspective = lambda point: point

        self.assertFalse(bike.img_swap_windows())
        self.assertEqual(bike.error_flag, 1)

    def test_task_numbers_follow_competition_order(self):
        self.assertEqual(
            (
                bike_task.TASK_TRAFFIC_LIGHT,
                bike_task.TASK_OBSTACLE,
                bike_task.TASK_SPEED_BUMP,
                bike_task.TASK_SPRINT,
                bike_task.TASK_STOP_LINE,
                bike_task.TASK_FINISHED,
            ),
            tuple(range(6)),
        )

    def test_traffic_light_stops_on_red_and_starts_on_green(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_TRAFFIC_LIGHT
        bike.ser = _SerialRecorder()
        bike.bike_args = SimpleNamespace(
            traffic_light_confirm_frames=2,
            traffic_light_stop_data=b"stop",
            traffic_light_start_data=b"start",
        )
        bike.last_traffic_light_sign = bike_task.TRAFFIC_LIGHT_NONE
        bike.catch_traffic_light_time = 0
        bike.img_traffic_light_detect = lambda: bike_task.TRAFFIC_LIGHT_RED

        self.assertFalse(bike.traffic_light_detect_task())
        self.assertTrue(bike.traffic_light_detect_task())
        self.assertEqual(bike.task, bike_task.TASK_TRAFFIC_LIGHT)
        self.assertTrue(bike.waiting_for_green)
        self.assertEqual(bike.ser.writes, [b"stop"])

        bike.img_traffic_light_detect = lambda: bike_task.TRAFFIC_LIGHT_GREEN
        self.assertFalse(bike.traffic_light_detect_task())
        self.assertTrue(bike.traffic_light_detect_task())
        self.assertEqual(bike.task, bike_task.TASK_OBSTACLE)
        self.assertFalse(bike.waiting_for_green)
        self.assertEqual(bike.ser.writes, [b"stop", b"start"])

    def test_steering_packet_is_suppressed_while_waiting_for_green(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_TRAFFIC_LIGHT
        bike.waiting_for_green = True
        bike.error_flag = 0
        bike.ser = _SerialRecorder()

        bike.serial_send_x()

        self.assertEqual(bike.ser.writes, [])

    def test_steering_packet_exists_in_every_moving_task(self):
        moving_tasks = (
            bike_task.TASK_TRAFFIC_LIGHT,
            bike_task.TASK_OBSTACLE,
            bike_task.TASK_SPEED_BUMP,
            bike_task.TASK_SPRINT,
            bike_task.TASK_STOP_LINE,
        )
        for task in moving_tasks:
            with self.subTest(task=task):
                bike = self.make_bike()
                bike.task = task
                bike.error_flag = 0
                bike.x_error = 0
                bike.x_error_last = 100
                bike.followlanes_only = 1
                bike.ser = _SerialRecorder()

                bike.serial_send_x()

                self.assertEqual(len(bike.ser.writes), 1)

    def test_speed_bump_slows_then_accelerates_after_ten_seconds(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_SPEED_BUMP
        bike.ser = _SerialRecorder()
        bike.bike_args = SimpleNamespace(
            speed_bump_slowdown_data=b"slow",
            speed_bump_slowdown_seconds=10.0,
            speedup_data=b"speed",
            stop_line=b"stop",
        )
        bike.wait_speed_bump_clear_flag = 0
        bike.speed_bump_slowdown_start_time = None
        bike.stop_line_times = 0
        bike.img_yellow_line_detect = lambda: True

        with patch.object(bike_task.time, "monotonic", return_value=100.0):
            self.assertTrue(bike.speed_bump_detect_task())
        self.assertEqual(bike.task, bike_task.TASK_SPRINT)
        self.assertEqual(bike.ser.writes, [b"slow"])
        self.assertFalse(bike.stop_line_detect_task())
        self.assertEqual(bike.ser.writes, [b"slow"])

        bike.img_yellow_line_detect = lambda: False
        with patch.object(bike_task.time, "monotonic", return_value=109.9):
            self.assertFalse(bike.speed_bump_recovery_task())
        self.assertEqual(bike.wait_speed_bump_clear_flag, 0)
        self.assertEqual(bike.ser.writes, [b"slow"])

        with patch.object(bike_task.time, "monotonic", return_value=110.0):
            self.assertTrue(bike.speed_bump_recovery_task())
        self.assertEqual(bike.task, bike_task.TASK_STOP_LINE)
        self.assertEqual(bike.ser.writes, [b"slow", b"speed"])

        bike.img_yellow_line_detect = lambda: True
        self.assertTrue(bike.stop_line_detect_task())
        self.assertEqual(bike.task, bike_task.TASK_FINISHED)
        self.assertEqual(bike.ser.writes, [b"slow", b"speed", b"stop"])

    def test_main_delays_stop_line_check_until_frame_after_speedup(self):
        bike = self.make_bike()
        bike.error_flag = 0
        calls = []
        bike.traffic_light_detect_task = lambda: False
        bike.img_preprocess = lambda: None
        bike.img_HoughLines = lambda: None
        bike.img_HoughLines_filter = lambda: True
        bike.img_swap_windows = lambda: True
        bike.img_get_error_x = lambda: None
        bike.serial_send_x = lambda: None
        bike.detect_block_task = lambda: None
        bike.img_dynamic_center_task = lambda: None
        bike.img_transition_line_task = lambda: None
        bike.speed_bump_detect_task = lambda: False
        bike.speed_bump_recovery_task = lambda: calls.append("speedup") or True
        bike.stop_line_detect_task = lambda: calls.append("stop") or True
        fake_cap = SimpleNamespace(read=lambda: (True, np.zeros((480, 640, 3), dtype=np.uint8)))

        with patch.object(bike_task, "cap", fake_cap):
            self.assertTrue(bike.main_task())

        self.assertEqual(calls, ["speedup"])

    def test_debug_stream_binds_only_to_loopback(self):
        bike = self.make_bike()
        bike.img = None
        bike.warp_img = None
        bike.edges = None
        bike.left_fit = None
        bike.right_fit = None
        bike.state = bike_task.State.center
        bike.task = 0
        bike.error_flag = 0
        bike.x_error = 0
        bike.x_error1 = -12
        bike.debug_stream_server = None
        bike.debug_stream_thread = None
        bike.debug_stream_frames = (None, None, None)
        bike.debug_stream_frame_id = 0
        bike.debug_stream_last_update = 0.0
        bike.debug_stream_interval = 0.0
        bike.debug_stream_lock = threading.Lock()

        self.assertTrue(bike.start_debug_stream(0))
        try:
            self.assertEqual(bike.debug_stream_server.server_address[0], "127.0.0.1")
            port = bike.debug_stream_server.server_address[1]
            with urlopen(f"http://127.0.0.1:{port}/", timeout=2) as response:
                debug_page = response.read().decode("utf-8")
                self.assertEqual(response.status, 200)
                self.assertEqual(
                    response.headers.get_content_type(),
                    "text/html",
                )
            self.assertIn('canvas id="overlay"', debug_page)
            self.assertIn('id="stream"', debug_page)
            self.assertIn('/stream.mjpg?view=${streamView}', debug_page)
            self.assertIn('id="xErrorValue"', debug_page)
            self.assertIn('id="taskValue"', debug_page)

            with socket.create_connection(("127.0.0.1", port), timeout=2) as client:
                client.sendall(
                    b"\t\x00\x00\tGET / HTTP/1.1\r\n"
                    b"Host: 127.0.0.1\r\nConnection: close\r\n\r\n"
                )
                response = bytearray()
                while chunk := client.recv(4096):
                    response.extend(chunk)
            self.assertIn(b"HTTP/1.1 200", response[:128])

            with urlopen(f"http://127.0.0.1:{port}/telemetry", timeout=2) as response:
                telemetry = json.loads(response.read().decode("utf-8"))
            self.assertEqual(telemetry["x_error1"], -12)
            self.assertEqual(telemetry["task"], bike_task.TASK_TRAFFIC_LIGHT)
            self.assertEqual(telemetry["perspective_api"], 1)
            self.assertEqual(telemetry["stream_frame_id"], 0)
            self.assertIsNone(telemetry["stream_frame_age_ms"])

            with urlopen(f"http://127.0.0.1:{port}/logs?after=0", timeout=2) as response:
                logs = json.loads(response.read().decode("utf-8"))
            self.assertIn("items", logs)
            self.assertIn("last_id", logs)

            expected_result = {
                "points": [[100, 100], [500, 100], [50, 450], [550, 450]],
                "destination": [[220, 250], [420, 250], [220, 479], [420, 479]],
            }
            with patch.object(bike, "set_perspective", return_value=expected_result) as setter:
                request = Request(
                    f"http://127.0.0.1:{port}/set_perspective",
                    data=json.dumps({"points": expected_result["points"]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urlopen(request, timeout=2) as response:
                    result = json.loads(response.read().decode("utf-8"))
                self.assertEqual(result, expected_result)
                setter.assert_called_once_with(expected_result["points"])

            self.assertTrue(bike.update_debug_stream())
            self.assertEqual(bike.debug_stream_frame_id, 1)
            self.assertEqual(len(bike.debug_stream_frames), 3)
            with urlopen(
                f"http://127.0.0.1:{port}/stream.mjpg?view=1",
                timeout=2,
            ) as response:
                self.assertEqual(response.readline(), b"--frame\r\n")
        finally:
            bike.stop_debug_stream()

    def test_debug_pixel_returns_bgr_rgb_and_hsv(self):
        bike = self.make_bike()
        bike.img = np.zeros((480, 640, 3), dtype=np.uint8)
        bike.img[20, 10] = [7, 8, 9]
        with patch.object(
            bike_task.cv2,
            "cvtColor",
            return_value=np.uint8([[[11, 22, 33]]]),
            create=True,
        ):
            result = bike.get_debug_pixel(0, 10, 20)

        self.assertEqual(result["bgr"], [7, 8, 9])
        self.assertEqual(result["rgb"], [9, 8, 7])
        self.assertEqual(result["hsv"], [11, 22, 33])

    def test_get_warp_matrix_prefers_existing_npy(self):
        bike = self.make_bike()
        matrix = np.diag([2.0, 3.0, 1.0])
        with (
            patch.object(bike_task.Path, "is_file", return_value=True),
            patch.object(bike_task.np, "load", return_value=matrix) as load,
            patch.object(bike_task.cv2, "getPerspectiveTransform") as transform,
        ):
            bike.get_warp_M()

        load.assert_called_once()
        self.assertFalse(load.call_args.kwargs["allow_pickle"])
        transform.assert_not_called()
        np.testing.assert_array_equal(bike.M, matrix)
        np.testing.assert_allclose(bike.M_inverse, np.linalg.inv(matrix))

    def test_get_warp_matrix_uses_original_points_when_npy_is_missing(self):
        bike = self.make_bike()
        forward = np.diag([2.0, 2.0, 1.0])
        reverse = np.diag([0.5, 0.5, 1.0])
        with (
            patch.object(bike_task.Path, "is_file", return_value=False),
            patch.object(bike_task.np, "load") as load,
            patch.object(
                bike_task.cv2,
                "getPerspectiveTransform",
                side_effect=[forward, reverse],
            ) as transform,
            patch.object(bike_task, "debug_print"),
        ):
            bike.get_warp_M()

        load.assert_not_called()
        self.assertEqual(transform.call_count, 2)
        source = np.float32([[172, 330], [461, 330], [75, 475], [546, 475]])
        destination = np.float32([[220, 250], [420, 250], [220, 480], [420, 480]])
        np.testing.assert_array_equal(transform.call_args_list[0].args[0], source)
        np.testing.assert_array_equal(transform.call_args_list[0].args[1], destination)
        np.testing.assert_array_equal(transform.call_args_list[1].args[0], destination)
        np.testing.assert_array_equal(transform.call_args_list[1].args[1], source)
        np.testing.assert_array_equal(bike.M, forward)
        np.testing.assert_array_equal(bike.M_inverse, reverse)
        np.testing.assert_array_equal(bike.M_inverse_list, reverse.flatten())

    def test_perspective_points_are_ordered_independent_of_click_order(self):
        points = [[550, 450], [100, 100], [50, 450], [500, 100]]
        ordered = bike_task.Bike_class.order_perspective_points(points)
        np.testing.assert_array_equal(
            ordered,
            np.float32([[100, 100], [500, 100], [50, 450], [550, 450]]),
        )

    def test_set_perspective_saves_and_hot_updates_matrix(self):
        bike = self.make_bike()
        points = [[550, 450], [100, 100], [50, 450], [500, 100]]
        with (
            patch.object(bike_task.np, "save") as save,
            patch.object(bike_task.os, "replace") as replace,
            patch.object(bike_task, "debug_print"),
        ):
            result = bike.set_perspective(points)

        np.testing.assert_array_equal(bike.M, np.eye(3))
        np.testing.assert_array_equal(bike.M_inverse, np.eye(3))
        self.assertEqual(result["destination"][-1], [420, 479])
        save.assert_called_once()
        replace.assert_called_once()


if __name__ == "__main__":
    unittest.main()
