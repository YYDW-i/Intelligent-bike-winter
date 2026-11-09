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

try:
    import cv2 as real_cv2
except ImportError:
    real_cv2 = None


class _EncodedFrame:
    def tobytes(self):
        return b"jpeg"


def _load_bike_task():
    cv2_stub = types.ModuleType("cv2")
    cv2_stub.VideoCapture = lambda *args: None
    cv2_stub.FONT_HERSHEY_SIMPLEX = 0
    cv2_stub.LINE_AA = 16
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
        raise AssertionError("禁止使用会丢弃待发送数据的 flushOutput()")

    def reset_output_buffer(self):
        raise AssertionError("禁止清空串口发送缓冲区")


class BikeTaskTests(unittest.TestCase):
    def make_bike(self):
        bike = bike_task.Bike_class.__new__(bike_task.Bike_class)
        bike.debug_stream_lifecycle_lock = threading.Lock()
        bike.perspective_lock = threading.Lock()
        bike.pending_perspective = None
        bike.M = np.diag([2.0, 2.0, 1.0])
        bike.M_inverse = np.diag([0.5, 0.5, 1.0])
        bike.M_inverse_list = bike.M_inverse.flatten()
        bike.img_size = (640, 480)
        bike.dynamic_center_x = 320
        bike.bike_args = SimpleNamespace(find_current_x_delta_x=160)
        bike.state = bike_task.State.center
        bike.task = bike_task.TASK_TRAFFIC_LIGHT
        bike.y = 160
        bike.y1 = 150
        bike.bottom_y = 440
        bike.leftx_mean = 180
        bike.rightx_mean = 460
        bike.left_fit = None
        bike.right_fit = None
        bike.left_fit_valid = False
        bike.right_fit_valid = False
        bike.left_fit_residual = None
        bike.right_fit_residual = None
        bike.left_fit_y_range = None
        bike.right_fit_y_range = None
        bike.left_fit_missed_frames = 0
        bike.right_fit_missed_frames = 0
        bike.lane_width_px = None
        bike.lane_pair_valid = False
        bike.warp_img = None
        bike.edges = None
        bike.line_points_x = []
        bike.left_line_x = []
        bike.right_line_x = []
        bike.left_detect_sign = 0
        bike.right_detect_sign = 0
        bike.double_line_sign = 0
        bike.left_point_source = None
        bike.right_point_source = None
        bike.catch_point_source = None
        bike.dynamic_shift_x = 0
        bike.bottom_dis = 0
        bike.x_mean = None
        bike.x_mean1 = None
        bike.x_error = None
        bike.last_x_error = None
        bike.x_error1 = 0
        bike.x_error_last = 100
        bike.error_flag = 0
        bike.control_target_valid = False
        bike.last_control_mode = None
        bike.record_flag = 0
        bike.error_x_save_list = []
        bike.x_mean_list = []
        bike.leftx_mean_list = []
        bike.rightx_mean_list = []
        bike.avoidance_state_just_entered = False
        bike.side_rest_start_flag = 0
        bike.side_rest_time = 0
        bike.waiting_for_green = False
        bike.wait_green_time = -1
        bike.detect_stop_line_flag = 0
        bike.detect_stop_line_current_time = 0
        bike.detect_stop_line_time = 5
        bike.speed_bump_line_times = 0
        bike.stop_line_times = 0
        return bike

    @staticmethod
    def add_vertical_lane(edges, x, x_offsets=(0,)):
        for x_offset in x_offsets:
            edges[:, x + x_offset] = 255

    def test_init_initializes_lane_validity_and_control_state(self):
        fake_serial = _SerialRecorder()
        with (
            patch.object(bike_task, "KMeans", return_value=SimpleNamespace()),
            patch.object(bike_task.Bike_class, "get_warp_M"),
            patch.object(bike_task.serial, "Serial", return_value=fake_serial),
        ):
            bike = bike_task.Bike_class()

        self.assertFalse(bike.left_fit_valid)
        self.assertFalse(bike.right_fit_valid)
        self.assertIsNone(bike.lane_width_px)
        self.assertIsNone(bike.left_fit_residual)
        self.assertIsNone(bike.right_fit_residual)
        self.assertIsNone(bike.left_fit_y_range)
        self.assertIsNone(bike.right_fit_y_range)
        self.assertEqual(bike.left_fit_missed_frames, 0)
        self.assertEqual(bike.right_fit_missed_frames, 0)
        self.assertFalse(bike.control_target_valid)
        self.assertIsNone(bike.pending_perspective)
        self.assertEqual(bike.speed_bump_line_times, 0)
        self.assertEqual(bike.stop_line_times, 0)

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

    def test_hough_candidate_selection_uses_fit_then_mean_then_median(self):
        bike = self.make_bike()

        selected = bike._select_hough_x(
            [120, 205, 280],
            np.array([0.0, 0.0, 200.0]),
            150,
        )
        self.assertEqual(selected, 205)

        selected = bike._select_hough_x(
            [120, 205, 280],
            np.array([np.nan, 0.0, 0.0]),
            190,
        )
        self.assertEqual(selected, 205)

        selected = bike._select_hough_x([100, 130, 290], None, 0)
        self.assertEqual(selected, 130)
        self.assertEqual(bike._select_hough_x([177], None, 0), 177)

    def test_hough_filter_uses_historical_fit_instead_of_candidate_mean(self):
        bike = self.make_bike()
        bike.double_line_sign = 0
        bike.line_points_x = [120, 205, 280]
        bike.left_line_x = []
        bike.right_line_x = []
        bike.left_fit = np.array([0.0, 0.0, 200.0])
        bike.warp_img = None

        self.assertTrue(bike.img_HoughLines_filter())
        self.assertEqual(bike.leftx_mean, 205)
        self.assertEqual(bike.left_detect_sign, 1)

    def test_sliding_window_exception_rolls_back_partial_fit_update(self):
        bike = self.make_bike()
        bike.state = bike_task.State.center
        bike.edges = np.zeros((480, 640), dtype=np.uint8)
        self.add_vertical_lane(bike.edges, 200)
        self.add_vertical_lane(bike.edges, 440)
        bike.leftx_mean = 200
        bike.rightx_mean = 440
        bike.left_fit = np.array([0.0, 0.0, 198.0])
        bike.right_fit = np.array([0.0, 0.0, 442.0])
        bike.left_point_source = (198, 160)
        bike.right_point_source = (442, 160)
        bike.lane_width_px = 244.0
        previous_left_fit = bike.left_fit.copy()
        previous_right_fit = bike.right_fit.copy()

        calls = 0

        def fail_on_right_lane(point):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("逆透视失败")
            return point

        bike.point_reverse_perspective = fail_on_right_lane

        self.assertFalse(bike.img_swap_windows())

        np.testing.assert_array_equal(bike.left_fit, previous_left_fit)
        np.testing.assert_array_equal(bike.right_fit, previous_right_fit)
        self.assertEqual(bike.left_point_source, (198, 160))
        self.assertEqual(bike.right_point_source, (442, 160))
        self.assertEqual(bike.lane_width_px, 244.0)
        self.assertFalse(bike.left_fit_valid)
        self.assertFalse(bike.right_fit_valid)
        self.assertEqual(bike.error_flag, 1)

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

    def test_sliding_windows_keeps_stale_fit_but_marks_missing_side_invalid(self):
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
        bike.right_fit_valid = True
        bike.lane_width_px = 220.0
        previous_right_fit = bike.right_fit.copy()
        bike.left_point_source = None
        bike.right_point_source = (420, 160)
        bike.error_flag = 1
        bike.point_reverse_perspective = lambda point: (int(point[0]), int(point[1]))

        self.assertTrue(bike.img_swap_windows())
        self.assertEqual(bike.error_flag, 0)
        self.assertIsNotNone(bike.left_fit)
        self.assertTrue(bike.left_fit_valid)
        self.assertFalse(bike.right_fit_valid)
        self.assertEqual(bike.right_fit_missed_frames, 1)
        np.testing.assert_array_equal(bike.right_fit, previous_right_fit)

    def test_sliding_windows_rejects_local_noise_and_preserves_history(self):
        bike = self.make_bike()
        bike.state = bike_task.State.left
        bike.task = bike_task.TASK_OBSTACLE
        bike.edges = np.zeros((480, 640), dtype=np.uint8)
        bike.edges[420:450, 200] = 255
        bike.leftx_mean = 200
        bike.left_fit = np.array([0.0, 0.0, 200.0])
        bike.left_fit_valid = True
        bike.left_fit_missed_frames = 0
        previous_left_fit = bike.left_fit.copy()
        bike.point_reverse_perspective = lambda point: point

        self.assertFalse(bike.img_swap_windows())
        self.assertTrue(bike.error_flag)
        self.assertFalse(bike.left_fit_valid)
        self.assertEqual(bike.left_fit_missed_frames, 1)
        np.testing.assert_array_equal(bike.left_fit, previous_left_fit)

    def test_sliding_windows_rejects_implausible_one_frame_jump(self):
        bike = self.make_bike()
        bike.state = bike_task.State.left
        bike.task = bike_task.TASK_OBSTACLE
        bike.edges = np.zeros((480, 640), dtype=np.uint8)
        self.add_vertical_lane(bike.edges, 280)
        bike.leftx_mean = 280
        bike.left_fit = np.array([0.0, 0.0, 200.0])
        bike.left_fit_valid = True
        previous_left_fit = bike.left_fit.copy()
        bike.point_reverse_perspective = lambda point: point

        self.assertFalse(bike.img_swap_windows())
        self.assertFalse(bike.left_fit_valid)
        np.testing.assert_array_equal(bike.left_fit, previous_left_fit)

    def test_sliding_windows_rejects_jump_after_one_missing_frame(self):
        bike = self.make_bike()
        bike.state = bike_task.State.left
        bike.task = bike_task.TASK_OBSTACLE
        bike.leftx_mean = 200
        bike.left_fit = np.array([0.0, 0.0, 200.0])
        bike.left_fit_valid = True
        previous_left_fit = bike.left_fit.copy()
        bike.point_reverse_perspective = lambda point: point

        bike.edges = np.zeros((480, 640), dtype=np.uint8)
        bike.edges[420:450, 200] = 255
        self.assertFalse(bike.img_swap_windows())
        self.assertEqual(bike.left_fit_missed_frames, 1)

        bike.edges.fill(0)
        self.add_vertical_lane(bike.edges, 280)
        bike.leftx_mean = 280
        self.assertFalse(bike.img_swap_windows())
        self.assertFalse(bike.left_fit_valid)
        self.assertEqual(bike.left_fit_missed_frames, 2)
        np.testing.assert_array_equal(bike.left_fit, previous_left_fit)

    def test_sliding_window_recentering_uses_median_against_outliers(self):
        bike = self.make_bike()
        bike.state = bike_task.State.left
        bike.task = bike_task.TASK_OBSTACLE
        bike.edges = np.zeros((480, 640), dtype=np.uint8)
        self.add_vertical_lane(bike.edges, 200, (-1, 0, 1, 30))
        bike.leftx_mean = 200
        bike.point_reverse_perspective = lambda point: point

        self.assertTrue(bike.img_swap_windows())
        self.assertTrue(bike.left_fit_valid)
        self.assertEqual(int(bike.leftx_mean), 200)
        self.assertIsNotNone(bike.left_fit_residual)
        self.assertEqual(bike.left_fit_y_range, (0, 479))

    def test_sliding_window_quality_checks_are_symmetric_for_right_lane(self):
        bike = self.make_bike()
        bike.state = bike_task.State.right
        bike.task = bike_task.TASK_OBSTACLE
        bike.edges = np.zeros((480, 640), dtype=np.uint8)
        self.add_vertical_lane(bike.edges, 440)
        bike.rightx_mean = 440
        bike.point_reverse_perspective = lambda point: point

        self.assertTrue(bike.img_swap_windows())
        self.assertTrue(bike.right_fit_valid)
        previous_right_fit = bike.right_fit.copy()

        bike.edges = np.zeros((480, 640), dtype=np.uint8)
        bike.edges[420:450, 440] = 255
        bike.rightx_mean = 440
        self.assertFalse(bike.img_swap_windows())
        self.assertFalse(bike.right_fit_valid)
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

    def test_lane_width_updates_only_from_plausible_current_pair(self):
        bike = self.make_bike()
        bike.left_fit_valid = True
        bike.right_fit_valid = True
        bike.left_fit = np.array([0.0, 0.0, 200.0])
        bike.right_fit = np.array([0.0, 0.0, 440.0])

        self.assertTrue(bike._update_lane_width(35))
        self.assertEqual(bike.lane_width_px, 240.0)

        bike.right_fit = np.array([0.0, 0.0, 100.0])
        self.assertFalse(bike._update_lane_width(35))
        self.assertEqual(bike.lane_width_px, 240.0)

        bike.right_fit = np.array([0.0, 0.0, 600.0])
        self.assertFalse(bike._update_lane_width(35))
        self.assertEqual(bike.lane_width_px, 240.0)

        # 三个控制高度的中位宽度仍接近历史值，但离散过大时也必须拒绝。
        bike.lane_width_px = 220.0
        bike.right_fit = np.polyfit(
            [bike.y1, bike.y, bike.bottom_y],
            [380.0, 420.0, 500.0],
            2,
        )
        self.assertFalse(bike._update_lane_width(35))
        self.assertEqual(bike.lane_width_px, 220.0)

    def test_rejected_lane_pair_rolls_back_both_histories(self):
        bike = self.make_bike()
        bike.state = bike_task.State.center
        bike.task = bike_task.TASK_OBSTACLE
        bike.edges = np.zeros((480, 640), dtype=np.uint8)
        self.add_vertical_lane(bike.edges, 250)
        self.add_vertical_lane(bike.edges, 390)
        bike.leftx_mean = 250
        bike.rightx_mean = 390
        bike.left_fit = np.array([0.0, 0.0, 205.0])
        bike.right_fit = np.array([0.0, 0.0, 440.0])
        bike.left_fit_valid = False
        bike.right_fit_valid = False
        bike.left_fit_missed_frames = 8
        bike.right_fit_missed_frames = 8
        bike.lane_width_px = 235.0
        bike.left_point_source = (205, 160)
        bike.right_point_source = (440, 160)
        previous_left_fit = bike.left_fit.copy()
        previous_right_fit = bike.right_fit.copy()
        previous_left_point = bike.left_point_source
        previous_right_point = bike.right_point_source
        bike.point_reverse_perspective = lambda point: (
            int(point[0]),
            int(point[1]),
        )

        self.assertFalse(bike.img_swap_windows())

        self.assertFalse(bike.lane_pair_valid)
        self.assertFalse(bike.left_fit_valid)
        self.assertFalse(bike.right_fit_valid)
        self.assertEqual(bike.left_fit_missed_frames, 9)
        self.assertEqual(bike.right_fit_missed_frames, 9)
        self.assertEqual(bike.error_flag, 1)
        np.testing.assert_array_equal(bike.left_fit, previous_left_fit)
        np.testing.assert_array_equal(bike.right_fit, previous_right_fit)
        self.assertEqual(bike.left_point_source, previous_left_point)
        self.assertEqual(bike.right_point_source, previous_right_point)
        self.assertEqual(bike.lane_width_px, 235.0)

        # 下一帧Hough必须参考回滚后的x=205，而不是被拒绝的新fit x=255。
        bike.line_points_x = [205, 255]
        bike.left_line_x = []
        bike.right_line_x = []
        bike.warp_img = None
        self.assertTrue(bike.img_HoughLines_filter())
        self.assertEqual(bike.leftx_mean, 205)

    def test_center_control_uses_only_current_valid_lanes(self):
        cases = (
            (
                "double",
                np.array([0.0, 0.0, 200.0]),
                np.array([0.0, 0.0, 440.0]),
                True,
                True,
                True,
            ),
            (
                "left_only",
                np.array([0.0, 0.0, 200.0]),
                np.array([0.0, 0.0, 600.0]),
                True,
                False,
                False,
            ),
            (
                "right_only",
                np.array([0.0, 0.0, 20.0]),
                np.array([0.0, 0.0, 440.0]),
                False,
                True,
                False,
            ),
        )
        for name, left_fit, right_fit, left_valid, right_valid, pair_valid in cases:
            with self.subTest(name=name):
                bike = self.make_bike()
                bike.state = bike_task.State.center
                bike.left_fit = left_fit
                bike.right_fit = right_fit
                bike.left_fit_valid = left_valid
                bike.right_fit_valid = right_valid
                bike.lane_pair_valid = pair_valid
                bike.lane_width_px = 240.0
                bike.point_reverse_perspective = lambda point: point

                with patch.object(bike_task, "debug_print"):
                    self.assertTrue(bike.img_get_error_x())

                self.assertTrue(bike.control_target_valid)
                self.assertEqual(bike.error_flag, 0)
                self.assertAlmostEqual(bike.x_mean1, 320.0)
                self.assertAlmostEqual(bike.x_error, 0.0)

    def test_center_single_lane_without_width_has_no_control_target(self):
        bike = self.make_bike()
        bike.state = bike_task.State.center
        bike.left_fit = np.array([0.0, 0.0, 200.0])
        bike.right_fit = np.array([0.0, 0.0, 600.0])
        bike.left_fit_valid = True
        bike.right_fit_valid = False
        bike.lane_width_px = None
        bike.point_reverse_perspective = lambda point: point

        with patch.object(bike_task, "debug_print"):
            self.assertFalse(bike.img_get_error_x())

        self.assertEqual(bike.error_flag, 1)
        self.assertFalse(bike.control_target_valid)
        self.assertIsNone(bike.x_mean1)
        self.assertIsNone(bike.x_error)

    def test_obstacle_switch_initializes_continuous_offset_and_resets_phase(self):
        cases = (
            (20, bike_task.State.left, bike_task.State.right),
            (245, bike_task.State.right, bike_task.State.left),
        )
        for block_x, detected_side, follow_state in cases:
            with self.subTest(follow_state=follow_state):
                bike = self.make_bike()
                bike.task = bike_task.TASK_OBSTACLE
                bike.state = bike_task.State.center
                bike.img = np.zeros((480, 640, 3), dtype=np.uint8)
                bike.left_point_source = (100, 180)
                bike.right_point_source = (500, 180)
                bike.leftx_mean = 200
                bike.rightx_mean = 440
                bike.left_fit = np.array([0.0, 0.0, 200.0])
                bike.right_fit = np.array([0.0, 0.0, 440.0])
                bike.left_fit_valid = True
                bike.right_fit_valid = True
                bike.lane_pair_valid = True
                bike.lane_width_px = 240.0
                bike.control_target_valid = True
                bike.bike_args = SimpleNamespace(
                    block_detect_y=180,
                    block_detect_delta_y=80,
                    block_h_upper=20,
                    blue_low=np.array([90, 120, 70]),
                    blue_upper=np.array([125, 255, 255]),
                    shifted_x=17,
                    block_avoid_data=b"slow",
                )
                bike.block_detect_times = 0
                bike.last_block_state = detected_side
                bike.catch_block_times = 1
                bike.skip_block_nums = 1
                bike.followlanes_only = 1
                bike.skip_frame_times = 31
                bike.side_rest_start_flag = 1
                bike.side_rest_time = 27
                bike.ser = _SerialRecorder()

                blue_mask = np.zeros((80, 286), dtype=np.uint8)
                blue_mask[10:40, block_x:block_x + 20] = 255
                contour = object()
                with (
                    patch.object(
                        bike_task.cv2,
                        "cvtColor",
                        return_value=blue_mask,
                        create=True,
                    ),
                    patch.object(bike_task.cv2, "inRange", return_value=blue_mask, create=True),
                    patch.object(
                        bike_task.cv2,
                        "findContours",
                        return_value=([contour], None),
                        create=True,
                    ),
                    patch.object(
                        bike_task.cv2,
                        "boundingRect",
                        return_value=(block_x, 10, 20, 30),
                        create=True,
                    ),
                    patch.object(bike_task.cv2, "RETR_EXTERNAL", 0, create=True),
                    patch.object(bike_task.cv2, "CHAIN_APPROX_SIMPLE", 0, create=True),
                    patch.object(bike_task, "debug_print"),
                ):
                    self.assertTrue(bike.detect_block_task())

                self.assertEqual(bike.state, follow_state)
                self.assertEqual(bike.skip_frame_times, 0)
                self.assertEqual(bike.side_rest_start_flag, 0)
                self.assertEqual(bike.side_rest_time, 0)
                self.assertGreater(bike.dynamic_shift_x, 0)
                self.assertEqual(
                    bike.bike_args.shifted_x + bike.dynamic_shift_x,
                    bike.to_center_x,
                )
                initial_dynamic_shift = bike.dynamic_shift_x
                self.assertTrue(bike.avoidance_state_just_entered)
                bike.img_transition_line_task()
                self.assertFalse(bike.avoidance_state_just_entered)
                self.assertEqual(bike.skip_frame_times, 0)
                self.assertEqual(bike.dynamic_shift_x, initial_dynamic_shift)

    def test_obstacle_transition_freezes_when_control_target_is_invalid(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_OBSTACLE
        bike.state = bike_task.State.left
        bike.control_target_valid = False
        bike.avoidance_state_just_entered = False
        bike.skip_frame_times = 12
        bike.dynamic_shift_x = 80
        bike.side_rest_start_flag = 0

        bike.img_transition_line_task()

        self.assertEqual(bike.skip_frame_times, 12)
        self.assertEqual(bike.dynamic_shift_x, 80)

    def test_transition_interpolation_is_bounded_and_has_trusted_timeout(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_OBSTACLE
        bike.state = bike_task.State.left_to_center
        bike.control_target_valid = True
        bike.left_fit_valid = True
        bike.right_fit_valid = True
        bike.lane_pair_valid = True
        bike.double_line_sign = 1
        bike.x_error1 = 35
        bike.shift_to_center_x = 120
        bike.initial_skip_frame_times_back = 75
        bike.skip_frame_times = 74
        bike.y = 270
        bike.followlanes_only = 0
        bike.skip_block_nums = 0
        bike.ser = _SerialRecorder()
        bike.bike_args = SimpleNamespace(block_speedup_data=b"speed")

        bike.img_transition_line_task()
        self.assertEqual(bike.dynamic_shift_x, 100)
        self.assertEqual(bike.state, bike_task.State.left_to_center)

        bike.skip_frame_times = 149
        bike.img_transition_line_task()

        self.assertEqual(bike.state, bike_task.State.center)
        self.assertEqual(bike.dynamic_shift_x, 0)
        self.assertEqual(bike.task, bike_task.TASK_SPEED_BUMP)
        self.assertEqual(bike.ser.writes, [b"speed"])

    def test_transition_timeout_requires_current_reliable_double_lines(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_OBSTACLE
        bike.state = bike_task.State.right_to_center
        bike.control_target_valid = True
        bike.left_fit_valid = True
        bike.right_fit_valid = False
        bike.lane_pair_valid = False
        bike.double_line_sign = 1
        bike.x_error1 = 35
        bike.shift_to_center_x = 120
        bike.initial_skip_frame_times_back = 75
        bike.skip_frame_times = 149
        bike.y = 160
        bike.skip_block_nums = 0
        bike.ser = _SerialRecorder()
        bike.bike_args = SimpleNamespace(block_speedup_data=b"speed")

        bike.img_transition_line_task()

        self.assertEqual(bike.state, bike_task.State.right_to_center)
        self.assertEqual(bike.dynamic_shift_x, 80)
        self.assertEqual(bike.ser.writes, [])

    def test_interpolation_clamps_progress_to_configured_range(self):
        bike = self.make_bike()

        self.assertEqual(bike.interpolate_value(0, 60, 75, 150), 60)
        self.assertEqual(bike.interpolate_value(0, 60, 75, -10), 0)
        self.assertEqual(bike.interpolate_inv(0, 60, 75, 150), 0)
        self.assertEqual(bike.interpolate_inv(0, 60, 75, -10), 60)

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

    def test_traffic_light_stops_on_red_and_uses_ten_second_start_fallback(self):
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
        with patch.object(bike_task.time, "monotonic", return_value=100.0):
            self.assertTrue(bike.traffic_light_detect_task())
        self.assertEqual(bike.task, bike_task.TASK_TRAFFIC_LIGHT)
        self.assertTrue(bike.waiting_for_green)
        self.assertEqual(bike.ser.writes, [b"stop"])

        bike.img_traffic_light_detect = lambda: bike_task.TRAFFIC_LIGHT_GREEN
        with patch.object(bike_task.time, "monotonic", return_value=105.0):
            self.assertFalse(bike.traffic_light_detect_task())
        self.assertEqual(bike.task, bike_task.TASK_TRAFFIC_LIGHT)
        self.assertEqual(bike.ser.writes, [b"stop"])

        bike.img_traffic_light_detect = lambda: bike_task.TRAFFIC_LIGHT_NONE
        with patch.object(bike_task.time, "monotonic", return_value=111.0):
            self.assertTrue(bike.traffic_light_detect_task())
        self.assertEqual(bike.task, bike_task.TASK_OBSTACLE)
        self.assertFalse(bike.waiting_for_green)
        self.assertEqual(bike.ser.writes, [b"stop", b"start"])

    def test_traffic_light_starts_after_two_consecutive_green_frames(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_TRAFFIC_LIGHT
        bike.ser = _SerialRecorder()
        bike.bike_args = SimpleNamespace(
            traffic_light_confirm_frames=2,
            traffic_light_stop_data=b"stop",
            traffic_light_start_data=b"start",
        )
        bike.waiting_for_green = True
        bike.wait_green_time = 100.0
        bike.last_traffic_light_sign = bike_task.TRAFFIC_LIGHT_NONE
        bike.catch_traffic_light_time = 0
        bike.img_traffic_light_detect = lambda: bike_task.TRAFFIC_LIGHT_GREEN

        with patch.object(bike_task.time, "monotonic", return_value=101.0):
            self.assertFalse(bike.traffic_light_detect_task())
        bike.img_traffic_light_detect = lambda: bike_task.TRAFFIC_LIGHT_NONE
        with patch.object(bike_task.time, "monotonic", return_value=101.2):
            self.assertFalse(bike.traffic_light_detect_task())
        bike.img_traffic_light_detect = lambda: bike_task.TRAFFIC_LIGHT_GREEN
        with patch.object(bike_task.time, "monotonic", return_value=101.5):
            self.assertFalse(bike.traffic_light_detect_task())
        with patch.object(bike_task.time, "monotonic", return_value=102.0):
            self.assertTrue(bike.traffic_light_detect_task())

        self.assertEqual(bike.task, bike_task.TASK_OBSTACLE)
        self.assertFalse(bike.waiting_for_green)
        self.assertEqual(bike.ser.writes, [b"start"])

    def test_steering_packet_is_suppressed_while_waiting_for_green(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_TRAFFIC_LIGHT
        bike.waiting_for_green = True
        bike.error_flag = 0
        bike.control_target_valid = True
        bike.x_error = 0
        bike.ser = _SerialRecorder()

        bike.serial_send_x()

        self.assertEqual(bike.ser.writes, [])

    def test_steering_packet_is_suppressed_for_invalid_current_target(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_OBSTACLE
        bike.error_flag = 0
        bike.control_target_valid = False
        bike.x_error = 25
        bike.followlanes_only = 1
        bike.ser = _SerialRecorder()

        self.assertFalse(bike.serial_send_x())

        self.assertEqual(bike.ser.writes, [])
        self.assertEqual(bike.x_error1, 0)

    def test_steering_packet_preserves_gains_limits_and_wire_format(self):
        cases = (
            ("normal_negative", 10, 1, -18, b"\xA5\x00\xFF\xEE"),
            ("normal_positive", -10, 1, 20, b"\xA5\x00\x00\x14"),
            ("avoidance_gain", 10, 0, -20, b"\xA5\x00\xFF\xEC"),
            ("negative_limit", 1000, 1, -60, b"\xA5\x00\xFF\xC4"),
            ("positive_limit", -1000, 1, 50, b"\xA5\x00\x00\x32"),
        )
        for name, x_error, followlanes_only, expected_value, expected_packet in cases:
            with self.subTest(name=name):
                bike = self.make_bike()
                bike.task = bike_task.TASK_OBSTACLE
                bike.error_flag = 0
                bike.control_target_valid = True
                bike.x_error = x_error
                bike.x_error_last = 100
                bike.followlanes_only = followlanes_only
                bike.ser = _SerialRecorder()

                self.assertTrue(bike.serial_send_x())

                self.assertEqual(bike.x_error1, expected_value)
                self.assertEqual(bike.ser.writes, [expected_packet])

    def test_steering_change_is_limited_to_five_per_frame(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_OBSTACLE
        bike.error_flag = 0
        bike.control_target_valid = True
        bike.followlanes_only = 1
        bike.x_error_last = 0
        bike.ser = _SerialRecorder()

        bike.x_error = 1000
        self.assertTrue(bike.serial_send_x())
        self.assertEqual(bike.x_error1, -5)
        self.assertEqual(bike.ser.writes[-1], b"\xA5\x00\xFF\xFB")

        bike.x_error = -1000
        self.assertTrue(bike.serial_send_x())
        self.assertEqual(bike.x_error1, 0)
        self.assertEqual(bike.ser.writes[-1], b"\xA5\x00\x00\x00")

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
                bike.control_target_valid = True
                bike.x_error = 0
                bike.x_error_last = 100
                bike.followlanes_only = 1
                bike.ser = _SerialRecorder()

                bike.serial_send_x()

                self.assertEqual(len(bike.ser.writes), 1)

    def test_serial_writes_never_discard_pending_output(self):
        source = (Path(__file__).resolve().parents[1] / "bike_task.py").read_text(
            encoding="utf-8"
        )

        self.assertNotIn(".flushOutput(", source)
        self.assertNotIn(".reset_output_buffer(", source)

    def test_horizontal_line_filter_checks_angle_and_coverage(self):
        horizontal = np.array([[[10, 20, 150, 25]]], dtype=np.int32)
        too_short = np.array([[[10, 20, 100, 20]]], dtype=np.int32)
        too_steep = np.array([[[10, 20, 150, 100]]], dtype=np.int32)

        self.assertTrue(bike_task.Bike_class._has_horizontal_line(horizontal, 115, 15))
        self.assertFalse(bike_task.Bike_class._has_horizontal_line(too_short, 115, 15))
        self.assertFalse(bike_task.Bike_class._has_horizontal_line(too_steep, 115, 15))
        self.assertFalse(bike_task.Bike_class._has_horizontal_line(None, 115, 15))

    def test_yellow_line_hough_uses_named_parameters_and_direction_filter(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_STOP_LINE
        bike.state = bike_task.State.center
        bike.img = np.zeros((480, 640, 3), dtype=np.uint8)
        bike.error_flag = 0
        bike.left_fit_valid = True
        bike.right_fit_valid = True
        bike.lane_pair_valid = True
        bike.left_point_source = (100, 400)
        bike.right_point_source = (540, 400)
        bike.bike_args = SimpleNamespace(
            stop_line1_detect_y=400,
            yellow_low=np.array([20, 90, 100]),
            yellow_upper=np.array([35, 255, 255]),
            black_low=np.array([0, 0, 0]),
            black_upper=np.array([180, 255, 30]),
            horizontal_line_hough_threshold=140,
            horizontal_line_min_length=115,
            horizontal_line_max_gap=10,
            horizontal_line_min_span=115,
            horizontal_line_max_angle_deg=15,
        )
        mask = np.zeros((80, 480), dtype=np.uint8)
        horizontal = np.array([[[10, 40, 300, 42]]], dtype=np.int32)
        vertical = np.array([[[20, 0, 20, 79]]], dtype=np.int32)

        with (
            patch.object(bike_task.cv2, "cvtColor", return_value=mask, create=True),
            patch.object(bike_task.cv2, "inRange", return_value=mask, create=True),
            patch.object(
                bike_task.cv2,
                "HoughLinesP",
                side_effect=(horizontal, vertical),
                create=True,
            ) as hough,
        ):
            self.assertTrue(bike.img_yellow_line_detect())

        self.assertEqual(hough.call_count, 2)
        for hough_call in hough.call_args_list:
            self.assertEqual(len(hough_call.args), 1)
            self.assertEqual(hough_call.kwargs["rho"], 1)
            self.assertAlmostEqual(hough_call.kwargs["theta"], np.pi / 180)
            self.assertEqual(hough_call.kwargs["threshold"], 140)
            self.assertEqual(hough_call.kwargs["minLineLength"], 115)
            self.assertEqual(hough_call.kwargs["maxLineGap"], 10)

    @unittest.skipIf(real_cv2 is None, "当前Python环境未安装真实OpenCV")
    def test_real_opencv_detects_synthetic_yellow_horizontal_line(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_STOP_LINE
        bike.state = bike_task.State.center
        bike.img = np.zeros((480, 640, 3), dtype=np.uint8)
        real_cv2.line(bike.img, (100, 430), (540, 430), (0, 255, 255), 5)
        bike.error_flag = 0
        bike.left_fit_valid = True
        bike.right_fit_valid = True
        bike.lane_pair_valid = True
        bike.left_point_source = (100, 400)
        bike.right_point_source = (540, 400)
        bike.bike_args = bike_task.Bike_args()

        with patch.object(bike_task, "cv2", real_cv2):
            self.assertTrue(bike.img_yellow_line_detect())

    def test_speed_bump_skips_slow_then_speeds_up_and_stops_after_delay(self):
        bike = self.make_bike()
        bike.task = bike_task.TASK_SPEED_BUMP
        bike.ser = _SerialRecorder()
        bike.bike_args = SimpleNamespace(
            speed_bump_slowdown_data=b"slow",
            speed_bump_slowdown_seconds=10.0,
            speedup_data=b"speed",
            stop_line=b"stop",
            yellow_line_confirm_frames=2,
        )
        bike.wait_speed_bump_clear_flag = 0
        bike.speed_bump_slowdown_start_time = None
        detections = iter((True, False, True, True))
        bike.img_yellow_line_detect = lambda: next(detections)

        self.assertFalse(bike.speed_bump_detect_task())
        self.assertFalse(bike.speed_bump_detect_task())
        self.assertFalse(bike.speed_bump_detect_task())
        with patch.object(bike_task.time, "monotonic", return_value=100.0):
            self.assertTrue(bike.speed_bump_detect_task())
        self.assertEqual(bike.task, bike_task.TASK_SPRINT)
        self.assertEqual(bike.ser.writes, [])
        self.assertFalse(bike.stop_line_detect_task())
        self.assertEqual(bike.ser.writes, [])

        bike.img_yellow_line_detect = lambda: False
        with patch.object(bike_task.time, "monotonic", return_value=109.9):
            self.assertFalse(bike.speed_bump_recovery_task())
        self.assertEqual(bike.wait_speed_bump_clear_flag, 0)
        self.assertEqual(bike.ser.writes, [])

        with patch.object(bike_task.time, "monotonic", return_value=110.0):
            self.assertTrue(bike.speed_bump_recovery_task())
        self.assertEqual(bike.task, bike_task.TASK_STOP_LINE)
        self.assertEqual(bike.ser.writes, [b"speed"])

        bike.img_yellow_line_detect = lambda: True
        with patch.object(bike_task.time, "monotonic", return_value=0.0):
            self.assertFalse(bike.stop_line_detect_task())
        with patch.object(bike_task.time, "monotonic", return_value=0.0):
            self.assertFalse(bike.stop_line_detect_task())
        first_detection_time = bike.detect_stop_line_current_time
        self.assertEqual(first_detection_time, 0.0)
        with patch.object(bike_task.time, "monotonic", return_value=4.9):
            self.assertFalse(bike.stop_line_detect_task())
        self.assertEqual(bike.detect_stop_line_current_time, first_detection_time)
        with patch.object(bike_task.time, "monotonic", return_value=5.0):
            self.assertTrue(bike.stop_line_detect_task())
        self.assertEqual(bike.task, bike_task.TASK_FINISHED)
        self.assertEqual(bike.ser.writes, [b"speed", b"stop"])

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

    def test_main_invalidates_current_target_when_camera_frame_is_missing(self):
        bike = self.make_bike()
        bike.left_fit_valid = True
        bike.right_fit_valid = True
        bike.lane_pair_valid = True
        bike.control_target_valid = True
        bike.x_mean = 320.0
        bike.x_mean1 = 320.0
        bike.x_error = 0.0
        bike.last_control_mode = "center_double"
        fake_cap = SimpleNamespace(read=lambda: (False, None))

        with (
            patch.object(bike_task, "cap", fake_cap),
            patch.object(bike_task, "debug_print"),
        ):
            self.assertFalse(bike.main_task())

        self.assertFalse(bike.left_fit_valid)
        self.assertFalse(bike.right_fit_valid)
        self.assertFalse(bike.lane_pair_valid)
        self.assertFalse(bike.control_target_valid)
        self.assertEqual(bike.error_flag, 1)
        self.assertIsNone(bike.x_mean)
        self.assertIsNone(bike.x_mean1)
        self.assertIsNone(bike.x_error)

    def test_debug_views_draw_only_current_observed_range_on_copy(self):
        bike = self.make_bike()
        bike.img = np.zeros((480, 640, 3), dtype=np.uint8)
        bike.warp_img = np.zeros((480, 640, 3), dtype=np.uint8)
        bike.warp_img[20, 30] = [7, 8, 9]
        bike.edges = np.zeros((480, 640, 3), dtype=np.uint8)
        original_warp = bike.warp_img.copy()
        bike.left_fit = np.array([0.0, 0.0, 200.0])
        bike.left_fit_valid = True
        bike.left_fit_y_range = (100, 300)
        bike.right_fit = np.array([0.0, 0.0, 440.0])
        bike.right_fit_valid = False
        bike.right_fit_y_range = (0, 479)
        drawn_point_sets = []

        def capture_polylines(frame, point_sets, *args, **kwargs):
            drawn_point_sets.extend(np.array(points).copy() for points in point_sets)
            return frame

        with (
            patch.object(
                bike_task.cv2,
                "resize",
                side_effect=lambda frame, size: frame.copy(),
                create=True,
            ),
            patch.object(bike_task.cv2, "polylines", side_effect=capture_polylines),
        ):
            _, warp_debug, _ = bike.build_debug_views()

        self.assertEqual(len(drawn_point_sets), 1)
        drawn_points = drawn_point_sets[0].reshape(-1, 2)
        self.assertGreaterEqual(int(drawn_points[:, 1].min()), 100)
        self.assertLessEqual(int(drawn_points[:, 1].max()), 300)
        np.testing.assert_array_equal(bike.warp_img, original_warp)
        self.assertIsNot(warp_debug, bike.warp_img)

    def test_debug_views_draw_bike_position_and_last_steering_guide(self):
        bike = self.make_bike()
        bike.img = np.zeros((480, 640, 3), dtype=np.uint8)
        bike.warp_img = np.zeros((480, 640, 3), dtype=np.uint8)
        bike.edges = np.zeros((480, 640, 3), dtype=np.uint8)
        bike.x_error1 = -40
        line_calls = []

        def capture_line(frame, start, end, color, thickness):
            line_calls.append((frame, start, end, color, thickness))
            return frame

        with (
            patch.object(
                bike_task.cv2,
                "resize",
                side_effect=lambda frame, size: frame.copy(),
                create=True,
            ),
            patch.object(bike_task.cv2, "line", side_effect=capture_line),
        ):
            _, warp_debug, _ = bike.build_debug_views()

        self.assertEqual(len(line_calls), 2)
        self.assertIs(line_calls[0][0], warp_debug)
        self.assertEqual(
            line_calls[0][1:],
            ((320, 440), (320, 150), (255, 0, 255), 4),
        )
        self.assertIs(line_calls[1][0], warp_debug)
        self.assertEqual(
            line_calls[1][1:],
            ((320, 440), (360, 150), (0, 128, 255), 2),
        )

    def test_high_frequency_debug_log_is_rate_limited(self):
        key = f"unit-test-{id(self)}"
        bike_task.debug_log_rate_limit.pop(key, None)
        try:
            with (
                patch.object(
                    bike_task.time,
                    "monotonic",
                    side_effect=(100.0, 100.2, 100.6),
                ),
                patch.object(bike_task, "debug_print") as printer,
            ):
                self.assertTrue(
                    bike_task.debug_print_rate_limited(key, "first", 0.5)
                )
                self.assertFalse(
                    bike_task.debug_print_rate_limited(key, "hidden", 0.5)
                )
                self.assertTrue(
                    bike_task.debug_print_rate_limited(key, "second", 0.5)
                )
            self.assertEqual(printer.call_count, 2)
        finally:
            bike_task.debug_log_rate_limit.pop(key, None)

    def test_debug_stream_defaults_to_loopback(self):
        bike = self.make_bike()
        bike.img = None
        bike.warp_img = None
        bike.edges = None
        bike.left_fit = None
        bike.right_fit = None
        bike.state = bike_task.State.center
        bike.task = 0
        bike.error_flag = 0
        bike.left_fit_valid = True
        bike.right_fit_valid = False
        bike.lane_width_px = 220.0
        bike.left_fit_residual = 1.25
        bike.right_fit_residual = None
        bike.left_fit_y_range = (60, 479)
        bike.right_fit_y_range = None
        bike.x_mean1 = 315.0
        bike.x_error = -5.0
        bike.control_target_valid = True
        bike.x_error1 = -12
        bike.stop_line_debug_segments = []
        bike.debug_stream_server = None
        bike.debug_stream_thread = None
        bike.debug_stream_frames = (None,) * 5
        bike.debug_stream_viewers = [0] * 5
        bike.debug_stream_frame_id = 0
        bike.debug_stream_last_update = 0.0
        bike.debug_stream_interval = 0.0
        bike.debug_stream_lock = threading.Lock()

        self.assertTrue(bike.start_debug_stream(0))
        try:
            self.assertEqual(bike.debug_stream_server.server_address[0], "127.0.0.1")
            self.assertEqual(
                bike.debug_stream_server.RequestHandlerClass.timeout,
                5.0,
            )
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
            self.assertNotIn("streamRefreshTimer", debug_page)
            self.assertIn('document.addEventListener("visibilitychange"', debug_page)
            self.assertIn('window.addEventListener("pageshow"', debug_page)
            self.assertIn("streamReconnectDelay", debug_page)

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
            self.assertTrue(telemetry["left_fit_valid"])
            self.assertFalse(telemetry["right_fit_valid"])
            self.assertEqual(telemetry["lane_width_px"], 220.0)
            self.assertEqual(telemetry["left_fit_residual"], 1.25)
            self.assertIsNone(telemetry["right_fit_residual"])
            self.assertEqual(telemetry["x_mean1"], 315.0)
            self.assertEqual(telemetry["x_error"], -5.0)
            self.assertTrue(telemetry["control_target_valid"])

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

            stream_response = urlopen(
                f"http://127.0.0.1:{port}/stream.mjpg?view=1",
                timeout=2,
            )
            try:
                with patch.object(
                    bike_task.cv2,
                    "imencode",
                    return_value=(True, _EncodedFrame()),
                ) as encoder:
                    self.assertTrue(bike.update_debug_stream())
                self.assertEqual(bike.debug_stream_frame_id, 1)
                self.assertEqual(len(bike.debug_stream_frames), 5)
                encoder.assert_called_once()
                self.assertEqual(
                    encoder.call_args.args[2],
                    [bike_task.cv2.IMWRITE_JPEG_QUALITY, 60],
                )
                self.assertEqual(stream_response.readline(), b"--frame\r\n")
            finally:
                stream_response.close()
        finally:
            bike.stop_debug_stream()

    def test_debug_stream_can_bind_explicit_hotspot_address(self):
        bike = self.make_bike()
        bike.debug_stream_server = None
        bike.debug_stream_thread = None
        bike.debug_stream_frames = (None, None, None)
        bike.debug_stream_viewers = [0, 0, 0]
        bike.debug_stream_frame_id = 0
        bike.debug_stream_last_update = 0.0
        bike.debug_stream_interval = 0.2
        bike.debug_stream_lock = threading.Lock()

        self.assertTrue(bike.start_debug_stream(0, host="0.0.0.0"))
        try:
            self.assertEqual(bike.debug_stream_server.server_address[0], "0.0.0.0")
        finally:
            bike.stop_debug_stream()

    def test_debug_stream_discards_frame_when_server_changes_during_encode(self):
        bike = self.make_bike()
        original_server = object()
        replacement_server = object()
        bike.debug_stream_server = original_server
        bike.debug_stream_frames = (None, None, None)
        bike.debug_stream_viewers = [1, 0, 0]
        bike.debug_stream_frame_id = 0
        bike.debug_stream_last_update = 0.0
        bike.debug_stream_interval = 0.0
        bike.debug_stream_lock = threading.Lock()

        def replace_server_during_view_build():
            bike.debug_stream_server = replacement_server
            frame = np.zeros((2, 2, 3), dtype=np.uint8)
            return frame, frame, frame

        with (
            patch.object(
                bike,
                "build_debug_views",
                side_effect=replace_server_during_view_build,
            ),
            patch.object(
                bike_task.cv2,
                "imencode",
                return_value=(True, _EncodedFrame()),
            ),
        ):
            self.assertFalse(bike.update_debug_stream())

        self.assertEqual(bike.debug_stream_frames, (None, None, None))
        self.assertEqual(bike.debug_stream_frame_id, 0)

    @unittest.skipIf(real_cv2 is None, "OpenCV unavailable")
    def test_traffic_light_preview_marks_detection_steps_and_keeps_history_separate(self):
        bike = self.make_bike()
        bike.bike_args.traffic_light_confirm_frames = 2
        bike.traffic_black_area_list = [2350.0]
        bike.traffic_light_debug_detection = None
        bike.debug_stream_server = object()
        bike.debug_stream_frames = (None,) * 5
        bike.debug_stream_viewers = [0, 0, 0, 1, 1]
        bike.debug_stream_frame_id = 0
        bike.debug_stream_last_update = 0.0
        bike.debug_stream_interval = 0.0
        bike.debug_stream_lock = threading.Lock()
        bike.ser = _SerialRecorder()

        hsv = np.full((480, 640, 3), (0, 0, 210), dtype=np.uint8)
        real_cv2.rectangle(hsv, (448, 27), (502, 170), (115, 140, 78), -1)
        real_cv2.circle(hsv, (475, 100), 9, (25, 160, 220), -1)
        real_cv2.circle(hsv, (475, 138), 9, (0, 200, 220), -1)
        frame = real_cv2.cvtColor(hsv, real_cv2.COLOR_HSV2BGR)
        bike.img = frame.copy()

        with patch.object(bike_task, "cv2", real_cv2):
            self.assertTrue(bike.update_debug_stream())
            plus, pro = (bike.traffic_light_previews[view] for view in (3, 4))
            self.assertIn("Missing colors", plus.steps)
            self.assertIn("Green predicted", pro.steps)
            self.assertEqual(pro.status, "WAITING FOR FRAMES")
            self.assertEqual(pro.history, [1])
            self.assertIsNotNone(bike.debug_stream_frames[3])
            self.assertIsNotNone(bike.debug_stream_frames[4])
            overlay = bike._build_traffic_light_preview("Pro", pro)
            np.testing.assert_array_equal(overlay[57, 475], [0, 255, 0])
            np.testing.assert_array_equal(overlay[62, 475], frame[62, 475])

            self.assertTrue(bike.update_debug_stream())
            self.assertEqual(pro.history, [1])
            bike.img = frame.copy()
            self.assertTrue(bike.update_debug_stream())
            self.assertEqual(bike.traffic_light_previews[4].status, "CONFIRMED")
            np.testing.assert_array_equal(bike.img, frame)
            self.assertEqual(bike.get_debug_pixel(4, 475, 138)["bgr"], frame[138, 475].tolist())

        self.assertEqual(bike.traffic_black_area_list, [2350.0])
        self.assertIsNone(bike.traffic_light_debug_detection)
        self.assertEqual(bike.ser.writes, [])

    def test_traffic_light_preview_stream_encodes_only_the_subscribed_view(self):
        bike = self.make_bike()
        bike.bike_args.traffic_light_confirm_frames = 1
        bike.img = None
        bike.debug_stream_server = object()
        bike.debug_stream_frames = (None,) * 5
        bike.debug_stream_viewers = [0, 0, 0, 0, 1]
        bike.debug_stream_frame_id = 0
        bike.debug_stream_last_update = 0.0
        bike.debug_stream_interval = 0.0
        bike.debug_stream_lock = threading.Lock()

        self.assertTrue(bike.update_debug_stream())
        self.assertEqual(bike.debug_stream_frames, (None, None, None, None, b"jpeg"))
        self.assertEqual(bike.traffic_light_previews[4].status, "NO FRAME")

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

    def test_set_perspective_applies_at_frame_boundary_and_resets_tracking(self):
        bike = self.make_bike()
        original_matrix = bike.M.copy()
        bike.task = bike_task.TASK_OBSTACLE
        bike.state = bike_task.State.right_to_center
        bike.x_error1 = 12
        bike.x_error_last = 10
        bike.left_fit = np.array([0.0, 0.0, 180.0])
        bike.right_fit = np.array([0.0, 0.0, 460.0])
        bike.left_fit_valid = True
        bike.right_fit_valid = True
        bike.lane_pair_valid = True
        bike.lane_width_px = 280.0
        bike.left_point_source = (100, 200)
        bike.right_point_source = (500, 200)
        bike.leftx_mean_list.extend((180, 181))
        bike.rightx_mean_list.extend((459, 460))
        bike.x_mean_list.append(320)
        bike.x_mean = 320
        bike.x_mean1 = 320
        bike.x_error = 0
        bike.control_target_valid = True
        points = [[550, 450], [100, 100], [50, 450], [500, 100]]
        with (
            patch.object(bike_task.np, "save") as save,
            patch.object(bike_task.os, "replace") as replace,
            patch.object(bike_task, "debug_print"),
        ):
            result = bike.set_perspective(points)
            np.testing.assert_array_equal(bike.M, original_matrix)
            self.assertIsNotNone(bike.pending_perspective)
            self.assertTrue(bike._apply_pending_perspective())

        np.testing.assert_array_equal(bike.M, np.eye(3))
        np.testing.assert_array_equal(bike.M_inverse, np.eye(3))
        self.assertIsNone(bike.pending_perspective)
        self.assertIsNone(bike.left_fit)
        self.assertIsNone(bike.right_fit)
        self.assertFalse(bike.left_fit_valid)
        self.assertFalse(bike.right_fit_valid)
        self.assertFalse(bike.lane_pair_valid)
        self.assertIsNone(bike.lane_width_px)
        self.assertIsNone(bike.left_point_source)
        self.assertIsNone(bike.right_point_source)
        self.assertEqual(bike.leftx_mean_list, [])
        self.assertEqual(bike.rightx_mean_list, [])
        self.assertEqual(bike.x_mean_list, [])
        self.assertFalse(bike.control_target_valid)
        self.assertEqual(bike.error_flag, 1)
        self.assertEqual(bike.task, bike_task.TASK_OBSTACLE)
        self.assertEqual(bike.state, bike_task.State.right_to_center)
        self.assertEqual(bike.x_error1, 12)
        self.assertEqual(bike.x_error_last, 10)
        self.assertEqual(result["destination"][-1], [420, 479])
        save.assert_called_once()
        replace.assert_called_once()


if __name__ == "__main__":
    unittest.main()
