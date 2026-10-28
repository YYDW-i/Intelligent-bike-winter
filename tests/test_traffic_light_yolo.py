import ast
import importlib
import inspect
import sys
import textwrap
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from test_bike_task import _load_bike_task


monolithic = _load_bike_task()
cluster_stub = types.ModuleType("sklearn.cluster")
cluster_stub.KMeans = object
sklearn_stub = types.ModuleType("sklearn")
sklearn_stub.cluster = cluster_stub
with patch.dict(sys.modules, {
    "cv2": monolithic.cv2,
    "serial": monolithic.serial,
    "sklearn": sklearn_stub,
    "sklearn.cluster": cluster_stub,
}):
    modular = importlib.import_module("bike_order.main_task")

VARIANTS = (monolithic, modular)


class _Tensor:
    def __init__(self, values):
        self.values = values

    def cpu(self):
        return self

    def tolist(self):
        return self.values


def _results(*detections):
    """每个检测为(x1, y1, x2, y2, confidence, class_id)。"""
    return [SimpleNamespace(boxes=SimpleNamespace(
        xyxy=_Tensor([list(row[:4]) for row in detections]),
        conf=_Tensor([row[4] for row in detections]),
        cls=_Tensor([row[5] for row in detections]),
    ))]


class TrafficLightYoloTests(unittest.TestCase):
    def make_bike(self, module, results=None):
        bike = module.Bike_class.__new__(module.Bike_class)
        bike.img = np.zeros((480, 640, 3), dtype=np.uint8)
        bike.task = module.TASK_TRAFFIC_LIGHT
        bike.waiting_for_green = False
        bike.wait_green_time = -1
        bike.last_traffic_light_sign = module.TRAFFIC_LIGHT_NONE
        bike.catch_traffic_light_time = 0
        bike.bike_args = SimpleNamespace(
            traffic_light_confirm_frames=2,
            traffic_light_stop_data=b"stop",
            traffic_light_start_data=b"start",
        )
        bike.ser = SimpleNamespace(write=Mock())
        bike.traffic_light_yolo_model = SimpleNamespace(
            predict=Mock(return_value=_results() if results is None else results),
        )
        bike.traffic_light_yolo_red_class_id = 3
        bike.traffic_light_yolo_green_class_id = 5
        bike.traffic_light_yolo_predict_args = {
            "conf": 0.5, "imgsz": 640, "classes": [3, 5, 7, 9],
            "verbose": False, "save": False,
        }
        return bike

    def test_yolo_task_copies_original_time_state_machine(self):
        for module in VARIANTS:
            with self.subTest(module=module.__name__):
                original = ast.parse(textwrap.dedent(inspect.getsource(
                    module.Bike_class.traffic_light_detect_time,
                )))
                copied = ast.parse(textwrap.dedent(inspect.getsource(
                    module.Bike_class.traffic_light_detect_task_yolo,
                )))
                copied.body[0].name = "traffic_light_detect_time"
                for node in ast.walk(copied):
                    if isinstance(node, ast.Attribute) and node.attr == "img_traffic_light_detect_yolo":
                        node.attr = "img_traffic_light_detect_time"
                self.assertEqual(ast.dump(original), ast.dump(copied))

    def test_yolo_methods_match_except_for_original_roi_difference(self):
        for name in ("init_traffic_light_yolo", "img_traffic_light_detect_yolo"):
            with self.subTest(method=name):
                sources = [ast.parse(textwrap.dedent(inspect.getsource(
                    getattr(module.Bike_class, name),
                )).replace("320:self.img.shape[1]", "400:self.img.shape[1]")) for module in VARIANTS]
                self.assertEqual(ast.dump(sources[0]), ast.dump(sources[1]))

    def test_returns_red_for_any_detected_traffic_light_regardless_of_size(self):
        cases = (
            ((), 0),
            (((0, 0, 20, 10, 0.9, 3),), 1),
            (((0, 0, 20, 10, 0.9, 5),), 1),
            (((0, 0, 20, 10, 0.9, 7),), 1),
            (((0, 0, 20, 10, 0.9, 9),), 1),
            (((0, 0, 10, 10, 0.9, 3),), 1),
            (((0, 0, 9, 10, 0.9, 3), (0, 0, 9, 10, 0.9, 5)), 1),
            (((0, 0, 0.1, 0.1, 0.9, 3),), 1),
            (((0, 0, 20, 10, 0.9, 3), (0, 0, 20, 10, 0.9, 5)), 1),
            (((0, 0, 15, 10, 0.9, 3), (0, 0, 14, 10, 0.9, 3),
              (0, 0, 20, 10, 0.9, 5)), 1),
            (((0, 0, 5, 10, 0.9, 3), (0, 0, 5, 10, 0.9, 5)), 1),
            (((0, 0, 100, 100, 0.49, 3),), 0),
            (((0, 0, 100, 100, 0.49, 3), (0, 0, 20, 10, 0.5, 5)), 1),
            (((0, 0, 100, 100, 0.9, 11),), 0),
        )
        for module in VARIANTS:
            for detections, expected in cases:
                with self.subTest(module=module.__name__, detections=detections):
                    bike = self.make_bike(module, _results(*detections))
                    self.assertEqual(bike.img_traffic_light_detect_yolo(), expected)

    def test_detector_does_not_require_box_geometry_or_area_parameters(self):
        for module in VARIANTS:
            with self.subTest(module=module.__name__):
                bike = self.make_bike(module, [SimpleNamespace(boxes=SimpleNamespace(
                    cls=_Tensor([3]), conf=_Tensor([0.9]),
                ))])
                del bike.bike_args
                self.assertEqual(bike.img_traffic_light_detect_yolo(), module.TRAFFIC_LIGHT_RED)

    def test_no_frame_skips_inference(self):
        for module in VARIANTS:
            with self.subTest(module=module.__name__):
                bike = self.make_bike(module)
                bike.img = None
                self.assertEqual(bike.img_traffic_light_detect_yolo(), 0)
                bike.traffic_light_yolo_model.predict.assert_not_called()

    def test_missing_boxes_return_none(self):
        for module in VARIANTS:
            with self.subTest(module=module.__name__):
                bike = self.make_bike(module, [SimpleNamespace(boxes=None)])
                self.assertEqual(bike.img_traffic_light_detect_yolo(), 0)

    def test_empty_time_roi_skips_inference(self):
        for module in VARIANTS:
            with self.subTest(module=module.__name__):
                bike = self.make_bike(module)
                bike.img = np.zeros((480, 300, 3), dtype=np.uint8)
                self.assertEqual(bike.img_traffic_light_detect_yolo(), 0)
                bike.traffic_light_yolo_model.predict.assert_not_called()

    def test_predict_uses_each_versions_original_time_roi_and_cached_model(self):
        for module in VARIANTS:
            with self.subTest(module=module.__name__):
                bike = self.make_bike(module)
                bike.img = np.arange(480 * 640 * 3, dtype=np.uint32).reshape(480, 640, 3)
                original_frame = bike.img.copy()
                model = bike.traffic_light_yolo_model
                bike.img_traffic_light_detect_yolo()
                bike.img_traffic_light_detect_yolo()
                self.assertIs(bike.traffic_light_yolo_model, model)
                self.assertEqual(model.predict.call_count, 2)
                kwargs = model.predict.call_args.kwargs
                source = kwargs.pop("source")
                left = 400 if module is monolithic else 320
                np.testing.assert_array_equal(source, bike.img[100:300, left:640])
                self.assertTrue(np.shares_memory(source, bike.img))
                self.assertEqual(kwargs, bike.traffic_light_yolo_predict_args)
                np.testing.assert_array_equal(bike.img, original_frame)

    def test_inference_failure_and_uninitialized_model_return_none(self):
        for module in VARIANTS:
            for initialized in (False, True):
                with self.subTest(module=module.__name__, initialized=initialized):
                    bike = self.make_bike(module)
                    if initialized:
                        bike.traffic_light_yolo_model.predict.side_effect = RuntimeError("推理失败")
                    else:
                        del bike.traffic_light_yolo_model
                    with patch.dict(bike.img_traffic_light_detect_yolo.__func__.__globals__, {
                        "debug_print": Mock(),
                    }):
                        self.assertEqual(bike.img_traffic_light_detect_yolo(), 0)

    def test_init_loads_once_and_resolves_custom_class_names(self):
        for module in VARIANTS:
            with self.subTest(module=module.__name__), patch.object(Path, "is_file", return_value=True):
                weights = Path("traffic_light.pt")
                model = SimpleNamespace(
                    task="detect", names={3: "red_light", 5: "green_light"},
                    predict=Mock(return_value=_results()),
                )
                factory = Mock(return_value=model)
                bike = self.make_bike(module)
                with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=factory)}):
                    self.assertIs(bike.init_traffic_light_yolo(
                        weights, "red_light", "green_light", conf=0.6, imgsz=320, device="cpu",
                    ), model)
                    bike.img_traffic_light_detect_yolo()
                    bike.img_traffic_light_detect_yolo()
                factory.assert_called_once_with(str(weights), task="detect")
                self.assertEqual(bike.traffic_light_yolo_predict_args, {
                    "conf": 0.6, "imgsz": 320, "classes": [3, 5],
                    "verbose": False, "save": False, "device": "cpu",
                })

    def test_init_includes_off_and_yellow_but_excludes_other_objects(self):
        for module in VARIANTS:
            with self.subTest(module=module.__name__), patch.object(Path, "is_file", return_value=True):
                model = SimpleNamespace(
                    task="detect", names={0: "red", 1: "green", 2: "off", 3: "yellow", 4: "person"},
                    predict=Mock(return_value=_results((0, 0, 20, 10, 0.9, 3))),
                )
                bike = self.make_bike(module)
                with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=Mock(return_value=model))}):
                    bike.init_traffic_light_yolo("traffic_light.pt")
                self.assertEqual(bike.traffic_light_yolo_predict_args["classes"], [0, 1, 2, 3])
                self.assertEqual(bike.img_traffic_light_detect_yolo(), module.TRAFFIC_LIGHT_RED)

    def test_init_rejects_generic_or_wrong_model_without_overwriting_cache(self):
        for module in VARIANTS:
            for task, names in (("detect", {9: "traffic light"}), ("classify", {0: "red", 1: "green"})):
                with self.subTest(module=module.__name__, task=task), patch.object(Path, "is_file", return_value=True):
                    weights = Path("model.pt")
                    bike = self.make_bike(module)
                    old_model = bike.traffic_light_yolo_model
                    factory = Mock(return_value=SimpleNamespace(task=task, names=names))
                    with patch.dict(sys.modules, {"ultralytics": SimpleNamespace(YOLO=factory)}):
                        with self.assertRaises(ValueError):
                            bike.init_traffic_light_yolo(weights)
                    self.assertIs(bike.traffic_light_yolo_model, old_model)

    def test_init_rejects_missing_weights_before_loading_dependency(self):
        for module in VARIANTS:
            with self.subTest(module=module.__name__), patch.object(Path, "is_file", return_value=False):
                bike = self.make_bike(module)
                with patch.dict(sys.modules, {"ultralytics": None}):
                    with self.assertRaises(FileNotFoundError):
                        bike.init_traffic_light_yolo("missing.pt")

    def test_init_validates_new_options(self):
        options = ({"conf": 0}, {"conf": 1.1}, {"imgsz": 0}, {"imgsz": 1.5},
                   {"red_class_name": "same", "green_class_name": "same"})
        for module in VARIANTS:
            for kwargs in options:
                with self.subTest(module=module.__name__, options=kwargs), patch.object(Path, "is_file", return_value=True):
                    weights = Path("model.pt")
                    bike = self.make_bike(module)
                    with patch.dict(sys.modules, {"ultralytics": None}):
                        with self.assertRaises(ValueError):
                            bike.init_traffic_light_yolo(weights, **kwargs)

    def test_task_skips_yolo_outside_traffic_light_stage(self):
        for module in VARIANTS:
            with self.subTest(module=module.__name__):
                bike = self.make_bike(module)
                bike.task = module.TASK_OBSTACLE
                self.assertFalse(bike.traffic_light_detect_task_yolo())
                bike.traffic_light_yolo_model.predict.assert_not_called()
                bike.ser.write.assert_not_called()

    def test_complete_yolo_stop_then_start_after_eleven_seconds(self):
        detections = (
            _results((0, 0, 20, 10, 0.9, 3)), _results(),
            _results((0, 0, 20, 10, 0.9, 3)), _results((0, 0, 20, 10, 0.9, 3)),
        )
        for module in VARIANTS:
            with self.subTest(module=module.__name__):
                bike = self.make_bike(module)
                bike.img_traffic_light_detect = Mock(side_effect=AssertionError("不应调用HSV方案"))
                bike.img_traffic_light_detect_time = Mock(side_effect=AssertionError("不应调用计时检测"))
                bike.traffic_light_yolo_model.predict.side_effect = detections
                task_globals = bike.traffic_light_detect_task_yolo.__func__.__globals__
                with patch.object(task_globals["time"], "monotonic", return_value=100.0):
                    for frame, expected in enumerate((False, False, False, True)):
                        self.assertEqual(bike.traffic_light_detect_task_yolo(), expected)
                        if frame == 3:
                            self.assertTrue(bike.waiting_for_green)
                            self.assertEqual(bike.wait_green_time, 100.0)
                            self.assertEqual(bike.catch_traffic_light_time, 2)
                            bike.ser.write.assert_called_once_with(b"stop")
                self.assertEqual(bike.traffic_light_yolo_model.predict.call_count, 4)
                bike.traffic_light_yolo_model.predict.side_effect = AssertionError("停车等待期间不再检测灯色")
                with patch.object(task_globals["time"], "monotonic", return_value=110.99):
                    self.assertFalse(bike.traffic_light_detect_task_yolo())
                    bike.ser.write.assert_called_once_with(b"stop")
                with patch.object(task_globals["time"], "monotonic", return_value=111.0):
                    self.assertTrue(bike.traffic_light_detect_task_yolo())
                self.assertFalse(bike.waiting_for_green)
                self.assertEqual(bike.task, module.TASK_OBSTACLE)
                self.assertEqual([call.args[0] for call in bike.ser.write.call_args_list], [b"stop", b"start"])
                bike.img_traffic_light_detect.assert_not_called()
                bike.img_traffic_light_detect_time.assert_not_called()

    def test_timeout_preserves_original_time_scheme_boundary(self):
        for module in VARIANTS:
            with self.subTest(module=module.__name__):
                bike = self.make_bike(module)
                bike.waiting_for_green = True
                bike.wait_green_time = 100.0
                bike.catch_traffic_light_time = 2
                task_globals = bike.traffic_light_detect_task_yolo.__func__.__globals__
                with patch.object(task_globals["time"], "monotonic", return_value=110.99):
                    self.assertFalse(bike.traffic_light_detect_task_yolo())
                with patch.object(task_globals["time"], "monotonic", return_value=111.0):
                    self.assertTrue(bike.traffic_light_detect_task_yolo())
                bike.ser.write.assert_called_once_with(b"start")
                self.assertEqual(bike.task, module.TASK_OBSTACLE)


if __name__ == "__main__":
    unittest.main()
