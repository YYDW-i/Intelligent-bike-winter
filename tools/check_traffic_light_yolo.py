"""在不打开摄像头、串口且禁止联网的情况下检查随项目附带的红绿灯模型。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


def check_traffic_light_yolo():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=root / "weights/traffic_light_yolov8n.pt")
    parser.add_argument("--imgsz", type=int, default=640, help="输入尺寸，PT可试320；ONNX固定640")
    parser.add_argument("--image", type=Path, help="可选：用本地照片代替空白测试图")
    parser.add_argument("--runs", type=int, default=5, help="预热后的测试次数，默认5")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs必须大于0")
    if args.imgsz <= 0 or args.imgsz % 32:
        parser.error("--imgsz必须是32的正整数倍")

    model_path = args.model.expanduser().resolve()
    if not model_path.is_file():
        parser.error(f"本地模型不存在：{model_path}")
    if model_path.suffix == ".onnx" and args.imgsz != 640:
        parser.error("附带的ONNX模型输入固定为640，请使用--imgsz 640")
    manifest = json.loads((root / "weights/traffic_light_models.json").read_text(encoding="utf-8"))
    record = manifest["files"].get(model_path.name)
    if record is None:
        parser.error("请选择weights目录中附带的.pt或.onnx模型")
    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if digest != record["sha256"]:
        parser.error("模型SHA-256校验失败，请重新复制随项目附带的模型文件")

    # 必须在导入Ultralytics之前关闭自动安装，配置缓存只写入项目tmp目录。
    os.environ["YOLO_AUTOINSTALL"] = "False"
    os.environ["YOLO_OFFLINE"] = "True"
    config_dir = root / "tmp/yolo_offline_check"
    (config_dir / "Ultralytics").mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_dir)
    os.environ["MPLCONFIGDIR"] = str(root / "tmp/matplotlib")
    sys.path.insert(0, str(root))
    attempts = []

    def block_network(*call_args, **call_kwargs):
        attempts.append(True)
        raise OSError("离线检查：禁止网络连接")

    with patch.object(socket.socket, "connect", block_network), patch.object(socket, "create_connection", block_network):
        try:
            import cv2
            import numpy as np
            import torch
            from bike_order.traffic_light.init_traffic_light_yolo import init_traffic_light_yolo
            from bike_order.traffic_light.img_traffic_light_detect_yolo import img_traffic_light_detect_yolo
        except ImportError as exc:
            raise SystemExit(
                f"缺少预先安装的依赖：{exc}。请在出车前安装requirements-yolo-cpu.txt。"
            ) from exc

        torch.set_num_threads(min(4, os.cpu_count() or 1))
        if args.image is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            if not args.image.is_file():
                parser.error(f"本地照片不存在：{args.image}")
            frame = cv2.imread(str(args.image))
            if frame is None:
                parser.error(f"无法读取照片：{args.image}")

        bike = SimpleNamespace(
            img=frame,
            task=0,
        )
        model = init_traffic_light_yolo(
            bike, model_path, red_class_name="red", green_class_name="green",
            conf=0.5, imgsz=args.imgsz, device="cpu",
        )
        expected_names = {int(class_id): name for class_id, name in manifest["classes"].items()}
        if model.names != expected_names:
            raise SystemExit(f"模型类别与清单不一致：{model.names}")

        # 直接执行一次推理以暴露加载/运行错误，并在正式计时前完成预热。
        traffic_img = frame[100:300, 320:frame.shape[1]]
        if traffic_img.size == 0:
            parser.error("照片未覆盖计时检测ROI（y=100:300、x=320:图像右边界）")
        model.predict(source=traffic_img, **bike.traffic_light_yolo_predict_args)
        started = time.perf_counter()
        for _ in range(args.runs):
            sign = img_traffic_light_detect_yolo(bike)
        elapsed = time.perf_counter() - started

    print(json.dumps({
        "model": str(model_path),
        "sha256_ok": True,
        "classes": model.names,
        "device": "cpu",
        "input_size": args.imgsz,
        "network_connections_allowed": False,
        "blocked_network_attempts": len(attempts),
        "test_image": str(args.image) if args.image else "blank image (load/inference check only)",
        "last_sign": {0: "none", 1: "traffic_light_detected"}[sign],
        "average_frame_ms_after_warmup": round(elapsed * 1000 / args.runs, 2),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    check_traffic_light_yolo()
