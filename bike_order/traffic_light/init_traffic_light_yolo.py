def init_traffic_light_yolo(
    self,
    model_path,
    red_class_name="red",
    green_class_name="green",
    conf=0.5,
    imgsz=640,
    device=None,
):
    """加载一次本地红绿灯权重，供YOLO灯体检测和停车计时方案使用。"""
    from pathlib import Path

    weights_path = Path(model_path).expanduser()
    if not weights_path.is_file():
        raise FileNotFoundError(f"红绿灯YOLO权重不存在: {weights_path}")
    if not 0.0 < conf <= 1.0:
        raise ValueError("conf必须在(0, 1]范围内")
    if not isinstance(imgsz, int) or imgsz <= 0:
        raise ValueError("imgsz必须是正整数")
    if red_class_name == green_class_name:
        raise ValueError("红灯和绿灯必须使用不同的模型类别")

    # 仅选择YOLO方案时才需要安装ultralytics；逐帧检测复用同一个模型。
    from ultralytics import YOLO

    model = YOLO(str(weights_path), task="detect")
    if model.task != "detect":
        raise ValueError("红绿灯YOLO方案需要目标检测模型")
    class_ids = {name: int(class_id) for class_id, name in model.names.items()}
    if red_class_name not in class_ids or green_class_name not in class_ids:
        raise ValueError(
            f"模型必须分别包含红灯类别{red_class_name!r}和绿灯类别{green_class_name!r}；"
            f"实际类别: {model.names}。只有traffic light类别的通用权重不能判断灯色。"
        )

    traffic_light_class_ids = [class_ids[red_class_name], class_ids[green_class_name]]
    # 仿照黑色灯体检测，不要求灯体当前必须显示红色或绿色。
    for class_name in ("off", "yellow"):
        if class_name in class_ids and class_ids[class_name] not in traffic_light_class_ids:
            traffic_light_class_ids.append(class_ids[class_name])

    predict_args = {
        "conf": float(conf),
        "imgsz": imgsz,
        "classes": traffic_light_class_ids,
        "verbose": False,
        "save": False,
    }
    if device is not None:
        predict_args["device"] = device

    self.traffic_light_yolo_model = model
    self.traffic_light_yolo_red_class_id = class_ids[red_class_name]
    self.traffic_light_yolo_green_class_id = class_ids[green_class_name]
    self.traffic_light_yolo_predict_args = predict_args
    return model
