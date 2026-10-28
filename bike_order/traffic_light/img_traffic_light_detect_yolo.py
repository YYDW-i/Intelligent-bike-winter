from bike_order.config.state import TRAFFIC_LIGHT_NONE
from bike_order.config.state import TRAFFIC_LIGHT_RED
from bike_order.debug.debug_stream import debug_print


def img_traffic_light_detect_yolo(self):
    """在原计时方案的ROI内用YOLO检测，检出红绿灯目标即返回RED。"""
    if self.img is None:
        return TRAFFIC_LIGHT_NONE

    try:
        traffic_img = self.img[
            100:300,
            320:self.img.shape[1]
        ]
        if traffic_img.size == 0:
            return TRAFFIC_LIGHT_NONE

        model = getattr(self, "traffic_light_yolo_model", None)
        if model is None:
            raise RuntimeError("请先调用init_traffic_light_yolo加载红绿灯检测权重")

        results = model.predict(
            source=traffic_img,
            **self.traffic_light_yolo_predict_args,
        )
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            for class_id, confidence in zip(
                boxes.cls.cpu().tolist(),
                boxes.conf.cpu().tolist(),
            ):
                if confidence < self.traffic_light_yolo_predict_args["conf"]:
                    continue
                if int(class_id) not in self.traffic_light_yolo_predict_args["classes"]:
                    continue
                # RED沿用计时方案的停车检测信号，不代表当前实际灯色。
                return TRAFFIC_LIGHT_RED
        return TRAFFIC_LIGHT_NONE
    except Exception as e:
        debug_print(f"img_traffic_light_detect_yolo异常: {e}; task={self.task}")
        return TRAFFIC_LIGHT_NONE
