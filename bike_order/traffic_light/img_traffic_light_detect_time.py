from bike_order.config.state import TRAFFIC_LIGHT_NONE
from bike_order.config.state import TRAFFIC_LIGHT_RED
from bike_order.debug.debug_stream import debug_print
import cv2


def img_traffic_light_detect_time(self):
    """配合时间检测函数检测红绿灯"""
    if self.img is None:
        return TRAFFIC_LIGHT_NONE

    try:
        traffic_hsv = self.img[
            100:300,
            320:self.img.shape[1]
        ]
        traffic_hsv = cv2.cvtColor(traffic_hsv, cv2.COLOR_BGR2HSV)
        black_mask = cv2.inRange(
            traffic_hsv,
            self.bike_args.black_low,
            self.bike_args.black_upper,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, kernel)
        black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_CLOSE, kernel)
        def max_contour_area(mask):
            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            return max((cv2.contourArea(contour) for contour in contours), default=0.0)

        black_area = max_contour_area(black_mask)
        min_area = self.bike_args.traffic_time_black_area
        debug_print(f"黑色区域面积: {black_area}, 最小面积阈值: {min_area}")
        if black_area < min_area:
            return TRAFFIC_LIGHT_NONE
        else:
            return TRAFFIC_LIGHT_RED
    except Exception as e:
        debug_print(f"img_traffic_light_detect异常: {e}; task={self.task}")
        return TRAFFIC_LIGHT_NONE
