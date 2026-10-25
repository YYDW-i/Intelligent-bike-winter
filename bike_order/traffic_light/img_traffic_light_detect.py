from bike_order.config.state import TRAFFIC_LIGHT_GREEN
from bike_order.config.state import TRAFFIC_LIGHT_NONE
from bike_order.config.state import TRAFFIC_LIGHT_RED
from bike_order.debug.debug_stream import debug_print
import cv2


def img_traffic_light_detect(self):
    """在原图全幅按HSV轮廓面积返回最明显的红灯或绿灯。"""
    if self.img is None:
        return TRAFFIC_LIGHT_NONE

    try:
        traffic_hsv = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
        red_mask1 = cv2.inRange(
            traffic_hsv,
            self.bike_args.red_low1,
            self.bike_args.red_up1,
        )
        red_mask2 = cv2.inRange(
            traffic_hsv,
            self.bike_args.red_low2,
            self.bike_args.red_up2,
        )
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        green_mask = cv2.inRange(
            traffic_hsv,
            self.bike_args.green_low,
            self.bike_args.green_upper,
        )

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)

        def max_contour_area(mask):
            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            return max((cv2.contourArea(contour) for contour in contours), default=0.0)

        red_area = max_contour_area(red_mask)
        green_area = max_contour_area(green_mask)
        min_area = self.bike_args.traffic_light_min_area
        if red_area < min_area and green_area < min_area:
            return TRAFFIC_LIGHT_NONE
        if red_area >= green_area:
            return TRAFFIC_LIGHT_RED
        return TRAFFIC_LIGHT_GREEN
    except Exception as e:
        debug_print(f"img_traffic_light_detect异常: {e}; task={self.task}")
        return TRAFFIC_LIGHT_NONE
