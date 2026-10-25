from bike_order.config.state import State
from bike_order.debug.debug_stream import debug_print
import cv2
import numpy as np


def crosswalk_detect_task(self):
    """旧赛制Task 1：用白色条纹的底部对齐或面积占比识别斑马线。"""
    if self.task != 1 or self.state != State.center:
        return False

    try:
        detect_left = self.leftx_mean + self.crossroad_detect_deltax + 5
        detect_right = self.rightx_mean - self.crossroad_detect_deltax + 5
        if detect_right <= detect_left:
            return False

        crosswalk_detect_img = self.warp_img[
            self.crossroad_detect_upy:self.crossroad_detect_downy,
            detect_left:detect_right,
        ]
        if crosswalk_detect_img.size == 0:
            return False

        crosswalk_gray = cv2.cvtColor(
            crosswalk_detect_img,
            cv2.COLOR_BGR2GRAY,
        )
        _, crosswalk_thresh = cv2.threshold(
            crosswalk_gray,
            200,
            255,
            cv2.THRESH_BINARY,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        crosswalk_thresh = cv2.morphologyEx(
            crosswalk_thresh,
            cv2.MORPH_OPEN,
            kernel,
        )
        contours, _ = cv2.findContours(
            crosswalk_thresh,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        road_sign = 0
        if self.crossroad_method == 1 and len(contours) >= 5:
            bottom_coordinates = []
            for contour in contours:
                _, y, _, height = cv2.boundingRect(contour)
                bottom_coordinates.append(y + height)
            bottom_mean = np.mean(bottom_coordinates)
            aligned_bars = sum(
                abs(bottom - bottom_mean) <= self.crossroad_detect_deltay
                for bottom in bottom_coordinates
            )
            road_sign = int(aligned_bars >= 5)
        elif self.crossroad_method == 2:
            bar_areas = []
            for contour in contours:
                _, _, width, height = cv2.boundingRect(contour)
                bar_areas.append(width * height)
            total_area = np.sum(np.array(bar_areas))
            roi_area = (
                self.crossroad_detect_downy - self.crossroad_detect_upy
            ) * (detect_right - detect_left)
            area_ratio = total_area / roi_area
            debug_print(f"旧赛制斑马线面积占比: {area_ratio}")
            road_sign = int(area_ratio >= self.road_detect_ratio)

        if road_sign == self.last_crossroad_sign and road_sign == 1:
            self.catch_crossroad_time += 1
            if self.catch_crossroad_time >= 2:
                self.ser.write(self.bike_args.crosswalk_data)

                self.wait_back_center_flag = 1
                self.catch_crossroad_time = 0
                self.last_crossroad_sign = 0
                self.crossroad_mission_complete = 1
                self.task = 2
                debug_print("旧赛制斑马线确认完成")
                return True
        else:
            self.last_crossroad_sign = road_sign
            self.catch_crossroad_time = 0
    except Exception as e:
        debug_print(
            f"crosswalk_detect_task异常: {e}; state={self.state}, "
            f"task={self.task}, error_flag={self.error_flag}, "
            f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
        )
    return False

# ===== 当前正式比赛任务 =====
