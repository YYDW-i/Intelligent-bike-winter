from bike_order.config.state import State
from bike_order.config.state import TASK_SPEED_BUMP
from bike_order.debug.debug_stream import debug_print
import cv2
import numpy as np


def img_yellow_line_detect(self):
    """在车道底部ROI中检测减速带或终点黄色横线。"""
    if (
        self.img is None
        or self.state != State.center
        or self.error_flag == 1
        or not self.left_fit_valid
        or not self.right_fit_valid
        or not self.lane_pair_valid
        or self.left_point_source is None
        or self.right_point_source is None
    ):
        return False

    try:
        stop_line_detect_leftx = max(0, self.left_point_source[0] - 20)
        stop_line_detect_rightx = min(
            self.img.shape[1],
            self.right_point_source[0] + 20,
        )
        if stop_line_detect_rightx <= stop_line_detect_leftx:
            return False
        stop_line_detect_image = self.img[
            self.bike_args.stop_line1_detect_y:self.img.shape[0],
            stop_line_detect_leftx:stop_line_detect_rightx,
        ]
        if stop_line_detect_image.size == 0:
            return False
        stop_line_hsv_img = cv2.cvtColor(
            stop_line_detect_image,
            cv2.COLOR_BGR2HSV,
        )
        yellow_mask = cv2.inRange(
            stop_line_hsv_img,
            self.bike_args.yellow_low,
            self.bike_args.yellow_upper,
        )

        black_mask = cv2.inRange(
            stop_line_hsv_img,
            self.bike_args.black_low,
            self.bike_args.black_upper,
        )

        yellow_lines = cv2.HoughLinesP(
            yellow_mask,
            rho=1,
            theta=np.pi / 180,
            threshold=self.bike_args.horizontal_line_hough_threshold,
            minLineLength=self.bike_args.horizontal_line_min_length,
            maxLineGap=self.bike_args.horizontal_line_max_gap,
        )

        black_lines = cv2.HoughLinesP(
            black_mask,
            rho=1,
            theta=np.pi / 180,
            threshold=self.bike_args.horizontal_line_hough_threshold,
            minLineLength=self.bike_args.horizontal_line_min_length,
            maxLineGap=self.bike_args.horizontal_line_max_gap,
        )

        yellow_found = self._has_horizontal_line(
            yellow_lines,
            self.bike_args.horizontal_line_min_span,
            self.bike_args.horizontal_line_max_angle_deg,
        )
        black_found = self._has_horizontal_line(
            black_lines,
            self.bike_args.horizontal_line_min_span,
            self.bike_args.horizontal_line_max_angle_deg,
        )

        if black_found and self.task == TASK_SPEED_BUMP:
            debug_print("检测到黑色横线，可能是减速带")

        if yellow_found and self.task == TASK_SPEED_BUMP:
            debug_print("检测到黄色横线，可能是减速带")

        return yellow_found or ((self.task == TASK_SPEED_BUMP )and black_found)

    except Exception as e:
        debug_print(
            f"img_yellow_line_detect异常: {e}; state={self.state}, "
            f"task={self.task}, error_flag={self.error_flag}, "
            f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
        )
    return False
