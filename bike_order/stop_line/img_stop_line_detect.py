from bike_order.config.state import State
from bike_order.debug.debug_stream import debug_print
import cv2
import numpy as np


def img_stop_line_detect(self):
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
        stop_line_detect_leftx = max(0, self.left_point_source[0])
        stop_line_detect_rightx = min(
            self.img.shape[1],
            self.right_point_source[0],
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
            self.bike_args.yellow_low_stop,
            self.bike_args.yellow_upper_stop,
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
            threshold=self.bike_args.horizontal_stopline_hough_threshold,
            minLineLength=self.bike_args.horizontal_stopline_min_length,
            maxLineGap=self.bike_args.horizontal_stopline_max_gap,
        )

        yellow_area = cv2.countNonZero(yellow_mask)
        black_area = cv2.countNonZero(black_mask)

        roi_area = yellow_mask.shape[0] * yellow_mask.shape[1]

        yellow_ratio = yellow_area / roi_area
        black_ratio = black_area / roi_area

        debug_print(f"黄色像素占比: {yellow_ratio}, 黑色像素占比: {black_ratio}")

        #yellow_found = yellow_ratio >= self.stop_yellow_area

        yellow_found = self._has_horizontal_line(
            yellow_lines,
            self.bike_args.horizontal_stopline_min_span,
            self.bike_args.horizontal_stopline_max_angle_deg,
        )


        # 保存本帧检测合格的黄色水平直线
        valid_lines = []

        if yellow_lines is not None:
            for line in yellow_lines:
                x1, y1, x2, y2 = map(int, line[0])

                # 计算水平跨度
                span = abs(x2 - x1)

                # 计算直线与水平方向的夹角
                angle = np.degrees(
                    np.arctan2(abs(y2 - y1), span)
                )

                # 与 _has_horizontal_line 使用相同的筛选条件
                if (
                    span >= self.bike_args.horizontal_stopline_min_span
                    and angle <= self.bike_args.horizontal_stopline_max_angle_deg
                ):
                    # 将ROI局部坐标转换为原图坐标
                    offset_x = int(stop_line_detect_leftx)
                    offset_y = int(self.bike_args.stop_line1_detect_y)

                    valid_lines.append((
                        x1 + offset_x,
                        y1 + offset_y,
                        x2 + offset_x,
                        y2 + offset_y
                    ))

        # 只有检测到合格直线时，才更新保存的坐标
        # 没检测到时保留上次结果，避免粉色线闪一下就消失
        if valid_lines:
            self.stop_line_debug_segments = valid_lines



        black_found = black_ratio >= self.stop_yellow_area

        if black_found:
            debug_print("检测到黑色，可能是停车线")

        if yellow_found:
            debug_print("检测到黄色，可能是停车线")

        return yellow_found or black_found

    except Exception as e:
        debug_print(
            f"img_yellow_line_detect异常: {e}; state={self.state}, "
            f"task={self.task}, error_flag={self.error_flag}, "
            f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
        )
    return False
