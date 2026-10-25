from bike_order.config.state import State
import cv2


def img_HoughLines_filter(self):
    """按动态中心把Hough结果分到左右车道，并返回粗定位是否可用。"""
    self.left_line_x.clear()
    self.right_line_x.clear()
    self.left_detect_sign = 0
    self.right_detect_sign = 0

    for point_x in self.line_points_x:
        if (
            self.dynamic_center_x - self.bike_args.find_current_x_delta_x
            < point_x
            < self.dynamic_center_x
        ):
            self.left_line_x.append(point_x)
            cv2.circle(
                self.warp_img, (point_x, self.y), 5, (255, 255, 255), -1
            )
        elif (
            self.dynamic_center_x
            < point_x
            < self.dynamic_center_x + self.bike_args.find_current_x_delta_x
        ):
            self.right_line_x.append(point_x)
            cv2.circle(
                self.warp_img, (point_x, self.y), 5, (255, 255, 255), -1
            )

    left_expected = self.state in (
        State.left,
        State.left_to_center,
        State.center,
    )
    right_expected = self.state in (
        State.right,
        State.right_to_center,
        State.center,
    )
    left_expected = left_expected or self.double_line_sign == 1
    right_expected = right_expected or self.double_line_sign == 1

    if left_expected and len(self.left_line_x) != 0:
        self.leftx_mean = self._select_hough_x(
            self.left_line_x,
            self.left_fit,
            self.leftx_mean,
        )
        cv2.line(
            self.warp_img,
            (self.leftx_mean, 0),
            (self.leftx_mean, 480),
            (255, 0, 0),
            3,
        )
        self.left_detect_sign = 1

    if right_expected and len(self.right_line_x) != 0:
        self.rightx_mean = self._select_hough_x(
            self.right_line_x,
            self.right_fit,
            self.rightx_mean,
        )
        cv2.line(
            self.warp_img,
            (self.rightx_mean, 0),
            (self.rightx_mean, 480),
            (255, 0, 0),
            3,
        )
        self.right_detect_sign = 1

    # 中线状态下任意一侧成功，都允许滑窗利用另一侧的历史拟合继续恢复。
    if left_expected and right_expected:
        return self.left_detect_sign == 1 or self.right_detect_sign == 1
    if left_expected:
        return self.left_detect_sign == 1
    if right_expected:
        return self.right_detect_sign == 1
    return False
