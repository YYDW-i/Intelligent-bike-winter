from bike_order.config.state import State
from bike_order.debug.debug_stream import debug_print
import cv2


def change_road_detect_task(self):
    """旧赛制：连续确认箭头方向并管理跨车道状态。"""
    if self.task == 2 and self.state == State.center and self.change_index == 0:
        if self.img_left_small is None or self.img_right_small is None:
            return

        arrow_detect_img = self.warp_img[
            self.arrow_detect_upy:self.arrow_detect_downy,
            int(self.leftx_mean + self.arrow_detect_deltax):int(
                self.rightx_mean - self.arrow_detect_deltax
            ),
        ]
        if (
            arrow_detect_img.size == 0
            or arrow_detect_img.shape[0] < self.img_left_small.shape[0]
            or arrow_detect_img.shape[1] < self.img_left_small.shape[1]
        ):
            return

        results_left = cv2.matchTemplate(
            arrow_detect_img,
            self.img_left_small,
            cv2.TM_SQDIFF_NORMED,
        )
        min_value_left, _, _, _ = cv2.minMaxLoc(results_left)
        results_right = cv2.matchTemplate(
            arrow_detect_img,
            self.img_right_small,
            cv2.TM_SQDIFF_NORMED,
        )
        min_value_right, _, _, _ = cv2.minMaxLoc(results_right)
        debug_print(
            f"箭头模板差异: left={min_value_left}, "
            f"right={min_value_right}"
        )

        if min_value_left <= 0.5 or min_value_right <= 0.5:
            # 1表示向右变道，2表示向左变道。
            if min_value_left < min_value_right:
                self.change_road_direction = 2
            else:
                self.change_road_direction = 1

            # 同一方向连续出现两帧才确认，减少单帧误识别。
            if self.last_change_road_direction == self.change_road_direction:
                self.catch_arrow_time += 1
                if self.catch_arrow_time >= 2:
                    self.catch_arrow_time = 0
                    self.change_index = 1
                    debug_print(f"旧赛制变道方向: {self.change_road_direction}")
            else:
                self.last_change_road_direction = self.change_road_direction
                self.catch_arrow_time = 0

    # 等待下位机确认上一动作结束，再启动变道。
    if self.task == 2 and self.wait_back_center_flag == 1:
        if self.get_back_center_flag() == 1:
            self.arrow_wait = 1
            self.wait_back_center_flag = 0

    if self.task == 2 and self.arrow_wait > 0:
        self.arrow_wait += 1
        if self.arrow_wait >= 6:
            self.arrow_wait = 0
            if self.last_change_road_direction == 1:
                self.state = State.right
            elif self.last_change_road_direction == 2:
                self.state = State.left
            self.task = 3
            self.shift_to_center_x = (
                int((self.rightx_mean - self.leftx_mean) / 2)
                - self.bike_args.shifted_x
            )
            self.to_center_x = self.shift_to_center_x + self.bike_args.shifted_x
            debug_print(f"旧赛制开始变道: state={self.state}, task={self.task}")

    if self.task == 3:
        if self.skip_frame_times >= (60 / 1.1):
            self.task = 4
            self.skip_frame_times = 0
            self.bike_args.shifted_x = -20
            if self.state == State.right:
                self.state = State.left_to_center
                self.dynamic_center_x = self.rightx_mean + self.to_center_x - 20
            elif self.state == State.left:
                self.state = State.right_to_center
                self.dynamic_center_x = self.leftx_mean - self.to_center_x + 20
            debug_print(f"旧赛制准备回中: state={self.state}, task={self.task}")

    if self.task == 7 and self.state in (State.right, State.left):
        if abs(self.x_error) <= self.near_dis:
            if self.state == State.right:
                self.state = State.right_to_center
            elif self.state == State.left:
                self.state = State.left_to_center
            # 放大偏移量，加快旧赛制的回中过程。
            self.shift_to_center_x = int(self.shift_to_center_x * 1.8)
            debug_print(f"旧赛制触发回中: state={self.state}")
