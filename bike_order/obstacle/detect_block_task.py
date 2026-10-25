from bike_order.config.state import State
from bike_order.config.state import TASK_OBSTACLE
from bike_order.debug.debug_stream import debug_print
from bike_order.debug.debug_stream import debug_print_rate_limited
import cv2
import numpy as np
import time


def detect_block_task(self):
    """在锥桶任务中识别蓝色锥桶，并切换到另一侧车道线巡线。"""
    if self.task != TASK_OBSTACLE:
        return False

    self.block_detect_times += 1
    if (
        self.block_detect_times < 1
        or self.state != State.center
        or self.error_flag == 1
        or not self.control_target_valid
        or not self.left_fit_valid
        or not self.right_fit_valid
        or not self.lane_pair_valid
        or self.lane_width_px is None
        or self.left_point_source is None
        or self.right_point_source is None
    ):
        return False

    block_detect_leftx = self.left_point_source[0] + 14
    block_detect_rightx = self.right_point_source[0] - 100
    if block_detect_rightx <= block_detect_leftx:
        debug_print("锥桶检测区域异常，跳过本帧检测")
        return False

    try:
        detect_center = int((block_detect_leftx + block_detect_rightx) / 2)
        block_detect_image = self.img[
            self.bike_args.block_detect_y
            - self.bike_args.block_detect_delta_y:self.bike_args.block_detect_y,
            int(block_detect_leftx):int(block_detect_rightx),
        ]
        block_hsv_img = cv2.cvtColor(block_detect_image, cv2.COLOR_BGR2HSV)
        blue_mask = cv2.inRange(
            block_hsv_img,
            self.bike_args.blue_low,
            self.bike_args.blue_upper,
        )
        block_nonzerox = np.array(blue_mask.nonzero()[1])
        if block_nonzerox.size == 0:
            debug_print_rate_limited(
                "block-no-blue",
                "锥桶检测区域无蓝色像素，跳过本帧检测",
                2.0,
            )
            return False

        block_meanx = np.int32(np.mean(block_nonzerox))
        contours, _ = cv2.findContours(
            blue_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )
        block_list = []
        for item in contours:
            x, y, width, height = cv2.boundingRect(item)
            if height >= self.bike_args.block_h_upper and width >= 13:
                block_list.append((x, y, width, height))
        if len(block_list) != 1:
            debug_print_rate_limited(
                "block-count",
                f"锥桶检测异常: block_list={block_list}",
                2.0,
            )
            return False

        # 蓝色像素均值位于ROI左半边时，车辆改为跟随右线避障；反之亦然。
        if block_detect_leftx + block_meanx < detect_center:
            block_state = State.left
        else:
            block_state = State.right

        if block_state != self.last_block_state:
            self.catch_block_times = 0
            self.last_block_state = block_state
            return False

        self.catch_block_times += 1
        if self.catch_block_times < 2:
            return False

        # 锥桶越靠近跑道中线，避障轨迹越贴近外侧车道线。
        if abs(block_detect_leftx + block_meanx - detect_center) < 10:
            self.bike_args.shifted_x = 13
        else:
            self.bike_args.shifted_x = 15

        # 先确定本阶段基础偏移，再让单侧目标从当前双线中心连续起步。
        left_control_x = np.polyval(self.left_fit, self.y1)
        right_control_x = np.polyval(self.right_fit, self.y1)
        if not np.isfinite((left_control_x, right_control_x)).all():
            return False
        half_lane_width = int((right_control_x - left_control_x) / 2)
        self.shift_to_center_x = (
            half_lane_width - self.bike_args.shifted_x
        )
        self.to_center_x = half_lane_width
        self.dynamic_shift_x = self.shift_to_center_x

        if self.skip_block_nums == 0:
            time.sleep(0.5)
            self.ser.write(self.bike_args.block_avoid_data)
            debug_print("检测到锥桶，发送减速指令")

        self.state = State.left
        debug_print(f"进入锥桶避障巡线状态: {self.state}")
        self.skip_frame_times = 0
        self.side_rest_start_flag = 0
        self.side_rest_time = 0
        self.double_line_sign = 0
        self.leftx_mean_list.clear()
        self.rightx_mean_list.clear()
        self.avoidance_state_just_entered = True
        self.catch_block_times = 0
        self.followlanes_only = 0
        self.last_block_state = State.center
        self.block_detect_times = 0
        return True
    except Exception as e:
        debug_print(
            f"detect_block_task异常: {e}; state={self.state}, "
            f"task={self.task}, error_flag={self.error_flag}, "
            f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
        )
        return False

# ===== 旧赛制保留：下位机回中确认（正式主流程不调用） =====
