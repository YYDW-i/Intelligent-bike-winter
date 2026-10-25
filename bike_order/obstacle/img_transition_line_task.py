from bike_order.config.state import State
from bike_order.config.state import TASK_OBSTACLE
from bike_order.config.state import TASK_SPEED_BUMP
from bike_order.debug.debug_stream import debug_print
import numpy as np


def img_transition_line_task(self):
    """锥桶绕行后，从单侧边线平滑过渡回双线中间。"""
    if self.task != TASK_OBSTACLE:
        return

    # 切换状态的当帧刚发送完中心轨迹，保留初始化偏移到下一帧使用。
    if self.avoidance_state_just_entered:
        self.avoidance_state_just_entered = False
        return

    # 视觉失效期间冻结过渡，避免恢复时目标轨迹已经在后台改变。
    if (
        self.state in (
            State.left,
            State.right,
            State.left_to_center,
            State.right_to_center,
        )
        and not self.control_target_valid
    ):
        return

    # 沿避障侧边线行驶，并逐步收回初始偏移。
    if self.state in (State.left, State.right) and self.side_rest_start_flag == 0:
        self.skip_frame_times += 1
        self.dynamic_shift_x = self.interpolate_inv(
            0,
            self.shift_to_center_x - 10,
            self.initial_skip_frame_times_deviate,
            self.skip_frame_times,
        )
        right_ready = (
            self.state == State.right and
            self.skip_frame_times > self.initial_skip_frame_times_deviate - 5
        )
        left_ready = (
            self.state == State.left and
            self.skip_frame_times > self.initial_skip_frame_times_deviate - 4
        )
        if right_ready or left_ready:
            self.dynamic_shift_x = 0
            self.skip_frame_times = 0
            self.side_rest_start_flag = 1
            debug_print("避障侧边线跟随结束，进入短暂保持阶段")

    # 保持50帧后开始向中线过渡。图像y向下增大，y=370表示更近处。
    if self.side_rest_start_flag == 1:
        self.y = 370
        self.side_rest_time += 1
        if self.side_rest_time >= 70:
            self.side_rest_time = 0
            self.side_rest_start_flag = 0
            if self.state == State.left:
                self.state = State.left_to_center
            elif self.state == State.right:
                self.state = State.right_to_center
            debug_print(f"保持结束，开始回到中线: state={self.state}")
            self.y = 270

    if self.state in (State.left_to_center, State.right_to_center):
        self.skip_frame_times += 1
        self.y = max(160, self.y - 4)

        if self.state == State.right_to_center:
            transition_distance = int(self.shift_to_center_x / 1.5)
        else:
            transition_distance = int(self.shift_to_center_x / 1.2)
        self.dynamic_shift_x = self.interpolate_value(
            0,
            transition_distance,
            self.initial_skip_frame_times_back,
            self.skip_frame_times,
        )

        # 后半段允许双线同时参与判断，以便在已经居中时提前结束过渡。
        if self.skip_frame_times > self.initial_skip_frame_times_back / 1.5:
            self.double_line_sign = 1

        double_line_reliable = (
            self.double_line_sign == 1 and
            self.control_target_valid and
            self.left_fit_valid and
            self.right_fit_valid and
            self.lane_pair_valid
        )
        steering_centered = (
            self.x_error1 is not None and
            np.isfinite(self.x_error1) and
            abs(self.x_error1) < 20
        )
        normal_return = (
            self.skip_frame_times > self.initial_skip_frame_times_back and
            double_line_reliable and
            steering_centered
        )
        # 偏移已经封顶后，若双线持续可信但舵量始终未落入小阈值，
        # 最多再等待一个过渡周期，防止状态机永久停留在回中阶段。
        trusted_timeout = (
            self.skip_frame_times >= self.initial_skip_frame_times_back * 2 and
            double_line_reliable
        )
        if normal_return or trusted_timeout:
            self.y = 160
            self.double_line_sign = 0
            self.left_detect_sign = 0
            self.right_detect_sign = 0
            self.state = State.center
            self.dynamic_center_x = 320
            self.followlanes_only = 1
            self.dynamic_shift_x = 0
            self.avoidance_state_just_entered = False
            self.skip_block_nums += 1
            self.skip_frame_times = 0
            if trusted_timeout and not normal_return:
                debug_print("锥桶回中达到可信超时，按有效双线恢复中间巡线")
            else:
                debug_print("锥桶避障完成，恢复双线中间巡线")

            debug_print("避障完成加速")
            self.ser.write(self.bike_args.block_speedup_data)


            if self.skip_block_nums == 1:
                self.task = TASK_SPEED_BUMP
                debug_print(f"self.task:{self.task}")



# ===== 旧赛制保留：跨车道过渡（正式主流程不调用） =====
# 本方法中的task数字属于旧赛制，与当前TASK_*编号不兼容。
