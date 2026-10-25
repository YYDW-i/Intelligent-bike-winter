from bike_order.config.state import State
from bike_order.debug.debug_stream import debug_print


def get_to_another_road_task(self):
    """旧赛制Task 2～4：渐变偏移到另一车道，再回到双线中间。"""
    if self.task not in (2, 3, 4):
        return

    if self.state in (State.left, State.right):
        self.skip_frame_times += 1
        self.dynamic_shift_x = self.interpolate_inv(
            0,
            self.shift_to_center_x,
            45,
            self.skip_frame_times,
        )

    if self.state not in (State.left_to_center, State.right_to_center):
        return

    self.skip_frame_times += 1
    self.dynamic_shift_x = self.interpolate_value(
        0,
        int(self.shift_to_center_x / 1.1),
        45,
        self.skip_frame_times,
    )
    right_ready = (
        self.state == State.right_to_center
        and self.skip_frame_times > 65
        and abs(self.x_error1) < 15
    )
    left_ready = (
        self.state == State.left_to_center
        and self.skip_frame_times > 75
        and abs(self.x_error1) < 15
    )
    if not (right_ready or left_ready):
        return

    self.state = State.center
    self.followlanes_only = 1
    self.dynamic_shift_x = 0
    self.skip_frame_times = 0
    debug_print("旧赛制变道完成，恢复双线中间巡线")
    if self.task == 4:
        self.task = 5
        debug_print(f"旧赛制任务: {self.task}")

# ===== 当前正式巡线控制 =====
