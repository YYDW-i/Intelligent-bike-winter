from bike_order.config.state import TASK_SPEED_BUMP
from bike_order.config.state import TASK_SPRINT
from bike_order.debug.debug_stream import debug_print
import time


def speed_bump_detect_task(self):
    """连续确认减速带后开始非阻塞计时。"""
    if self.task != TASK_SPEED_BUMP:
        self.speed_bump_line_times = 0
        return False

    if self.img_yellow_line_detect():
        self.speed_bump_line_times += 1
    else:
        self.speed_bump_line_times = 0
        return False

    if self.speed_bump_line_times >= self.bike_args.yellow_line_confirm_frames:
        self.speed_bump_line_times = 0
        ## self.ser.write(self.bike_args.speed_bump_slowdown_data)
        debug_print("连续检测到减速带，开始通过计时")
        self.speed_bump_slowdown_start_time = time.monotonic()
        self.task = TASK_SPRINT
        self.wait_speed_bump_clear_flag = 1
        debug_print(f"self.task:{self.task}")
        return True
    return False
