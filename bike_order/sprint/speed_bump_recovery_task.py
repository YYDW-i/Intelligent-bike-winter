from bike_order.config.state import TASK_SPRINT
from bike_order.config.state import TASK_STOP_LINE
from bike_order.debug.debug_stream import debug_print
import time


def speed_bump_recovery_task(self):
    """减速保持指定时间后发送加速指令，进入终点线任务。"""
    if self.task != TASK_SPRINT:
        return False

    # 黄色目标离开ROI后清除标志，避免随后把同一个减速带当作终点线。
    if self.wait_speed_bump_clear_flag == 1 and not self.img_yellow_line_detect():
        self.wait_speed_bump_clear_flag = 0

    if self.speed_bump_slowdown_start_time is None:
        self.speed_bump_slowdown_start_time = time.monotonic()
        return False

    elapsed = time.monotonic() - self.speed_bump_slowdown_start_time
    if elapsed < self.bike_args.speed_bump_slowdown_seconds:
        return False

    self.ser.write(self.bike_args.speedup_data)

    debug_print(f"减速等待{self.bike_args.speed_bump_slowdown_seconds:g}秒结束，发送加速指令")
    self.speed_bump_slowdown_start_time = None
    self.task = TASK_STOP_LINE
    debug_print(f"self.task:{self.task}")
    return True
