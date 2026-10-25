from bike_order.config.state import TASK_FINISHED
from bike_order.config.state import TASK_STOP_LINE
from bike_order.debug.debug_stream import debug_print
import time


def stop_line_detect_task(self):
    """把减速带之后遇到的下一处黄色横线识别为终点并停车。"""
    if self.task != TASK_STOP_LINE:
        self.stop_line_times = 0
        return False

    # 必须先观察到减速带离开检测ROI，再允许同一套黄色目标检测器识别终点线。
    if self.wait_speed_bump_clear_flag == 1:
        if not self.img_stop_line_detect():
            self.wait_speed_bump_clear_flag = 0
        self.stop_line_times = 0
        return False

    if self.detect_stop_line_flag == 0:
        if self.img_stop_line_detect():
            self.stop_line_times += 1
        else:
            self.stop_line_times = 0

        if self.stop_line_times >= self.bike_args.yellow_line_confirm_frames:
            self.stop_line_times = 0
            self.detect_stop_line_flag = 1
            self.detect_stop_line_current_time = time.monotonic()
            debug_print("连续检测到终点停车线，预备停车")


    if self.detect_stop_line_flag == 1 and time.monotonic() - self.detect_stop_line_current_time >= self.detect_stop_line_time:
        self.ser.write(self.bike_args.stop_line)
        debug_print("已停车！！！")
        # 进入完赛状态，防止后续帧重复发送停车和转向指令。
        self.task = TASK_FINISHED
        debug_print(f"当前任务: {self.task}")
        return True
    return False
