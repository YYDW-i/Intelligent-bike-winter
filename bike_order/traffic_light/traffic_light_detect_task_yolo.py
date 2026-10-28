from bike_order.config.state import TASK_OBSTACLE
from bike_order.config.state import TASK_TRAFFIC_LIGHT
from bike_order.config.state import TRAFFIC_LIGHT_NONE
from bike_order.config.state import TRAFFIC_LIGHT_RED
from bike_order.debug.debug_stream import debug_print
from bike_order.debug.debug_stream import debug_print_rate_limited
import time


def traffic_light_detect_task_yolo(self):
    """因参数范围内摄像头无法看到，因此以时间为准进行该任务"""
    if self.task != TASK_TRAFFIC_LIGHT:
        return False

    if not self.waiting_for_green:
        expected_sign = TRAFFIC_LIGHT_RED
        traffic_light_sign = self.img_traffic_light_detect_yolo()
        if traffic_light_sign == expected_sign:
            if traffic_light_sign == self.last_traffic_light_sign:
                self.catch_traffic_light_time += 1
            else:
                self.last_traffic_light_sign = traffic_light_sign
                self.catch_traffic_light_time = 1
        else:
            self.last_traffic_light_sign = traffic_light_sign
            self.catch_traffic_light_time = 0

    if self.catch_traffic_light_time < self.bike_args.traffic_light_confirm_frames:
        return False
    elif self.wait_green_time !=-1 and time.monotonic() - self.wait_green_time >= 10+1:
        self.ser.write(self.bike_args.traffic_light_start_data)
        self.waiting_for_green = False
        self.task = TASK_OBSTACLE
        debug_print("连续检测到绿灯，发送启动指令")
        return True
    elif self.waiting_for_green:
        return False

    self.last_traffic_light_sign = TRAFFIC_LIGHT_NONE
    if expected_sign == TRAFFIC_LIGHT_RED:
        self.ser.write(self.bike_args.traffic_light_stop_data)
        self.waiting_for_green = True

        self.wait_green_time = time.monotonic()

        debug_print("连续检测到红灯，发送停车指令")

    debug_print_rate_limited(
        "traffic-light-task",
        f"当前任务: {self.task}",
        1.0,
    )
    return True
