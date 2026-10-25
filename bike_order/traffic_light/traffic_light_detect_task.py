from bike_order.config.state import TASK_OBSTACLE
from bike_order.config.state import TASK_TRAFFIC_LIGHT
from bike_order.config.state import TRAFFIC_LIGHT_GREEN
from bike_order.config.state import TRAFFIC_LIGHT_NONE
from bike_order.config.state import TRAFFIC_LIGHT_RED
from bike_order.debug.debug_stream import debug_print
from bike_order.debug.debug_stream import debug_print_rate_limited
import time


def traffic_light_detect_task(self):
    """确认红灯后停车，再确认绿灯并通知控制端启动。"""
    if self.task != TASK_TRAFFIC_LIGHT:
        return False

    expected_sign = (
        TRAFFIC_LIGHT_GREEN if self.waiting_for_green else TRAFFIC_LIGHT_RED
    )
    traffic_light_sign = self.img_traffic_light_detect()
    if traffic_light_sign == expected_sign:
        if traffic_light_sign == self.last_traffic_light_sign:
            self.catch_traffic_light_time += 1
        else:
            self.last_traffic_light_sign = traffic_light_sign
            self.catch_traffic_light_time = 1
    else:
        self.last_traffic_light_sign = traffic_light_sign
        self.catch_traffic_light_time = 0

    if self.catch_traffic_light_time < self.bike_args.traffic_light_confirm_frames and expected_sign == TRAFFIC_LIGHT_RED:
        return False
    elif (self.catch_traffic_light_time >= self.bike_args.traffic_light_confirm_frames and expected_sign == TRAFFIC_LIGHT_GREEN) or (self.wait_green_time !=-1 and time.monotonic() - self.wait_green_time > 10):
        self.ser.write(self.bike_args.traffic_light_start_data)
        self.waiting_for_green = False
        self.task = TASK_OBSTACLE
        debug_print("连续检测到绿灯，发送启动指令")
        return True
    elif expected_sign == TRAFFIC_LIGHT_GREEN and self.catch_traffic_light_time < self.bike_args.traffic_light_confirm_frames:
        return False

    self.catch_traffic_light_time = 0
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
