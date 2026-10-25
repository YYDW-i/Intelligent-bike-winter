from bike_order.config.state import TASK_FINISHED
from bike_order.debug.debug_stream import debug_print
from bike_order.debug.debug_stream import debug_print_rate_limited
import numpy as np
import struct


def serial_send_x(self):
    """把横向误差转换为转向包；停车等待和完赛后不发送。"""
    if (
        self.error_flag == 1
        or not self.control_target_valid
        or self.x_error is None
        or not np.isfinite(self.x_error)
        or self.task == TASK_FINISHED
    ):
        return False

    # 图像横坐标与车辆转向方向相反，先反相再按模式设置增益。
    self.x_error1 = int(self.x_error * -1.3)
    if self.followlanes_only == 1:
        self.x_error1 = int(self.x_error1 * 1.3)
    else:
        self.x_error1 = int(self.x_error1 * 1.4)

    # 左右转向机构可能不对称，分别补偿正负方向。
    if self.x_error1 < 0:
        self.x_error1 = int(self.x_error1 * 1.15)
    elif self.x_error1 > 0:
        self.x_error1 = int(self.x_error1 * 1.3)

    self.x_error1 = max(-60, min(50, self.x_error1))
    if self.x_error_last == 100:
        self.x_error_last = self.x_error1
    elif abs(self.x_error1 - self.x_error_last) > 5:
        if self.x_error1 > self.x_error_last:
            self.x_error1 = self.x_error_last + 5
        else:
            self.x_error1 = self.x_error_last - 5
    self.x_error_last = self.x_error1

    # 转向协议：[帧头0xA5][指令0x00][16位有符号值高字节][低字节]。
    debug_print_rate_limited(
        "x_error1",
        f"x_error1: {self.x_error1}",
        0.5,
    )

    debug_print(f"x_error1: {self.x_error1}")
    error_x_packdata = struct.pack(
        "!BBBB",
        0xA5,
        0x00,
        (self.x_error1 >> 8) & 0xFF,
        self.x_error1 & 0xFF,
    )
    self.ser.write(error_x_packdata)
    return True

# ===== 旧赛制保留：箭头、变道和斑马线（正式主流程不调用） =====
