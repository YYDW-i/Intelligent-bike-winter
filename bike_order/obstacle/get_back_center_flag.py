from bike_order.debug.debug_stream import debug_print
import struct


def get_back_center_flag(self):
    """旧赛制：读取5字节状态包，判断下位机是否已完成回中。"""
    if self.ser.in_waiting < 5:
        return 0

    whether_done_data = self.ser.read(5)
    if len(whether_done_data) != 5:
        debug_print(
            "get_back_center_flag串口短读: "
            f"expected=5, actual={len(whether_done_data)}"
        )
        return 0

    # 状态包格式：[帧头][指令][数据1][数据2][校验]。
    whether_done_data = struct.unpack(">5B", whether_done_data)
    self.ser.flushInput()
    command = whether_done_data[1]
    if command == 1 and self.task == 0:
        return 1
    if command == 4 and self.task == 2:
        return 1
    return 0


# ===== 当前正式比赛任务（续） =====
