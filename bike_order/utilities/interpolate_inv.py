def interpolate_inv(self, start_value, end_value, initial_times, current_times):
    """按当前帧数将数值从end_value线性回落到start_value。"""
    if initial_times <= 0:
        return int(start_value)
    current_times = max(0, min(current_times, initial_times))
    step = (end_value - start_value) / initial_times
    current_value = end_value - step * current_times
    return int(current_value)
