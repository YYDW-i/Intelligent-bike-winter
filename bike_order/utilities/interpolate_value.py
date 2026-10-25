def interpolate_value(self, start_value, end_value, initial_times, current_times):
    """按当前帧数将数值从start_value线性过渡到end_value。"""
    if initial_times <= 0:
        return int(end_value)
    current_times = max(0, min(current_times, initial_times))
    step = (end_value - start_value) / initial_times
    current_value = start_value + step * current_times
    return int(current_value)
