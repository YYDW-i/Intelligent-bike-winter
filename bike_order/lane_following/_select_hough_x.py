import numpy as np


def _select_hough_x(self, candidates, historical_fit, previous_mean):
    """按历史曲线、历史粗位置、当前中位数的顺序选择Hough候选。"""
    if len(candidates) == 1:
        return int(candidates[0])

    reference_x = None
    if historical_fit is not None:
        historical_x = np.polyval(historical_fit, self.y)
        if np.isfinite(historical_x) and 0 <= historical_x < self.img_size[0]:
            reference_x = float(historical_x)

    if reference_x is None and previous_mean is not None:
        if np.isfinite(previous_mean) and 0 < previous_mean < self.img_size[0]:
            reference_x = float(previous_mean)

    if reference_x is not None:
        return int(min(candidates, key=lambda point_x: abs(point_x - reference_x)))

    # 首次启动没有时序参考时，以中位数为稳健中心，再吸附到真实候选。
    median_x = float(np.median(candidates))
    return int(min(candidates, key=lambda point_x: abs(point_x - median_x)))
