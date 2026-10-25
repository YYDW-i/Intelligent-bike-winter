from bike_order.debug.debug_stream import debug_print
import math
import numpy as np


def _fit_lane_curve(
    self,
    lane_x,
    lane_y,
    valid_window_count,
    nwindows,
    window_height,
    margin,
    previous_fit,
    missed_frames,
    intercept_offset,
    lane_name,
):
    """用已有滑窗尺度校验当前帧车道像素，返回可信二次拟合。"""
    min_valid_windows = max(2, int(math.ceil(nwindows / 3)))
    min_y_span = window_height * (min_valid_windows - 1)
    if (
        len(lane_x) < 3
        or valid_window_count < min_valid_windows
        or np.ptp(lane_y) < min_y_span
    ):
        return None, None, None

    try:
        raw_fit, _, rank, _, _ = np.polyfit(lane_y, lane_x, 2, full=True)
    except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
        debug_print(f"{lane_name}车道拟合计算失败: {exc}")
        return None, None, None

    fitted_x = np.polyval(raw_fit, lane_y)
    residual = float(np.sqrt(np.mean((lane_x - fitted_x) ** 2)))
    if rank < 3 or not np.isfinite(raw_fit).all() or not np.isfinite(residual):
        return None, None, None
    if residual > margin:
        return None, residual, None

    new_fit = raw_fit.copy()
    new_fit[2] += intercept_offset
    sample_y = np.asarray((self.y, self.y1, self.bottom_y), dtype=float)
    sample_x = np.polyval(new_fit, sample_y)
    if (
        not np.isfinite(sample_x).all()
        or np.any(sample_x < 0)
        or np.any(sample_x >= self.img_size[0])
    ):
        return None, residual, None

    # 短期丢帧后仍与最后一次可信fit比较；连续失配达到现有滑窗数后
    # 才解除陈旧历史的约束，避免永久锁死真实的重新捕获。
    if previous_fit is not None and missed_frames < nwindows:
        previous_x = np.polyval(previous_fit, sample_y)
        if (
            np.isfinite(previous_x).all()
            and np.max(np.abs(sample_x - previous_x)) > margin
        ):
            return None, residual, None

    y_range = (int(np.min(lane_y)), int(np.max(lane_y)))
    return new_fit, residual, y_range
