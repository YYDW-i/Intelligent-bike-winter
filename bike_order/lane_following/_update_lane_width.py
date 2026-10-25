import numpy as np


def _update_lane_width(self, margin):
    """仅用本帧双侧可信fit更新车道宽，异常宽度不污染历史值。"""
    if not (self.left_fit_valid and self.right_fit_valid):
        return False

    sample_y = np.asarray((self.y, self.y1, self.bottom_y), dtype=float)
    left_x = np.polyval(self.left_fit, sample_y)
    right_x = np.polyval(self.right_fit, sample_y)
    widths = right_x - left_x
    if (
        not np.isfinite(widths).all()
        or np.any(widths <= margin * 2)
        or np.any(widths >= self.img_size[0])
        or np.ptp(widths) > margin * 2
    ):
        return False

    candidate_width = float(np.median(widths))
    if (
        self.lane_width_px is not None
        and abs(candidate_width - self.lane_width_px) > margin * 2
    ):
        return False

    self.lane_width_px = candidate_width
    return True
