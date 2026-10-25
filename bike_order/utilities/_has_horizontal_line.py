import numpy as np


@staticmethod
def _has_horizontal_line(lines, min_horizontal_span, max_angle_deg):
    """只接受横向覆盖足够且与水平线夹角较小的Hough线段。"""
    if lines is None:
        return False
    try:
        segments = np.asarray(lines, dtype=float).reshape(-1, 4)
    except (TypeError, ValueError):
        return False

    for x1, y1, x2, y2 in segments:
        delta_x = abs(x2 - x1)
        delta_y = abs(y2 - y1)
        if delta_x < min_horizontal_span:
            continue
        angle_deg = float(np.degrees(np.arctan2(delta_y, delta_x)))
        if angle_deg <= max_angle_deg:
            return True
    return False
