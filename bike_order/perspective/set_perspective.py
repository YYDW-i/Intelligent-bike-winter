from bike_order.debug.debug_stream import debug_print
from pathlib import Path
import cv2
import numpy as np
import os


def set_perspective(self, points):
    """校验并保存矩阵，交由主循环在下一帧边界安全切换。"""
    source = self.order_perspective_points(points)
    destination = np.float32(
        [
            [220, 250],
            [420, 250],
            [220, 479],
            [420, 479],
        ]
    )
    matrix = cv2.getPerspectiveTransform(source, destination)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("无法由当前四点生成有效透视矩阵")

    matrix_inverse = np.linalg.inv(matrix)
    matrix_path = Path(__file__).resolve().with_name("perspective_M.npy")
    temporary_path = matrix_path.with_suffix(".tmp.npy")
    # 同一临时文件和待切换槽位均受锁保护，避免并发POST互相覆盖。
    with self.perspective_lock:
        np.save(temporary_path, matrix)
        os.replace(temporary_path, matrix_path)
        self.pending_perspective = (matrix, matrix_inverse)

    ordered_points = source.astype(int).tolist()
    debug_print(f"透视矩阵已保存，将在下一帧生效，原图四点: {ordered_points}")
    return {
        "points": ordered_points,
        "destination": destination.astype(int).tolist(),
    }
