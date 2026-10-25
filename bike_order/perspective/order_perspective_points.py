import numpy as np


@staticmethod
def order_perspective_points(points):
    """把任意点击顺序的四点整理为左上、右上、左下、右下。"""
    source = np.asarray(points, dtype=np.float32)
    if source.shape != (4, 2) or not np.isfinite(source).all():
        raise ValueError("points 必须是 4 个有效的 [x, y] 坐标")
    if (
        np.any(source[:, 0] < 0)
        or np.any(source[:, 0] >= 640)
        or np.any(source[:, 1] < 0)
        or np.any(source[:, 1] >= 480)
    ):
        raise ValueError("透视点必须位于 640x480 相机画面内")

    distances = np.linalg.norm(source[:, None, :] - source[None, :, :], axis=2)
    distances += np.eye(4, dtype=np.float32) * 10000
    if float(np.min(distances)) < 5:
        raise ValueError("透视点过近或重复")

    by_y = source[np.argsort(source[:, 1])]
    top = by_y[:2][np.argsort(by_y[:2, 0])]
    bottom = by_y[2:][np.argsort(by_y[2:, 0])]
    ordered = np.vstack((top, bottom)).astype(np.float32)

    polygon = ordered[[0, 1, 3, 2]]
    polygon_next = np.roll(polygon, -1, axis=0)
    area = 0.5 * abs(
        float(np.sum(polygon[:, 0] * polygon_next[:, 1]))
        - float(np.sum(polygon[:, 1] * polygon_next[:, 0]))
    )
    if area < 1000 or float(np.mean(bottom[:, 1]) - np.mean(top[:, 1])) < 20:
        raise ValueError("四点范围过小或上下边界不清晰")
    return ordered
