import cv2
import numpy as np


def get_debug_pixel(self, view, x, y):
    """读取调试视图指定坐标处的 BGR、RGB 和 OpenCV HSV。"""

    if view == 0:
        frame = self.img
    elif view == 1:
        frame = self.warp_img
    elif view == 2:
        frame = self.edges
    else:
        return None

    if frame is None:
        return None

    height, width = frame.shape[:2]

    if x < 0 or x >= width or y < 0 or y >= height:
        return None

    # edges 是单通道灰度图
    if len(frame.shape) == 2:
        value = int(frame[y, x])
        b = value
        g = value
        r = value

    else:
        # OpenCV 图像内部排列是 BGR
        b, g, r = frame[y, x][:3]
        b = int(b)
        g = int(g)
        r = int(r)

    # 构造一个 1×1 的 BGR 图像，让 OpenCV 自己完成 HSV 转换
    bgr_pixel = np.uint8([[[b, g, r]]])

    hsv_pixel = cv2.cvtColor(
        bgr_pixel,
        cv2.COLOR_BGR2HSV
    )[0, 0]

    h = int(hsv_pixel[0])
    s = int(hsv_pixel[1])
    v = int(hsv_pixel[2])

    return {
        "x": x,
        "y": y,
        "bgr": [b, g, r],
        "rgb": [r, g, b],
        "hsv": [h, s, v],
    }
