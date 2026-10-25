import cv2
import numpy as np


def img_preprocess(self):
    """生成用于巡线的鸟瞰图和边缘图，并屏蔽蓝色锥桶区域。"""
    self._apply_pending_perspective()
    if self.img is None:
        return

    # OpenCV的8位LAB通道范围为0～255；L通道乘0.9以压低亮度。

    # 不修改 self.img，保留原图给红绿灯、锥桶、黄线检测
    lane_img = self.img.copy()

    # 1. 转 LAB
    lab = cv2.cvtColor(lane_img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # 2. 对亮度做局部均衡
    # 阴影区域被提亮，太阳区域不会被无限放大
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    lane_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # 3. 不建议一上来 medianBlur 9，先降到5
    lane_img = cv2.medianBlur(lane_img, 5)

    # 4. 透视变换
    self.warp_img = cv2.warpPerspective(
        lane_img,
        self.M,
        self.img_size
    )


    # OpenCV的8位LAB通道范围为0～255；L通道乘0.9以压低亮度。
    ## lab_img = cv2.cvtColor(self.img, cv2.COLOR_BGR2LAB)
    ## lab_img[:, :, 0] = lab_img[:, :, 0] * 0.9
    ## self.img = cv2.cvtColor(lab_img, cv2.COLOR_LAB2BGR)
    ## self.img = cv2.medianBlur(self.img, 9)
    ## self.warp_img = cv2.warpPerspective(self.img, self.M, self.img_size)



    # 反转蓝色掩膜后，白色表示允许保留的非锥桶区域。
    warp_img_hsv = cv2.cvtColor(self.warp_img, cv2.COLOR_BGR2HSV)
    blue_mask_white = cv2.inRange(
        warp_img_hsv,
        self.bike_args.blue_low,
        self.bike_args.blue_upper,
    )
    blue_mask_white = cv2.bitwise_not(blue_mask_white)
    kernel = np.ones((3, 3), np.uint8)
    blue_mask_white = cv2.erode(blue_mask_white, kernel, iterations=1)

    ## 新自适应阈值代码
    gray = cv2.cvtColor(
        self.warp_img,
        cv2.COLOR_BGR2GRAY
    )

    median = np.median(gray)

    low = int(max(10, 0.66 * median))
    high = int(min(255, 1.33 * median))

    edges = cv2.Canny(
        gray,
        low,
        high,
        apertureSize=3
    )

    ## edges = cv2.Canny(self.warp_img, 50, 40, apertureSize=3)

    edges = cv2.bitwise_and(edges, edges, mask=blue_mask_white)
    edges = cv2.dilate(edges, kernel, iterations=2)

    # 只保留当前现场标定的鸟瞰图巡线区域。
    edges_mask = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint8)
    cv2.rectangle(edges_mask, (80, 0), (580, 480), 255, thickness=cv2.FILLED)
    self.edges = cv2.bitwise_and(edges, edges, mask=edges_mask)
