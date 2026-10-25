from bike_order.debug.debug_stream import debug_print
from pathlib import Path
import cv2
import numpy as np


def get_warp_M(self):
    """计算原图到鸟瞰图的透视矩阵及其逆矩阵。"""
    matrix_path = Path(__file__).resolve().with_name("perspective_M.npy")
    if matrix_path.is_file():
        self.M = np.load(matrix_path, allow_pickle=False)
        if self.M.shape != (3, 3) or not np.isfinite(self.M).all():
            raise ValueError(f"透视矩阵无效: {matrix_path}")
        self.M_inverse = np.linalg.inv(self.M)
    else:
        # 沿用原代码中已经实车调好的固定标定参数。
        objdx = 200
        objdy = 230
        imgdx = 220
        imgdy = 250
        list_pst = [[172, 330], [461, 330], [75, 475], [546, 475]]
        pts1 = np.float32(list_pst)
        pts2 = np.float32(
            [
                [imgdx, imgdy],
                [imgdx + objdx, imgdy],
                [imgdx, imgdy + objdy],
                [imgdx + objdx, imgdy + objdy],
            ]
        )
        self.M = cv2.getPerspectiveTransform(pts1, pts2)
        self.M_inverse = cv2.getPerspectiveTransform(pts2, pts1)
        debug_print(f"未找到 {matrix_path.name}，使用原固定逆透视参数")
    self.M_inverse_list = self.M_inverse.flatten()
