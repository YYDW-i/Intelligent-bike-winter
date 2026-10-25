import cv2
import numpy as np


def img_HoughLines(self):
    """检测近竖直直线，记录各直线在self.y处的x坐标。"""
    self.line_points_x.clear() 

    #累加器阈值。某条极坐标直线至少获得 200 个边缘点投票，才会被接受
    lines = cv2.HoughLines(self.edges, 1, np.pi / 180, threshold=140) 
    if lines is not None:
        for line in lines:
            # rho为原点到直线的距离，theta为直线法线与x轴的夹角。
            rho, theta = line[0]
            theta_degree = np.degrees(theta)
            if theta_degree > 90:
                theta_degree = 180 - theta_degree
            if np.abs(theta_degree) > 40:
                continue
            elif np.abs(theta) == 0:
                self.line_points_x.append(int(rho))
            else:
                m = -1 / np.tan(theta)
                b = rho / np.sin(theta)
                self.line_points_x.append(int((self.y - b) / m))
