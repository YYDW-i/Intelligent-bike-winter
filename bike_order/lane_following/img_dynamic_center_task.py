from bike_order.config.state import State
from bike_order.debug.debug_stream import debug_print
import numpy as np


def img_dynamic_center_task(self):
    """聚类最近的单侧车道线位置，更新弯道中的动态中心。"""
    try:
        if self.state in (State.right, State.right_to_center):
            if len(self.rightx_mean_list) != 10:
                if self.error_flag != 1 and self.right_fit_valid:
                    self.rightx_mean_list.append(self.rightx_mean)
            else:
                # 只聚类后5帧，降低较早观测和偶发噪声的影响。
                rightx_mean_data = np.array(
                    self.rightx_mean_list[5:]
                ).reshape(-1, 1)
                self.kmeans.fit(rightx_mean_data)
                labels = self.kmeans.labels_
                count = np.bincount(labels)
                if len(count) == 2:
                    if count[0] > count[1]:
                        kmeans_rightx_mean = int(
                            np.mean(rightx_mean_data[labels == 0])
                        )
                    else:
                        kmeans_rightx_mean = int(
                            np.mean(rightx_mean_data[labels == 1])
                        )
                    self.dynamic_center_x = (
                        kmeans_rightx_mean - self.to_center_x + 13
                    )
                self.rightx_mean_list.clear()

        elif self.state in (State.left, State.left_to_center):
            if len(self.leftx_mean_list) != 10:
                if self.error_flag != 1 and self.left_fit_valid:
                    self.leftx_mean_list.append(self.leftx_mean)
            else:
                leftx_mean_data = np.array(
                    self.leftx_mean_list[5:]
                ).reshape(-1, 1)
                self.kmeans.fit(leftx_mean_data)
                labels = self.kmeans.labels_
                count = np.bincount(labels)
                if len(count) == 2:
                    if count[0] > count[1]:
                        kmeans_leftx_mean = int(
                            np.mean(leftx_mean_data[labels == 0])
                        )
                    else:
                        kmeans_leftx_mean = int(
                            np.mean(leftx_mean_data[labels == 1])
                        )
                    self.dynamic_center_x = (
                        kmeans_leftx_mean + self.to_center_x - 13
                    )
                self.leftx_mean_list.clear()
        else:
            self.dynamic_center_x = 320

    except Exception as e:
        debug_print(
            f"img_dynamic_center_task异常: {e}; state={self.state}, "
            f"task={self.task}, error_flag={self.error_flag}, "
            f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
        )
