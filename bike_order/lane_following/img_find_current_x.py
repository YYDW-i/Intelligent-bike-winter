import numpy as np


def img_find_current_x(self):
    """霍夫粗定位失败后，从图像底部重新捕获左右车道线。"""
    if self.edges is None:
        return False

    bottom_part = self.edges[self.img_size[1] - 80:self.img_size[1], :]
    image_width = self.img_size[0]
    left_start = max(0, self.dynamic_center_x - self.bike_args.find_current_x_delta_x)
    left_end = min(image_width, self.dynamic_center_x)
    right_start = max(0, self.dynamic_center_x)
    right_end = min(image_width, self.dynamic_center_x + self.bike_args.find_current_x_delta_x)

    def find_line_x(search_img, current_delta_x):
        sums = np.sum(search_img, axis=0)
        if sums.size == 0 or not np.any(sums):
            return None
        num_zeros = (3 - len(sums) % 3) % 3
        # 只为三列分组补零，避免np.resize重复数据并制造假边缘。
        sums = np.pad(sums, (0, num_zeros), mode="constant")
        sums = np.sum(sums.reshape(-1, 3), axis=1)
        if not np.any(sums):
            return None
        return int(np.argmax(sums) * 3 + current_delta_x)

    leftx_mean = find_line_x(bottom_part[:, left_start:left_end], left_start)
    rightx_mean = find_line_x(bottom_part[:, right_start:right_end], right_start)

    self.left_detect_sign = 1 if leftx_mean is not None else 0
    self.right_detect_sign = 1 if rightx_mean is not None else 0
    if leftx_mean is not None:
        self.leftx_mean = leftx_mean
    if rightx_mean is not None:
        self.rightx_mean = rightx_mean

    return leftx_mean is not None or rightx_mean is not None
