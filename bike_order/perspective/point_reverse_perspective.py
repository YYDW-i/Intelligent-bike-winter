def point_reverse_perspective(self, point):
    """把鸟瞰图中的(x, y)坐标还原到相机原图。"""
    x, y = point
    denom = self.M_inverse_list[6] * x + self.M_inverse_list[7] * y + 1
    x_transformed = (
        self.M_inverse_list[0] * x
        + self.M_inverse_list[1] * y
        + self.M_inverse_list[2]
    ) / denom
    y_transformed = (
        self.M_inverse_list[3] * x
        + self.M_inverse_list[4] * y
        + self.M_inverse_list[5]
    ) / denom
    return int(x_transformed), int(y_transformed)
