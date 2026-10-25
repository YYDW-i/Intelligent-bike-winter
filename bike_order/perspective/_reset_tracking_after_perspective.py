def _reset_tracking_after_perspective(self):
    """透视坐标变化后清除旧坐标系中的拟合与控制目标。"""
    self.warp_img = None
    self.edges = None
    self.line_points_x = []
    self.left_line_x = []
    self.right_line_x = []
    self.left_fit = None
    self.right_fit = None
    self.left_fit_valid = False
    self.right_fit_valid = False
    self.left_fit_residual = None
    self.right_fit_residual = None
    self.left_fit_y_range = None
    self.right_fit_y_range = None
    self.left_fit_missed_frames = 0
    self.right_fit_missed_frames = 0
    self.lane_width_px = None
    self.lane_pair_valid = False
    self.leftx_mean = 0
    self.rightx_mean = 0
    self.left_point_source = None
    self.right_point_source = None
    self.catch_point_source = None
    self.left_detect_sign = 0
    self.right_detect_sign = 0
    self.double_line_sign = 0
    self.dynamic_center_x = self.img_size[0] // 2
    self.leftx_mean_list.clear()
    self.rightx_mean_list.clear()
    self.x_mean_list.clear()
    self.x_mean = None
    self.x_mean1 = None
    self.x_error = None
    self.last_x_error = None
    self.bottom_dis = 0
    self.control_target_valid = False
    self.error_flag = 1
    self.last_control_mode = None
