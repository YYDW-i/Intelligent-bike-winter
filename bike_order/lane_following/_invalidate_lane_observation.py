from bike_order.debug.debug_stream import debug_print


def _invalidate_lane_observation(self):
    """粗定位失败时让当前帧失效，同时保留历史fit供后续重捕获。"""
    previous_valid = (self.left_fit_valid, self.right_fit_valid)
    self.left_fit_valid = False
    self.right_fit_valid = False
    self.left_fit_residual = None
    self.right_fit_residual = None
    self.left_fit_y_range = None
    self.right_fit_y_range = None
    self.lane_pair_valid = False
    self.control_target_valid = False
    self.left_fit_missed_frames += 1
    self.right_fit_missed_frames += 1
    self.error_flag = 1
    if previous_valid != (False, False):
        debug_print(
            "车道拟合有效性变化: left=False, right=False, "
            f"state={self.state}, task={self.task}"
        )
