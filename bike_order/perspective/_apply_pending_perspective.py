from bike_order.debug.debug_stream import debug_print


def _apply_pending_perspective(self):
    """在主循环帧边界原子切换透视矩阵，并让视觉重新捕获车道。"""
    with self.perspective_lock:
        pending = self.pending_perspective
        self.pending_perspective = None
    if pending is None:
        return False

    matrix, matrix_inverse = pending
    self.M = matrix
    self.M_inverse = matrix_inverse
    self.M_inverse_list = matrix_inverse.flatten()
    self._reset_tracking_after_perspective()
    debug_print("新透视矩阵已在帧边界生效，车道历史已清空")
    return True
