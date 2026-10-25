from bike_order.config.state import State
import cv2
import numpy as np


def build_debug_views(self):
    """生成三个独立调试视图，不污染正式视觉数据。"""
    image_width, image_height = self.img_size

    def prepare_frame(frame):
        if frame is None:
            return np.zeros((image_height, image_width, 3), dtype=np.uint8)
        frame_copy = frame.copy()
        if len(frame_copy.shape) == 2:
            frame_copy = cv2.cvtColor(frame_copy, cv2.COLOR_GRAY2BGR)
        return cv2.resize(frame_copy, (image_width, image_height))

    img_debug = prepare_frame(self.img)
    warp_debug = prepare_frame(self.warp_img)
    edges_debug = prepare_frame(self.edges)


    # ======== 绘制停车线检测结果（粉色） ========
    for x1, y1, x2, y2 in self.stop_line_debug_segments:
        cv2.line(
            img_debug,
            (x1, y1),
            (x2, y2),
            (147, 20, 255),  # OpenCV BGR，深粉色
            4,               # 线宽4像素
            cv2.LINE_AA      # 抗锯齿
        )
    # ==========================================


    for lane_fit, fit_valid, y_range, color in (
        (
            self.left_fit,
            self.left_fit_valid,
            self.left_fit_y_range,
            (0, 255, 0),
        ),
        (
            self.right_fit,
            self.right_fit_valid,
            self.right_fit_y_range,
            (0, 255, 255),
        ),
    ):
        if not fit_valid or lane_fit is None or y_range is None:
            continue
        y_start = max(0, int(y_range[0]))
        y_end = min(image_height - 1, int(y_range[1]))
        if y_end <= y_start:
            continue
        # 实线只覆盖当前fit实际观测到的高度，避免把外推抛物线当作检测结果。
        ploty = np.arange(y_start, y_end + 1)
        fitx = np.polyval(lane_fit, ploty)
        valid = np.isfinite(fitx) & (fitx >= 0) & (fitx < image_width)
        lane_points = np.column_stack((fitx[valid], ploty[valid])).astype(np.int32)
        if len(lane_points) >= 2:
            cv2.polylines(warp_debug, [lane_points.reshape(-1, 1, 2)], False, color, 2)

    # 只在鸟瞰调试副本上绘制车辆控制参考，不参与正式视觉处理。
    # 紫色竖线表示自行车当前位置；橙色线表示最后发送的转向量期望跟踪方向。
    bike_center_x = image_width // 2
    guide_y_top = int(np.clip(self.y1, 0, image_height - 1))
    guide_y_bottom = int(np.clip(self.bottom_y, 0, image_height - 1))
    guide_y_top, guide_y_bottom = sorted((guide_y_top, guide_y_bottom))
    steering_value = self.x_error1
    if steering_value is None or not np.isfinite(steering_value):
        steering_value = 0
    # 转向量与图像横坐标方向相反；调试显示按每个控制单位一像素映射。
    ideal_x = int(
        np.clip(bike_center_x - float(steering_value), 0, image_width - 1)
    )
    guide_origin = (bike_center_x, guide_y_bottom)
    cv2.line(
        warp_debug,
        guide_origin,
        (bike_center_x, guide_y_top),
        (255, 0, 255),
        4,
    )
    cv2.line(
        warp_debug,
        guide_origin,
        (ideal_x, guide_y_top),
        (0, 128, 255),
        2,
    )

    # 回中目标使用本帧控制实际采样的x_mean1，不把舵量映射当作目标位置，
    # 也不使用过渡任务刚更新、将供下一帧使用的dynamic_shift_x重新计算。
    return_target_colors = {
        State.left_to_center: (255, 255, 0),   # 青色
        State.right_to_center: (0, 0, 255),   # 红色
    }
    if (
        self.state in return_target_colors
        and self.control_target_valid
        and self.x_mean1 is not None
        and np.isfinite(self.x_mean1)
        and 0 <= self.x_mean1 < image_width
    ):
        target_x = int(np.clip(round(self.x_mean1), 0, image_width - 1))
        target_color = return_target_colors[self.state]
        cv2.line(
            warp_debug,
            (target_x, guide_y_bottom),
            (target_x, guide_y_top),
            target_color,
            2,
        )
        cv2.putText(
            warp_debug,
            f"{self.state.name} target x={self.x_mean1:.1f}",
            (max(10, min(target_x + 8, image_width - 280)),
             max(15, guide_y_top - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            target_color,
            1,
        )

    for frame, label in (
        (img_debug, "self.img"),
        (warp_debug, "self.warp_img"),
        (edges_debug, "self.edges"),
    ):
        cv2.putText(
            frame,
            label,
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    state_name = self.state.name if isinstance(self.state, State) else str(self.state)
    lane_width_text = (
        "-" if self.lane_width_px is None else f"{self.lane_width_px:.1f}"
    )
    left_residual_text = (
        "-" if self.left_fit_residual is None else f"{self.left_fit_residual:.1f}"
    )
    right_residual_text = (
        "-" if self.right_fit_residual is None else f"{self.right_fit_residual:.1f}"
    )
    target_text = "-" if self.x_mean1 is None else f"{self.x_mean1:.1f}"
    raw_error_text = "-" if self.x_error is None else f"{self.x_error:.1f}"
    status_text = (
        f"state={state_name} task={self.task} err={self.error_flag} "
        f"fit=L{int(self.left_fit_valid)}/R{int(self.right_fit_valid)} "
        f"width={lane_width_text}"
    )
    control_text = (
        f"target_valid={int(self.control_target_valid)} x_mean1={target_text} "
        f"x_error={raw_error_text} x_error1={self.x_error1} "
        f"res=L{left_residual_text}/R{right_residual_text}"
    )
    for frame in (img_debug, warp_debug, edges_debug):
        cv2.putText(
            frame,
            status_text,
            (10, image_height - 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 0, 255),
            1,
        )
        cv2.putText(
            frame,
            control_text,
            (10, image_height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 255),
            1,
        )
    return img_debug, warp_debug, edges_debug
