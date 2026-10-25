from bike_order.config.state import State
from bike_order.debug.debug_stream import debug_print
import numpy as np


def img_get_error_x(self):
    """根据当前跟线状态生成目标轨迹，并计算横向控制误差。"""
    self.control_target_valid = False
    self.x_mean = None
    self.x_mean1 = None
    self.x_error = None
    if self.error_flag == 1:
        if self.last_control_mode != "invalid":
            debug_print(f"视觉本帧无可信控制目标: state={self.state}, task={self.task}")
            self.last_control_mode = "invalid"
        return False

    try:
        bottomx = None
        if self.state in (State.left, State.left_to_center):
            if not self.left_fit_valid or self.left_fit is None:
                raise ValueError("左侧状态缺少本帧有效左线")
            target_fit = np.copy(self.left_fit)
            target_fit[2] += self.bike_args.shifted_x + self.dynamic_shift_x
            control_mode = "left"
        elif self.state in (State.right, State.right_to_center):
            if not self.right_fit_valid or self.right_fit is None:
                raise ValueError("右侧状态缺少本帧有效右线")
            target_fit = np.copy(self.right_fit)
            target_fit[2] -= self.bike_args.shifted_x + self.dynamic_shift_x
            control_mode = "right"
        elif self.state == State.center:
            if self.left_fit_valid and self.right_fit_valid:
                if not self.lane_pair_valid:
                    raise ValueError("本帧双线宽度校验失败")
                # 双线都来自本帧时，保持原有二次曲线系数取中值逻辑。
                target_fit = (self.left_fit + self.right_fit) / 2
                control_mode = "center_double"
            elif self.left_fit_valid:
                if (
                    self.lane_width_px is None
                    or not np.isfinite(self.lane_width_px)
                    or self.lane_width_px <= 0
                ):
                    raise ValueError("仅左线有效且没有可靠历史车道宽")
                target_fit = np.copy(self.left_fit)
                target_fit[2] += self.lane_width_px / 2
                control_mode = "center_left_estimate"
            elif self.right_fit_valid:
                if (
                    self.lane_width_px is None
                    or not np.isfinite(self.lane_width_px)
                    or self.lane_width_px <= 0
                ):
                    raise ValueError("仅右线有效且没有可靠历史车道宽")
                target_fit = np.copy(self.right_fit)
                target_fit[2] -= self.lane_width_px / 2
                control_mode = "center_right_estimate"
            else:
                raise ValueError("中心状态没有本帧有效车道线")
        else:
            raise ValueError(f"未知巡线状态: {self.state}")

        target_samples = np.polyval(
            target_fit,
            np.asarray((self.y, self.y1, self.bottom_y), dtype=float),
        )
        if (
            not np.isfinite(target_samples).all()
            or np.any(target_samples < 0)
            or np.any(target_samples >= self.img_size[0])
        ):
            raise ValueError("目标轨迹在控制采样位置越界或非有限")

        self.x_mean = float(target_samples[0])
        self.x_mean1 = float(target_samples[1])
        bottomx = float(target_samples[2])
        if self.state in (State.left, State.left_to_center):
            self.bottom_dis = 320 - bottomx
        elif self.state in (State.right, State.right_to_center):
            self.bottom_dis = bottomx - 320

        self.catch_point_source = self.point_reverse_perspective(
            (self.x_mean, self.y)
        )
        # 转向控制固定使用y1高度，避免避障时动态改变y影响控制采样点。
        self.x_error = self.x_mean1 - 320
        if self.last_x_error is not None and np.isfinite(self.last_x_error):
            self.x_error = int(self.last_x_error * 0.3 + self.x_error * 0.7)
        if not np.isfinite(self.x_error):
            raise ValueError("横向控制误差不是有限数")
        self.last_x_error = self.x_error
        self.control_target_valid = True
        self.error_flag = 0
        if self.last_control_mode != control_mode:
            debug_print(f"控制目标模式切换: {control_mode}")
            self.last_control_mode = control_mode
        if self.record_flag:
            self.error_x_save_list.append(self.x_error)
        return True
    except ValueError as e:
        self.error_flag = 1
        self.control_target_valid = False
        self.x_mean = None
        self.x_mean1 = None
        self.x_error = None
        if self.last_control_mode != "invalid":
            debug_print(
                f"视觉本帧控制目标失效: {e}; state={self.state}, "
                f"task={self.task}"
            )
            self.last_control_mode = "invalid"
        return False
    except Exception as e:
        self.error_flag = 1
        self.control_target_valid = False
        self.x_mean = None
        self.x_mean1 = None
        self.x_error = None
        self.last_control_mode = "invalid"
        debug_print(
            f"img_get_error_x异常: {e}; state={self.state}, "
            f"task={self.task}, leftx_mean={self.leftx_mean}, "
            f"rightx_mean={self.rightx_mean}"
        )
        return False
