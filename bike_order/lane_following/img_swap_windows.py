from bike_order.config.state import State
from bike_order.debug.debug_stream import debug_print
import numpy as np


def img_swap_windows(self):
    """用8层滑动窗口追踪车道像素，并分别更新左右二次拟合。"""
    margin = 35
    minpix = 25
    previous_left_valid = self.left_fit_valid
    previous_right_valid = self.right_fit_valid
    previous_left_missed = self.left_fit_missed_frames
    previous_right_missed = self.right_fit_missed_frames
    previous_left_fit = (
        None if self.left_fit is None else np.copy(self.left_fit)
    )
    previous_right_fit = (
        None if self.right_fit is None else np.copy(self.right_fit)
    )
    previous_left_point_source = self.left_point_source
    previous_right_point_source = self.right_point_source
    previous_lane_width_px = self.lane_width_px

    # 每帧重新证明有效性；历史fit本身保留，只用于定位与短期恢复。
    self.left_fit_valid = False
    self.right_fit_valid = False
    self.left_fit_residual = None
    self.right_fit_residual = None
    self.left_fit_y_range = None
    self.right_fit_y_range = None
    self.lane_pair_valid = False
    self.control_target_valid = False
    try:
        left_expected = self.state in (
            State.left,
            State.center,
            State.left_to_center,
        ) or self.double_line_sign == 1
        right_expected = self.state in (
            State.right,
            State.center,
            State.right_to_center,
        ) or self.double_line_sign == 1
        left_fit_inds = []
        right_fit_inds = []
        left_valid_windows = 0
        right_valid_windows = 0
        nwindows = 8
        window_height = np.int32(self.img_size[1] / nwindows)
        nonzero = self.edges.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        for window in range(nwindows):
            win_y_low = self.img_size[1] - (window + 1) * window_height
            win_y_high = self.img_size[1] - window * window_height

            if left_expected:
                win_xleft_low = self.leftx_mean - margin
                win_xleft_high = self.leftx_mean + margin
                good_left_inds = (
                    (nonzeroy >= win_y_low)
                    & (nonzeroy < win_y_high)
                    & (nonzerox >= win_xleft_low)
                    & (nonzerox < win_xleft_high)
                ).nonzero()[0]
                if len(good_left_inds) > minpix:
                    left_fit_inds.append(good_left_inds)
                    left_valid_windows += 1
                    self.leftx_mean = np.int32(
                        np.median(nonzerox[good_left_inds])
                    )

            if right_expected:
                win_xright_low = self.rightx_mean - margin
                win_xright_high = self.rightx_mean + margin
                good_right_inds = (
                    (nonzeroy >= win_y_low)
                    & (nonzeroy < win_y_high)
                    & (nonzerox >= win_xright_low)
                    & (nonzerox < win_xright_high)
                ).nonzero()[0]
                if len(good_right_inds) > minpix:
                    right_fit_inds.append(good_right_inds)
                    right_valid_windows += 1
                    self.rightx_mean = np.int32(
                        np.median(nonzerox[good_right_inds])
                    )

        # 只让达到minpix的窗口参与拟合，避免少量局部噪声凑出巨大抛物线。
        if left_expected:
            left_lane_inds = (
                np.concatenate(left_fit_inds)
                if left_fit_inds
                else np.array([], dtype=np.int64)
            )
            leftx = nonzerox[left_lane_inds]
            lefty = nonzeroy[left_lane_inds]
            new_fit, residual, y_range = self._fit_lane_curve(
                leftx,
                lefty,
                left_valid_windows,
                nwindows,
                window_height,
                margin,
                self.left_fit,
                previous_left_missed,
                5,
                "左侧",
            )
            self.left_fit_residual = residual
            if new_fit is not None:
                self.left_fit = new_fit
                self.left_fit_valid = True
                self.left_fit_y_range = y_range
                current_x = np.polyval(self.left_fit, self.y)
                self.left_point_source = self.point_reverse_perspective(
                    (current_x, self.y)
                )

        if right_expected:
            right_lane_inds = (
                np.concatenate(right_fit_inds)
                if right_fit_inds
                else np.array([], dtype=np.int64)
            )
            rightx = nonzerox[right_lane_inds]
            righty = nonzeroy[right_lane_inds]
            right_offset = (
                -5 if self.state in (State.right, State.right_to_center) else 0
            )
            new_fit, residual, y_range = self._fit_lane_curve(
                rightx,
                righty,
                right_valid_windows,
                nwindows,
                window_height,
                margin,
                self.right_fit,
                previous_right_missed,
                right_offset,
                "右侧",
            )
            self.right_fit_residual = residual
            if new_fit is not None:
                self.right_fit = new_fit
                self.right_fit_valid = True
                self.right_fit_y_range = y_range
                current_x = np.polyval(self.right_fit, self.y)
                self.right_point_source = self.point_reverse_perspective(
                    (current_x, self.y)
                )

        self.lane_pair_valid = self._update_lane_width(margin)
        if (
            self.left_fit_valid
            and self.right_fit_valid
            and not self.lane_pair_valid
        ):
            # 当前双线宽度不可信时无法判断哪侧有误，两侧都不写入历史。
            # 否则被拒绝的坏fit可能在下一帧以“历史fit”身份重新参与控制。
            self.left_fit = previous_left_fit
            self.right_fit = previous_right_fit
            self.left_point_source = previous_left_point_source
            self.right_point_source = previous_right_point_source
            self.left_fit_valid = False
            self.right_fit_valid = False
            self.left_fit_y_range = None
            self.right_fit_y_range = None

        if self.state == State.center:
            if self.left_fit_valid and self.right_fit_valid:
                tracing_available = self.lane_pair_valid
            elif self.left_fit_valid or self.right_fit_valid:
                tracing_available = (
                    self.lane_width_px is not None
                    and np.isfinite(self.lane_width_px)
                    and self.lane_width_px > 0
                )
            else:
                tracing_available = False
        elif self.state in (State.left, State.left_to_center):
            tracing_available = self.left_fit_valid
        elif self.state in (State.right, State.right_to_center):
            tracing_available = self.right_fit_valid
        else:
            tracing_available = False

        self.left_fit_missed_frames = (
            0 if self.left_fit_valid else previous_left_missed + 1
        )
        self.right_fit_missed_frames = (
            0 if self.right_fit_valid else previous_right_missed + 1
        )
        self.error_flag = 0 if tracing_available else 1
        if (
            previous_left_valid != self.left_fit_valid
            or previous_right_valid != self.right_fit_valid
        ):
            debug_print(
                "车道拟合有效性变化: "
                f"left={self.left_fit_valid}, right={self.right_fit_valid}, "
                f"state={self.state}, task={self.task}"
            )
        return tracing_available
    except Exception as e:
        # 本帧任一步骤异常都视为整次观测失败，避免半更新fit污染历史。
        self.left_fit = previous_left_fit
        self.right_fit = previous_right_fit
        self.left_point_source = previous_left_point_source
        self.right_point_source = previous_right_point_source
        self.lane_width_px = previous_lane_width_px
        self.left_fit_valid = False
        self.right_fit_valid = False
        self.left_fit_residual = None
        self.right_fit_residual = None
        self.left_fit_y_range = None
        self.right_fit_y_range = None
        self.lane_pair_valid = False
        self.control_target_valid = False
        self.left_fit_missed_frames = previous_left_missed + 1
        self.right_fit_missed_frames = previous_right_missed + 1
        self.error_flag = 1
        debug_print(
            f"img_swap_windows异常: {e}; state={self.state}, "
            f"task={self.task}, error_flag={self.error_flag}, "
            f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
        )
        return False
