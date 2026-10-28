import base64
import math
import socket
import struct
import threading
import time
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import serial
from sklearn.cluster import KMeans

import json
from urllib.parse import parse_qs

from collections import deque

import os

# 仅用于让直接运行脚本与 python -m 共用同一套包导入。
if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bike_order.config.bike_args import Bike_args
from bike_order.config.state import (
    State,
    TASK_FINISHED,
    TASK_OBSTACLE,
    TASK_SPEED_BUMP,
    TASK_SPRINT,
    TASK_STOP_LINE,
    TASK_TRAFFIC_LIGHT,
    TRAFFIC_LIGHT_GREEN,
    TRAFFIC_LIGHT_NONE,
    TRAFFIC_LIGHT_RED,
)
from bike_order.debug.debug_stream import (
    LOG_FILE,
    debug_log_rate_limit,
    debug_log_rate_limit_lock,
    debug_logs,
    debug_logs_lock,
    debug_print,
    debug_print_rate_limited,
)


cap = cv2.VideoCapture(0)


task_or_debug = 1 # 0表示比赛任务，1表示调试模式


class Bike_class:
    """完成逐帧巡线、赛道事件识别和串口控制。"""


    def __init__(self):
        # 参数、透视矩阵与硬件接口
        self.bike_args = Bike_args()
        self.kmeans = KMeans(n_clusters=2)
        # HTTP线程只负责生成并暂存新矩阵，主循环在下一帧统一切换。
        self.perspective_lock = threading.Lock()
        self.pending_perspective = None
        self.M = None
        self.M_inverse = None
        self.M_inverse_list = None
        self.get_warp_M()
        self.ser = serial.Serial("/dev/ttyUSB0", 115200, timeout=0)

        self.detect_stop_line_flag = 0  #是否检测到停车线（1是0否）
        self.detect_stop_line_current_time = 0  #检测到停车线的时间
        self.detect_stop_line_time = 0.5  #从检测到停车线到发出停止信号所用的时间

        # 巡线状态与拟合结果
        self.state = State.center
        self.dynamic_center_x = 320
        self.left_fit = None  # 二次拟合系数[a, b, c]，即x=a*y²+b*y+c
        self.right_fit = None
        # 历史fit用于下一帧粗定位；valid只表示“本帧重新观测并通过校验”。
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
        self.skip_frame_times = 0

        self.initial_skip_frame_times_deviate = 120
        self.initial_skip_frame_times_back = 100

        self.shift_to_center_x = 0
        self.to_center_x = 0
        self.dynamic_shift_x = 0
        self.bottom_dis = 0
        self.bottom_y = 440

        # 比赛任务。巡线始终运行，task只决定当前需要识别的赛道事件。
        self.task = TASK_STOP_LINE
        self.waiting_for_green = False

        # 锥桶避障状态
        self.skip_block_nums = 0
        self.last_block_state = State.center
        self.catch_block_times = 0
        self.followlanes_only = 1  # 1为普通巡线增益，0为避障增益
        self.block_detect_times = 0
        self.side_rest_start_flag = 0
        self.side_rest_time = 0
        self.avoidance_state_just_entered = False

        # 红绿灯与黄色横线状态
        self.last_traffic_light_sign = TRAFFIC_LIGHT_NONE
        self.catch_traffic_light_time = 0

        self.wait_green_time = -1

        self.speed_bump_line_times = 0
        self.stop_line_times = 0
        self.wait_speed_bump_clear_flag = 0
        self.speed_bump_slowdown_start_time = None

        # 当前帧及车道线检测中间结果
        self.img = None
        self.warp_img = None
        self.edges = None
        self.line_points_x = []
        self.left_line_x = []
        self.right_line_x = []
        self.leftx_mean = 0
        self.rightx_mean = 0
        self.left_point_source = None
        self.right_point_source = None
        self.catch_point_source = None
        self.left_detect_sign = 0
        self.right_detect_sign = 0
        self.double_line_sign = 0

        # 多帧平滑、目标点和控制误差
        self.rightx_mean_list = []
        self.leftx_mean_list = []
        self.x_mean_list = []  # 历史调试变量，正式流程未读取
        self.x_mean = None
        self.x_mean1 = None
        self.x_error = None
        self.last_x_error = None
        self.x_error1 = 0
        self.x_error_last = 100  # 首次发送转向量的哨兵值
        self.error_flag = 0
        self.control_target_valid = False
        self.last_control_mode = None

        # 图像尺寸与拟合曲线采样高度
        self.img_size = (640, 480)
        self.y = 160  # 反透视、绘图和障碍ROI参考高度，避障时动态变化
        self.y1 = 150  # 实际横向控制误差的固定采样高度

        # 调试功能默认关闭，不参与正式控制
        self.wait_back_center_flag_debug = 0
        self.record_flag = 0
        self.error_x_save_list = []
        self.debug_stream_server = None
        self.debug_stream_thread = None
        self.debug_stream_frames = (None, None, None)
        self.debug_stream_viewers = [0, 0, 0]
        self.debug_stream_frame_id = 0
        self.debug_stream_last_update = 0.0
        # 手机热点调试默认5 FPS，降低与SSH终端争抢带宽和编码CPU。
        self.debug_stream_interval = 0.2
        self.debug_stream_lifecycle_lock = threading.Lock()
        self.debug_stream_lock = threading.Lock()

        # 保存最近一次检测合格的停车线，用于持续显示
        self.stop_line_debug_segments = []

        # 以下变量和模板只供旧赛制函数使用，main_task不会读取
        self.wait_back_center_flag = 0
        self.block_nums = 3
        self.change_road_method = 3
        self.arrow_detect_upy = 260
        self.arrow_detect_downy = 480
        self.arrow_detect_deltax = 22
        self.last_change_road_direction = 0
        self.change_road_direction = 0
        self.catch_arrow_time = 0
        self.arrow_wait = 0
        self.change_index = 0
        self.near_dis = 5
        self.t3_times = 0
        self.t4_times = 0
        self.crossroad_method = 2
        self.last_crossroad_sign = 0
        self.road_detect_ratio = 0.15
        self.crossroad_detect_upy = 30
        self.crossroad_detect_downy = 180
        self.catch_crossroad_time = 0
        self.crossroad_detect_deltax = 25
        self.crossroad_detect_deltay = 10
        self.crossroad_mission_complete = 0
        self.remain_looptime = 0
        self.stop_skip_times = 0
        #self.img_left = cv2.imread("left.png")
        #self.img_right = cv2.imread("right.png")
        #self.img_left_small = (
        #    cv2.resize(self.img_left, (60, 120))
        #    if self.img_left is not None
        #    else None
        #)
        #self.img_right_small = (
        #    cv2.resize(self.img_right, (60, 120))
        #    if self.img_right is not None
        #    else None
        #)
        #if self.img_left_small is None or self.img_right_small is None:
        #    debug_print("箭头模板图片缺失，历史箭头识别函数将保持停用")

    from bike_order.perspective.get_warp_M import get_warp_M

    from bike_order.perspective.point_reverse_perspective import point_reverse_perspective

    from bike_order.utilities.interpolate_value import interpolate_value

    from bike_order.utilities.interpolate_inv import interpolate_inv

    from bike_order.perspective._reset_tracking_after_perspective import _reset_tracking_after_perspective

    from bike_order.perspective._apply_pending_perspective import _apply_pending_perspective

    from bike_order.lane_following._select_hough_x import _select_hough_x

    from bike_order.lane_following._fit_lane_curve import _fit_lane_curve

    from bike_order.lane_following._update_lane_width import _update_lane_width

    from bike_order.lane_following._invalidate_lane_observation import _invalidate_lane_observation

    from bike_order.lane_following.img_preprocess import img_preprocess

    from bike_order.lane_following.img_HoughLines import img_HoughLines

    from bike_order.lane_following.img_HoughLines_filter import img_HoughLines_filter

    from bike_order.lane_following.img_swap_windows import img_swap_windows

    from bike_order.lane_following.img_get_error_x import img_get_error_x

    from bike_order.obstacle.img_transition_line_task import img_transition_line_task

    from bike_order.legacy_tasks.get_to_another_road_task import get_to_another_road_task

    from bike_order.lane_following.img_dynamic_center_task import img_dynamic_center_task

    from bike_order.serial_control.serial_send_x import serial_send_x

    from bike_order.legacy_tasks.arrow_detect_task import arrow_detect_task

    from bike_order.legacy_tasks.change_road_detect_task import change_road_detect_task

    from bike_order.legacy_tasks.crosswalk_detect_task import crosswalk_detect_task

    from bike_order.traffic_light.img_traffic_light_detect import img_traffic_light_detect

    from bike_order.traffic_light.img_traffic_light_detect_time import img_traffic_light_detect_time

    from bike_order.traffic_light.traffic_light_detect_task import traffic_light_detect_task

    from bike_order.traffic_light.traffic_light_detect_time import traffic_light_detect_time

    from bike_order.traffic_light.init_traffic_light_yolo import init_traffic_light_yolo

    from bike_order.traffic_light.img_traffic_light_detect_yolo import img_traffic_light_detect_yolo

    from bike_order.traffic_light.traffic_light_detect_task_yolo import traffic_light_detect_task_yolo

    def main_task(self):
        """处理一帧图像，并在所有行驶任务中持续执行巡线控制。"""
        ret, self.img = cap.read()
        if not ret or self.img is None:
            self._invalidate_lane_observation()
            self.x_mean = None
            self.x_mean1 = None
            self.x_error = None
            if self.last_control_mode != "invalid":
                debug_print("摄像头获取图像帧失败，本帧控制目标失效")
                self.last_control_mode = "invalid"
            return False

        # 在亮度处理前识别信号灯，保留原始颜色；红灯确认后本帧不会再发送转向包。
        # self.traffic_light_detect_task() #一个靠识别，一个靠时间
        self.traffic_light_detect_time()

        # 巡线是各比赛任务的公共底层流程，不随self.task切换而关闭。
        self.img_preprocess()
        self.img_HoughLines()
        hough_found = self.img_HoughLines_filter()
        if not hough_found:
            hough_found = self.img_find_current_x()
        if hough_found:
            self.img_swap_windows()
        else:
            self._invalidate_lane_observation()

        self.img_get_error_x()
        self.serial_send_x()

        # 任务检测只改变巡线目标或发送速度指令，不取代上述巡线控制。
        self.detect_block_task()
        self.img_dynamic_center_task()
        self.img_transition_line_task()
        self.speed_bump_detect_task()
        speed_bump_recovered = self.speed_bump_recovery_task()
        if not speed_bump_recovered:
            # 加速包发出的同一帧不检查终点，避免连续发送互相冲突的加速/停车指令。
            self.stop_line_detect_task()
        return self.error_flag != 1

    from bike_order.lane_following.img_find_current_x import img_find_current_x

    from bike_order.obstacle.detect_block_task import detect_block_task

    from bike_order.obstacle.get_back_center_flag import get_back_center_flag

    from bike_order.utilities._has_horizontal_line import _has_horizontal_line

    from bike_order.speed_bump.img_yellow_line_detect import img_yellow_line_detect

    from bike_order.stop_line.img_stop_line_detect import img_stop_line_detect

    from bike_order.debug.build_debug_views import build_debug_views

    from bike_order.debug.build_debug_frame import build_debug_frame

    from bike_order.debug.get_debug_pixel import get_debug_pixel

    from bike_order.debug.debug_stream import update_debug_stream

    from bike_order.debug.debug_stream import start_debug_stream

    from bike_order.debug.debug_stream import _start_debug_stream

    from bike_order.debug.debug_stream import stop_debug_stream

    from bike_order.debug.debug_stream import _stop_debug_stream

    from bike_order.perspective.order_perspective_points import order_perspective_points

    from bike_order.perspective.set_perspective import set_perspective

    from bike_order.debug.save_debug_frame import save_debug_frame

    from bike_order.speed_bump.speed_bump_detect_task import speed_bump_detect_task

    from bike_order.sprint.speed_bump_recovery_task import speed_bump_recovery_task

    from bike_order.stop_line.stop_line_detect_task import stop_line_detect_task


if __name__ == "__main__":
    if task_or_debug == 0:
        bike = Bike_class()
        while True:
            bike.main_task()
    else:
        bike = Bike_class()
        debug_host = os.environ.get("BIKE_DEBUG_HOST", "127.0.0.1")
        if not bike.start_debug_stream(8000, host=debug_host):
            raise RuntimeError("远程视觉调试服务启动失败")
        try:
            while True:
                bike.main_task()
                bike.update_debug_stream()
        finally:
            bike.stop_debug_stream()
