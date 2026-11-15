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

os.makedirs("logs", exist_ok=True)

LOG_FILE = (
    "logs/debug_" +
    time.strftime("%Y%m%d_%H%M%S") +
    ".log"
)


cap = cv2.VideoCapture(0)

debug_logs = deque(maxlen=200)
debug_logs_lock = threading.Lock()
debug_log_sequence = 0
debug_log_rate_limit = {}
debug_log_rate_limit_lock = threading.Lock()

task_or_debug = 1 # 0表示比赛任务，1表示调试模式

def debug_print(message):

    global debug_log_sequence

    current_time = time.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    log_message = f"[{current_time}] {message}"

    # 1. 终端输出
    print(log_message)


    # 2. 保存网页调试日志
    with debug_logs_lock:
        debug_log_sequence += 1
        debug_logs.append(
            {
                "id": debug_log_sequence,
                "time": current_time,
                "message": str(message)
            }
        )


    # 3. 保存本地文件
    with open(LOG_FILE,"a",encoding="utf-8") as f:
        f.write(log_message+"\n")


def debug_print_rate_limited(key, message, interval=1.0):
    """限制高频调试信息，避免终端和日志I/O挤占远程调试链路。"""
    now = time.monotonic()
    with debug_log_rate_limit_lock:
        last_time = debug_log_rate_limit.get(key)
        if last_time is not None and now - last_time < interval:
            return False
        debug_log_rate_limit[key] = now
    debug_print(message)
    return True

class State(Enum):
    left = 1
    right = 2
    center = 3
    left_to_center = 4  # 从左侧边线平滑回到中线
    right_to_center = 5  # 从右侧边线平滑回到中线


# 巡线是所有行驶任务共用的基础能力，不单独占用task编号。
# task只表示赛道事件，按实际出现顺序从0开始编号。
TASK_TRAFFIC_LIGHT = 0
TASK_OBSTACLE = 1
TASK_SPEED_BUMP = 2
TASK_SPRINT = 3
TASK_STOP_LINE = 4
TASK_FINISHED = 5

TRAFFIC_LIGHT_NONE = 0
TRAFFIC_LIGHT_RED = 1
TRAFFIC_LIGHT_GREEN = 2

TRAFFIC_LIGHT_ROI = (400, 0, 550, 200)
TRAFFIC_LIGHT_DEBUG_VIEWS = {
    3: ("Plus", "img_traffic_light_detect_timeplus"),
    4: ("Pro", "_preview_traffic_light_pro"),
}
DEBUG_VIEW_COUNT = 3 + len(TRAFFIC_LIGHT_DEBUG_VIEWS)
LAMP_COLORS = {"red": (0, 0, 255), "yellow": (0, 255, 255), "green": (0, 255, 0)}


class _TrafficLightPreview:
    """保存当前帧的诊断标记以及本视图独立的确认历史。"""

    def __init__(self, frame, history):
        self.frame = frame
        self.history = history
        self.status = "NO FRAME"
        self.steps = {}
        self.boxes = {}
        self.dots = []
        self.pair = None
        self.green_gate = None

    def record(self, step, detail="", *, box=None):
        count, first_detail = self.steps.get(step, (0, detail))
        self.steps[step] = count + 1, first_detail
        if box is not None:
            self.boxes.setdefault(step, box)

    def dot(self, name, center):
        if len(self.dots) < 80:
            self.dots.append((name, center))


class Bike_args:
    """集中保存需要现场标定的视觉参数和下位机通信数据包。"""

    def __init__(self):
        # 颜色阈值（OpenCV HSV）
        # 阴影之下亮度阈值可以放宽
        self.blue_low = np.array([90, 120, 70])
        self.blue_upper = np.array([125, 255, 255])
        self.yellow_low = np.array([20, 10, 100])
        self.yellow_upper = np.array([90, 255, 255])

        #self.yellow_low_stop = np.array([0, 0, 100])  #下午晚的停车线
        #self.yellow_upper_stop = np.array([30, 30, 255])  #下午晚的停车线

        self.yellow_low_stop = np.array([0, 0, 200])   #中午的停车线
        self.yellow_upper_stop = np.array([50, 100, 255])   #中午的停车线

        self.red_low1 = np.array([0,90,220])
        self.red_up1  = np.array([30,255,255])

        self.red_low2 = np.array([160,200,220])
        self.red_up2  = np.array([180,255,255])
        
        self.green_low = np.array([30,20,220])
        self.green_upper = np.array([80,255,255])
 
        self.black_low = np.array([100,100,50])      #中午的黑色（红绿灯）
        self.black_upper = np.array([120,150,100])   #中午的黑色（红绿灯）

        #self.black_low = np.array([80,100,35])
        #self.black_upper = np.array([120,180,150])

        # 红绿灯检测；以下数值均为待实车标定的初值
        self.traffic_light_min_area = 10

        #self.traffic_time_black_area = 330  #中午的红绿灯黑色阈值
        self.traffic_time_black_area = 500 #350      #下午晚的红绿灯黑色阈值
        #self.traffic_time_black_area = 200  #上午的红绿灯黑色阈值

        self.stop_yellow_area = 0.04  # 中午的停车线面积占比阈值
        #self.stop_yellow_area = 1       # 下午晚的停车线面积占比阈值
 
        self.traffic_light_confirm_frames = 2

        # 巡线参数
        self.find_current_x_delta_x = 200  # 动态中心左右两侧的粗搜索半宽
        self.shifted_x = 17  # 跟随单侧边线时的基础横向偏移

        # 锥桶检测参数
        self.block_detect_y = 130
        self.block_detect_delta_y = 50  # ROI纵向范围为[100, 180)
        self.block_h_upper = 20  # 锥桶轮廓最小高度

        # 减速带和停止线共用的黄色横线检测参数
        self.stop_line1_detect_y = 250
        self.stop_wait_time = -1

        # 减速带检测参数
        self.horizontal_line_hough_threshold = 140  
        self.horizontal_line_min_length = 115
        self.horizontal_line_max_gap = 10

        # 停止线检测参数
        self.horizontal_stopline_hough_threshold = 100  #投票阈值
        self.horizontal_stopline_min_length = 350  #检测到的直线至少多长
        self.horizontal_stopline_max_gap = 10  #允许线段断开多远

        # 减速带提取参数
        self.horizontal_line_min_span = 50
        self.horizontal_line_max_angle_deg = 15

        # 停止线提取参数
        self.horizontal_stopline_min_span = 200   #最小跨度
        self.horizontal_stopline_max_angle_deg = 3   #最大角度偏差

        #检测重复帧数
        self.yellow_line_confirm_frames = 1

        # 下位机数据包；复用关系必须在联调时与控制端确认
        self.block_avoid_data = struct.pack("!BB", 0xA5, 0x01)  #减速指令
        self.stop_line = struct.pack("!BB", 0xA5, 0x05)         #停车指令
        self.speedup_data = struct.pack("!BB", 0xA5, 0x04)      #加速指令
        self.crosswalk_data = struct.pack("!BB", 0xA5, 0x05)    # 仅供旧斑马线代码使用
        self.traffic_light_start_data = struct.pack("!BB", 0xA5, 0x02)      # 仅供旧红绿灯起步使用
        self.block_speedup_data = struct.pack("!BB", 0xA5, 0x03)    # 仅供锥桶避障加速使用

        self.traffic_light_stop_data = self.stop_line          #红绿灯看到红灯后停车

        self.speed_bump_slowdown_data = self.block_avoid_data  #看到减速带减速（规则规定不减速）
        self.speed_bump_slowdown_seconds = 2.0               #看到减速带后持续时间（默认10s后加速）

        self.change_road_difx = 20  # 仅供旧变道代码使用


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
        self.detect_stop_line_time = 0.0  #从检测到停车线到发出停止信号所用的时间
        self.block_time = -1
     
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

        self.initial_skip_frame_times_deviate = 100
        self.initial_skip_frame_times_back = 100

        self.shift_to_center_x = 0
        self.to_center_x = 0
        self.dynamic_shift_x = 0
        self.bottom_dis = 0
        self.bottom_y = 440

        # 比赛任务。巡线始终运行，task只决定当前需要识别的赛道事件。
        self.task = TASK_TRAFFIC_LIGHT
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
        self.traffic_black_area_list = []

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
        self.debug_stream_frames = (None,) * DEBUG_VIEW_COUNT
        self.debug_stream_viewers = [0] * DEBUG_VIEW_COUNT
        self.debug_stream_frame_id = 0
        self.debug_stream_last_update = 0.0
        # 手机热点调试默认5 FPS，降低与SSH终端争抢带宽和编码CPU。
        self.debug_stream_interval = 0.2
        self.debug_stream_lifecycle_lock = threading.Lock()
        self.debug_stream_lock = threading.Lock()
        self.traffic_light_previews = {}

        # 保存最近一次检测合格的停车线，用于持续显示
        self.stop_line_debug_segments = []
        # 仅供摄像头调试视图使用：原始帧、灯框和红黄绿中心坐标。
        self.traffic_light_debug_detection = None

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
        #self.traffic_light_detect_task() #一个靠亮度识别，一个靠黑色
        self.traffic_light_detect_time() #黑色+时间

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

    # ===== 巡线相关函数 =====
    def get_warp_M(self):
        """计算原图到鸟瞰图的透视矩阵及其逆矩阵。"""
        matrix_path = Path(__file__).resolve().with_name("perspective_M.npy")
        if matrix_path.is_file():
            self.M = np.load(matrix_path, allow_pickle=False)
            if self.M.shape != (3, 3) or not np.isfinite(self.M).all():
                raise ValueError(f"透视矩阵无效: {matrix_path}")
            self.M_inverse = np.linalg.inv(self.M)
        else:
            # 沿用原代码中已经实车调好的固定标定参数。
            objdx = 200
            objdy = 230
            imgdx = 220
            imgdy = 250
            list_pst = [[172, 330], [461, 330], [75, 475], [546, 475]]
            pts1 = np.float32(list_pst)
            pts2 = np.float32(
                [
                    [imgdx, imgdy],
                    [imgdx + objdx, imgdy],
                    [imgdx, imgdy + objdy],
                    [imgdx + objdx, imgdy + objdy],
                ]
            )
            self.M = cv2.getPerspectiveTransform(pts1, pts2)
            self.M_inverse = cv2.getPerspectiveTransform(pts2, pts1)
            debug_print(f"未找到 {matrix_path.name}，使用原固定逆透视参数")
        self.M_inverse_list = self.M_inverse.flatten()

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

    def _select_hough_x(self, candidates, historical_fit, previous_mean):
        """按历史曲线、历史粗位置、当前中位数的顺序选择Hough候选。"""
        if len(candidates) == 1:
            return int(candidates[0])

        reference_x = None
        if historical_fit is not None:
            historical_x = np.polyval(historical_fit, self.y)
            if np.isfinite(historical_x) and 0 <= historical_x < self.img_size[0]:
                reference_x = float(historical_x)

        if reference_x is None and previous_mean is not None:
            if np.isfinite(previous_mean) and 0 < previous_mean < self.img_size[0]:
                reference_x = float(previous_mean)

        if reference_x is not None:
            return int(min(candidates, key=lambda point_x: abs(point_x - reference_x)))

        # 首次启动没有时序参考时，以中位数为稳健中心，再吸附到真实候选。
        median_x = float(np.median(candidates))
        return int(min(candidates, key=lambda point_x: abs(point_x - median_x)))

    def _fit_lane_curve(
        self,
        lane_x,
        lane_y,
        valid_window_count,
        nwindows,
        window_height,
        margin,
        previous_fit,
        missed_frames,
        intercept_offset,
        lane_name,
    ):
        """用已有滑窗尺度校验当前帧车道像素，返回可信二次拟合。"""
        min_valid_windows = max(2, int(math.ceil(nwindows / 3)))
        min_y_span = window_height * (min_valid_windows - 1)
        if (
            len(lane_x) < 3
            or valid_window_count < min_valid_windows
            or np.ptp(lane_y) < min_y_span
        ):
            return None, None, None

        try:
            raw_fit, _, rank, _, _ = np.polyfit(lane_y, lane_x, 2, full=True)
        except (TypeError, ValueError, np.linalg.LinAlgError) as exc:
            debug_print(f"{lane_name}车道拟合计算失败: {exc}")
            return None, None, None

        fitted_x = np.polyval(raw_fit, lane_y)
        residual = float(np.sqrt(np.mean((lane_x - fitted_x) ** 2)))
        if rank < 3 or not np.isfinite(raw_fit).all() or not np.isfinite(residual):
            return None, None, None
        if residual > margin:
            return None, residual, None

        new_fit = raw_fit.copy()
        new_fit[2] += intercept_offset
        sample_y = np.asarray((self.y, self.y1, self.bottom_y), dtype=float)
        sample_x = np.polyval(new_fit, sample_y)
        if (
            not np.isfinite(sample_x).all()
            or np.any(sample_x < 0)
            or np.any(sample_x >= self.img_size[0])
        ):
            return None, residual, None

        # 短期丢帧后仍与最后一次可信fit比较；连续失配达到现有滑窗数后
        # 才解除陈旧历史的约束，避免永久锁死真实的重新捕获。
        if previous_fit is not None and missed_frames < nwindows:
            previous_x = np.polyval(previous_fit, sample_y)
            if (
                np.isfinite(previous_x).all()
                and np.max(np.abs(sample_x - previous_x)) > margin
            ):
                return None, residual, None

        y_range = (int(np.min(lane_y)), int(np.max(lane_y)))
        return new_fit, residual, y_range

    def _update_lane_width(self, margin):
        """仅用本帧双侧可信fit更新车道宽，异常宽度不污染历史值。"""
        if not (self.left_fit_valid and self.right_fit_valid):
            return False

        sample_y = np.asarray((self.y, self.y1, self.bottom_y), dtype=float)
        left_x = np.polyval(self.left_fit, sample_y)
        right_x = np.polyval(self.right_fit, sample_y)
        widths = right_x - left_x
        if (
            not np.isfinite(widths).all()
            or np.any(widths <= margin * 2)
            or np.any(widths >= self.img_size[0])
            or np.ptp(widths) > margin * 2
        ):
            return False

        candidate_width = float(np.median(widths))
        if (
            self.lane_width_px is not None
            and abs(candidate_width - self.lane_width_px) > margin * 2
        ):
            return False

        self.lane_width_px = candidate_width
        return True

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

    def img_preprocess(self):
        """生成用于巡线的鸟瞰图和边缘图，并屏蔽蓝色锥桶区域。"""
        self._apply_pending_perspective()
        if self.img is None:
            return

        # OpenCV的8位LAB通道范围为0～255；L通道乘0.9以压低亮度。
        
        # 不修改 self.img，保留原图给红绿灯、锥桶、黄线检测
        lane_img = self.img.copy()

        # 1. 转 LAB
        lab = cv2.cvtColor(lane_img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # 2. 对亮度做局部均衡
        # 阴影区域被提亮，太阳区域不会被无限放大
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )
        l = clahe.apply(l)

        lab = cv2.merge((l, a, b))
        lane_img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        # 3. 不建议一上来 medianBlur 9，先降到5
        lane_img = cv2.medianBlur(lane_img, 5)

        # 4. 透视变换
        self.warp_img = cv2.warpPerspective(
            lane_img,
            self.M,
            self.img_size
        )


        # OpenCV的8位LAB通道范围为0～255；L通道乘0.9以压低亮度。
        ## lab_img = cv2.cvtColor(self.img, cv2.COLOR_BGR2LAB)
        ## lab_img[:, :, 0] = lab_img[:, :, 0] * 0.9
        ## self.img = cv2.cvtColor(lab_img, cv2.COLOR_LAB2BGR)
        ## self.img = cv2.medianBlur(self.img, 9)
        ## self.warp_img = cv2.warpPerspective(self.img, self.M, self.img_size)



        # 反转蓝色掩膜后，白色表示允许保留的非锥桶区域。
        warp_img_hsv = cv2.cvtColor(self.warp_img, cv2.COLOR_BGR2HSV)
        blue_mask_white = cv2.inRange(
            warp_img_hsv,
            self.bike_args.blue_low,
            self.bike_args.blue_upper,
        )
        blue_mask_white = cv2.bitwise_not(blue_mask_white)
        kernel = np.ones((3, 3), np.uint8)
        blue_mask_white = cv2.erode(blue_mask_white, kernel, iterations=1)

        ## 新自适应阈值代码
        gray = cv2.cvtColor(
            self.warp_img,
            cv2.COLOR_BGR2GRAY
        )

        median = np.median(gray)

        low = int(max(10, 0.66 * median))
        high = int(min(255, 1.33 * median))

        edges = cv2.Canny(
            gray,
            low,
            high,
            apertureSize=3
        )

        ## edges = cv2.Canny(self.warp_img, 50, 40, apertureSize=3)

        edges = cv2.bitwise_and(edges, edges, mask=blue_mask_white)
        edges = cv2.dilate(edges, kernel, iterations=2)

        # 只保留当前现场标定的鸟瞰图巡线区域。
        edges_mask = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint8)
        cv2.rectangle(edges_mask, (80, 0), (580, 480), 255, thickness=cv2.FILLED)
        self.edges = cv2.bitwise_and(edges, edges, mask=edges_mask)

    def img_HoughLines(self):
        """检测近竖直直线，记录各直线在self.y处的x坐标。"""
        self.line_points_x.clear() 

        #累加器阈值。某条极坐标直线至少获得 200 个边缘点投票，才会被接受
        lines = cv2.HoughLines(self.edges, 1, np.pi / 180, threshold=140) 
        if lines is not None:
            for line in lines:
                # rho为原点到直线的距离，theta为直线法线与x轴的夹角。
                rho, theta = line[0]
                theta_degree = np.degrees(theta)
                if theta_degree > 90:
                    theta_degree = 180 - theta_degree
                if np.abs(theta_degree) > 40:
                    continue
                elif np.abs(theta) == 0:
                    self.line_points_x.append(int(rho))
                else:
                    m = -1 / np.tan(theta)
                    b = rho / np.sin(theta)
                    self.line_points_x.append(int((self.y - b) / m))

    def img_HoughLines_filter(self):
        """按动态中心把Hough结果分到左右车道，并返回粗定位是否可用。"""
        self.left_line_x.clear()
        self.right_line_x.clear()
        self.left_detect_sign = 0
        self.right_detect_sign = 0

        for point_x in self.line_points_x:
            if (
                self.dynamic_center_x - self.bike_args.find_current_x_delta_x
                < point_x
                < self.dynamic_center_x
            ):
                self.left_line_x.append(point_x)
                cv2.circle(
                    self.warp_img, (point_x, self.y), 5, (255, 255, 255), -1
                )
            elif (
                self.dynamic_center_x
                < point_x
                < self.dynamic_center_x + self.bike_args.find_current_x_delta_x
            ):
                self.right_line_x.append(point_x)
                cv2.circle(
                    self.warp_img, (point_x, self.y), 5, (255, 255, 255), -1
                )

        left_expected = self.state in (
            State.left,
            State.left_to_center,
            State.center,
        )
        right_expected = self.state in (
            State.right,
            State.right_to_center,
            State.center,
        )
        left_expected = left_expected or self.double_line_sign == 1
        right_expected = right_expected or self.double_line_sign == 1

        if left_expected and len(self.left_line_x) != 0:
            self.leftx_mean = self._select_hough_x(
                self.left_line_x,
                self.left_fit,
                self.leftx_mean,
            )
            cv2.line(
                self.warp_img,
                (self.leftx_mean, 0),
                (self.leftx_mean, 480),
                (255, 0, 0),
                3,
            )
            self.left_detect_sign = 1

        if right_expected and len(self.right_line_x) != 0:
            self.rightx_mean = self._select_hough_x(
                self.right_line_x,
                self.right_fit,
                self.rightx_mean,
            )
            cv2.line(
                self.warp_img,
                (self.rightx_mean, 0),
                (self.rightx_mean, 480),
                (255, 0, 0),
                3,
            )
            self.right_detect_sign = 1

        # 中线状态下任意一侧成功，都允许滑窗利用另一侧的历史拟合继续恢复。
        if left_expected and right_expected:
            return self.left_detect_sign == 1 or self.right_detect_sign == 1
        if left_expected:
            return self.left_detect_sign == 1
        if right_expected:
            return self.right_detect_sign == 1
        return False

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

    # ===== 当前正式巡线控制 =====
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

    def serial_send_x(self):
        """把横向误差转换为转向包；停车等待和完赛后不发送。"""
        if (
            self.error_flag == 1
            or not self.control_target_valid
            or self.x_error is None
            or not np.isfinite(self.x_error)
            or self.task == TASK_FINISHED
        ):
            return False

        # 图像横坐标与车辆转向方向相反，先反相再按模式设置增益。
        self.x_error1 = int(self.x_error * -1.3)
        if self.followlanes_only == 1:
            self.x_error1 = int(self.x_error1 * 1.3)
        else:
            self.x_error1 = int(self.x_error1 * 1.4)

        # 左右转向机构可能不对称，分别补偿正负方向。
        if self.x_error1 < 0:
            self.x_error1 = int(self.x_error1 * 1.15)
        elif self.x_error1 > 0:
            self.x_error1 = int(self.x_error1 * 1.3)

        self.x_error1 = max(-60, min(50, self.x_error1))
        if self.x_error_last == 100:
            self.x_error_last = self.x_error1
        elif abs(self.x_error1 - self.x_error_last) > 5:
            if self.x_error1 > self.x_error_last:
                self.x_error1 = self.x_error_last + 5
            else:
                self.x_error1 = self.x_error_last - 5
        self.x_error_last = self.x_error1

        # 转向协议：[帧头0xA5][指令0x00][16位有符号值高字节][低字节]。
        debug_print_rate_limited(
            "x_error1",
            f"x_error1: {self.x_error1}",
            0.5,
        )

        debug_print(f"x_error1: {self.x_error1}")
        error_x_packdata = struct.pack(
            "!BBBB",
            0xA5,
            0x00,
            (self.x_error1 >> 8) & 0xFF,
            self.x_error1 & 0xFF,
        )
        self.ser.write(error_x_packdata)
        return True

    # ===== 识别红绿灯相关函数 =====
    def img_traffic_light_detect(self):
        """检测绿灯"""
        if self.img is None:
            return TRAFFIC_LIGHT_NONE

        try:
            traffic_roi = self.img[
                0:150,
                500:self.img.shape[1]
            ]
            traffic_hsv = cv2.cvtColor(traffic_roi, cv2.COLOR_BGR2HSV)
            green_mask = cv2.inRange(
                traffic_hsv,
                (20,200,80),
                (100,255,200),
            )
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
            green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            def max_contour_area(mask):
                contours, _ = cv2.findContours(
                    mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                return max((cv2.contourArea(contour) for contour in contours), default=0.0)
            
            green_area = max_contour_area(green_mask)
            min_area = self.bike_args.traffic_light_min_area

            debug_print(f"绿色区域面积: {green_area}, 最小面积阈值: {min_area}")
            if green_area < min_area:
                return TRAFFIC_LIGHT_NONE
            else:
                return TRAFFIC_LIGHT_GREEN
        except Exception as e:
            debug_print(f"img_traffic_light_detect异常: {e}; task={self.task}")
            return TRAFFIC_LIGHT_NONE


    def img_traffic_light_detect_time(self):
        """配合时间检测函数检测红绿灯"""
        if self.img is None:
            return TRAFFIC_LIGHT_NONE

        try:
            traffic_hsv = self.img[
                100:300,
                400:self.img.shape[1]
            ]
            traffic_hsv = cv2.cvtColor(traffic_hsv, cv2.COLOR_BGR2HSV)
            black_mask = cv2.inRange(
                traffic_hsv,
                self.bike_args.black_low,
                self.bike_args.black_upper,
            )
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_OPEN, kernel)
            black_mask = cv2.morphologyEx(black_mask, cv2.MORPH_CLOSE, kernel)
            def max_contour_area(mask):
                contours, _ = cv2.findContours(
                    mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                return max((cv2.contourArea(contour) for contour in contours), default=0.0)

            black_area = max_contour_area(black_mask)
            min_area = self.bike_args.traffic_time_black_area
            debug_print(f"黑色区域面积: {black_area}, 最小面积阈值: {min_area}")
            if len(self.traffic_black_area_list) < self.bike_args.traffic_light_confirm_frames:
                self.traffic_black_area_list.append(black_area)
                if len(self.traffic_black_area_list) == self.bike_args.traffic_light_confirm_frames:
                    mean_black = np.mean(self.traffic_black_area_list)
                    self.traffic_black_area_list.pop(0)
                    if mean_black < min_area:
                        return TRAFFIC_LIGHT_NONE
                    else:
                        return TRAFFIC_LIGHT_RED
            return TRAFFIC_LIGHT_NONE   

        except Exception as e:
            debug_print(f"img_traffic_light_detect异常: {e}; task={self.task}")
            return TRAFFIC_LIGHT_NONE

    
    def _confirm_traffic_light_housing(self, detected, trace):
        confirm_frames = max(1, int(self.bike_args.traffic_light_confirm_frames))
        history = self.traffic_black_area_list if trace is None else trace.history
        history.append(int(detected))
        if len(history) > confirm_frames:
            history.pop(0)

        success_ratio = sum(history) / len(history)
        confirmed = len(history) >= confirm_frames and success_ratio >= 1.0
        if trace is not None:
            trace.status = (
                "CONFIRMED" if confirmed else "WAITING FOR FRAMES" if detected else "NOT FOUND"
            )
        elif len(history) >= confirm_frames:
            debug_print(f"红绿灯检测: {detected}, 连续帧成功比例: {success_ratio:.2f}")
        return TRAFFIC_LIGHT_RED if confirmed else TRAFFIC_LIGHT_NONE

    def img_traffic_light_detect_timeplus(self, *, trace=None):
        """通过黑色矩形外框、三色灯及其位置关系检测红绿灯"""
        if trace is None:
            self.traffic_light_debug_detection = None
        log = debug_print if trace is None else lambda message: None
        x1, y1, x2, y2 = TRAFFIC_LIGHT_ROI
        if self.img is None:
            if trace is not None:
                trace.history.clear()
            return TRAFFIC_LIGHT_NONE

        try:
            traffic_roi = self.img[
                y1:y2,
                x1:x2
            ]

            if traffic_roi.size == 0:
                if trace is not None:
                    trace.status = "EMPTY ROI"
                    trace.history.clear()
                return TRAFFIC_LIGHT_NONE

            traffic_hsv = cv2.cvtColor(traffic_roi, cv2.COLOR_BGR2HSV)

            #提取黑色区域
            black_mask = cv2.inRange(
                traffic_hsv,
                (100, 100, 50),
                (120, 180, 120)
            )

            # 提取红、黄、绿三种颜色      
            red_mask = cv2.bitwise_or(
                cv2.inRange(traffic_hsv, (0, 90, 80), (20, 255, 255)),
                cv2.inRange(traffic_hsv, (170, 90, 80), (179, 255, 255))
            )

            yellow_mask = cv2.inRange(
                traffic_hsv, (10, 120, 130), (30, 180, 255)
            )
            green_mask = cv2.inRange(
                traffic_hsv, (90, 130, 40), (110, 255, 110)
            )
            if trace is not None:
                raw_pixels = [cv2.countNonZero(mask) for mask in (black_mask, red_mask, yellow_mask, green_mask)]

            # 先闭运算：连接黑色外壳中的小断裂
            close_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (5, 5)
            )

            black_mask = cv2.morphologyEx(
                black_mask,
                cv2.MORPH_CLOSE,
                close_kernel
            )

            # 再开运算：去除孤立噪声
            open_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (3, 3)
            )

            black_mask = cv2.morphologyEx(
                black_mask,
                cv2.MORPH_OPEN,
                open_kernel
            )
            
            color_kernel = np.ones((3, 3), dtype=np.uint8)
            color_masks = {
                "red": red_mask,
                "yellow": yellow_mask,
                "green": green_mask
            }

            for name in color_masks:
                color_masks[name] = cv2.morphologyEx(
                    color_masks[name],
                    cv2.MORPH_OPEN,
                    color_kernel
                )
            if trace is not None:
                clean_masks = (black_mask, *color_masks.values())
                trace.record("Mask pixels", " ".join(
                    f"{name}={raw}/{cv2.countNonZero(mask)}"
                    for name, raw, mask in zip("DRYG", raw_pixels, clean_masks)
                ))

            #在指定矩形范围内寻找颜色区域的中心
            def get_color_center(mask, x, y, w, h):
                region = mask[y:y+h, x:x+w]

                contours, _ = cv2.findContours(
                    region,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                # 排除零散的颜色噪声
                min_color_area = 5.0
                valid_contours = [
                    c for c in contours
                    if cv2.contourArea(c) >= min_color_area
                ]

                if not valid_contours:
                    return None

                largest = max(valid_contours, key=cv2.contourArea)
                moments = cv2.moments(largest)

                if moments["m00"] == 0:
                    return None

                cx = x + moments["m10"] / moments["m00"]
                cy = y + moments["m01"] / moments["m00"]

                return cx, cy

            #寻找符合条件的黑色矩形框
            contours, _ = cv2.findContours(
                black_mask,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE
            )

            min_black_area = 2000
            detected = False

            log(f"黑色轮廓数量: {len(contours)}")
            if trace is not None:
                trace.record("Dark contours", f"total={len(contours)}")

            for contour in contours:
                area = cv2.contourArea(contour)
                if trace is not None:
                    x, y, w, h = cv2.boundingRect(contour)
                    box = (x, y, w, h)

                if area < min_black_area:
                    if trace is not None:
                        trace.record("Shell area", f"{area:.0f} < {min_black_area}", box=box)
                    continue
                log(f"黑色轮廓面积: {area}")
                if trace is None:
                    x, y, w, h = cv2.boundingRect(contour)

                if w < 20 or h < 90 or x < 300 - x1 or y > 100 - y1:
                    if trace is not None:
                        trace.record("Shell size/position", f"w={w} h={h} y={y+y1}", box=box)
                    continue
                log(f"黑色轮廓外接矩形: x={x}, y={y}, w={w}, h={h}")
                # 筛选具有一定长宽比的矩形外框
                ratio = max(w, h) / min(w, h)
                if not (1.5 <= ratio <= 5.5):
                    if trace is not None:
                        trace.record("Shell ratio", f"{ratio:.2f} outside 1.5..5.5", box=box)
                    continue
                log(f"黑色轮廓长宽比: {ratio}")
                # 检查黑色轮廓与外接矩形的吻合程度
                rectangularity = area / (w * h)
                if rectangularity < 0.5:
                    if trace is not None:
                        trace.record("Shell fill", f"{rectangularity:.2f} < 0.5", box=box)
                    continue
                log(f"黑色轮廓矩形度: {rectangularity}")
                # 检查三种颜色是否位于同一个矩形框中
                centers = {
                    name: get_color_center(mask, x, y, w, h)
                    for name, mask in color_masks.items()
                }
                if trace is not None:
                    for name, center in centers.items():
                        if center is not None:
                            trace.dot(name, center)

                if any(center is None for center in centers.values()):
                    if trace is not None:
                        missing = ", ".join(name for name, center in centers.items() if center is None)
                        trace.record("Missing colors", missing, box=box)
                    continue

                rx, ry = centers["red"]
                yx, yy = centers["yellow"]
                gx, gy = centers["green"]

                log(f"颜色中心坐标: 红=({rx+x1:.1f}, {ry+y1:.1f}), 黄=({yx+x1:.1f}, {yy+y1:.1f}), 绿=({gx+x1:.1f}, {gy+y1:.1f})")

                # 验证红、黄、绿的排列关系                   
                order_valid = (
                    gy < yy < ry
                )

                if not order_valid:
                    if trace is not None:
                        trace.record("Color order", f"G={gy:.0f} Y={yy:.0f} R={ry:.0f}", box=box)
                    continue

                detected = True
                if trace is not None:
                    trace.record("Housing match", f"w={w} h={h}", box=box)
                else:
                    # 只记录显示数据；ROI坐标还原为原图坐标，不在检测图像上绘制。
                    self.traffic_light_debug_detection = (
                        self.img,
                        (x + x1, y + y1, w, h),
                        (
                            (rx + x1, ry + y1),
                            (yx + x1, yy + y1),
                            (gx + x1, gy + y1),
                        ),
                    )
                break

            return self._confirm_traffic_light_housing(detected, trace)

        except Exception as e:
            if trace is not None:
                trace.status = "DETECTION ERROR"
                trace.history.clear()
                trace.record("Error", type(e).__name__)
            else:
                debug_print(f"红绿灯检测异常: {e}")
            return TRAFFIC_LIGHT_NONE

    def img_traffic_light_detect_timepro(self):
     
        self.traffic_light_debug_detection = None

        # ROI：原图坐标
        y1, y2, x1, x2 = 0, 300, 450, 550

        if self.img is None:
            return TRAFFIC_LIGHT_NONE

        try:
            traffic_roi = self.img[y1:y2, x1:x2]

            if traffic_roi.size == 0:
                return TRAFFIC_LIGHT_NONE

            traffic_hsv = cv2.cvtColor(
                traffic_roi,
                cv2.COLOR_BGR2HSV
            )

            # ==========================================
            # 1. 提取红、黄、绿及深色区域
            # ==========================================

            # 黄色：适当降低饱和度下限
            yellow_mask = cv2.inRange(
                traffic_hsv,
                (4, 55, 95),
                (36, 255, 255)
            )

            # 红色：避免与黄色H区间重叠
            red_mask = cv2.bitwise_or(
                cv2.inRange(
                    traffic_hsv,
                    (0, 65, 60),
                    (7, 255, 255)
                ),
                cv2.inRange(
                    traffic_hsv,
                    (168, 65, 60),
                    (179, 255, 255)
                )
            )

            # 深色区域：仅用于后续局部外壳验证
            dark_mask = cv2.inRange(
                traffic_hsv,
                (0, 0, 0),
                (179, 210, 120)
            )

            # 绿色候选：后续只检查上方预期灯位
            green_mask = cv2.inRange(
                traffic_hsv,
                (85, 100, 25),
                (110, 255, 140)
            )

            # ==========================================
            # 2. 形态学处理
            # ==========================================

            color_kernel = np.ones(
                (3, 3),
                dtype=np.uint8
            )

            red_mask = cv2.morphologyEx(
                red_mask,
                cv2.MORPH_OPEN,
                color_kernel
            )

            yellow_mask = cv2.morphologyEx(
                yellow_mask,
                cv2.MORPH_OPEN,
                color_kernel
            )

            close_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (5, 5)
            )

            open_kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (3, 3)
            )

            # ==========================================
            # 3. 提取圆形灯位候选
            # ==========================================

            def find_lamp_blobs(mask):

                contours, _ = cv2.findContours(
                    mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                result = []

                for contour in contours:

                    area = cv2.contourArea(contour)

                    bx, by, bw, bh = cv2.boundingRect(
                        contour
                    )

                    # 排除过小、过大的颜色区域
                    if not (
                        20 <= area <= 550
                        and 8 <= bw <= 32
                        and 8 <= bh <= 32
                    ):
                        continue

                    moments = cv2.moments(contour)

                    if moments["m00"] <= 0:
                        continue

                    cx = moments["m10"] / moments["m00"]
                    cy = moments["m01"] / moments["m00"]

                    result.append((area, cx, cy))

                return sorted(result, reverse=True)

            yellow_blobs = find_lamp_blobs(
                yellow_mask
            )

            red_blobs = find_lamp_blobs(
                red_mask
            )

            # ==========================================
            # 4. 黄灯与红灯配对
            # ==========================================

            pairs = []

            for ya, yx, yy in yellow_blobs:

                for ra, rx, ry in red_blobs:

                    # 红灯应该位于黄灯下方
                    gap = ry - yy

                    # 检查纵向距离和横向对齐
                    if not (
                        20 <= gap <= 65
                    ):
                        continue

                    score = (
                        min(ya, ra)
                        - 0.5 * abs(yx - rx)
                    )

                    pairs.append((
                        score, yx, yy, rx, ry
                    ))

            # 优先验证较可信的灯位配对
            pairs.sort(reverse=True)

            debug_print(f"红黄灯配对数量: {len(pairs)}")

            detected = False

            value = traffic_hsv[:, :, 2]

            # ==========================================
            # 5. 根据灯位配对寻找局部深色外壳
            # ==========================================

            for _, yx, yy, rx, ry in pairs[:12]:

                gap = ry - yy

                cx = (yx + rx) / 2

                # 根据黄红灯位的间距估计外壳区域
                lx0 = max(
                    0,
                    int(round(cx - 0.6 * gap))
                )

                lx1 = min(
                    traffic_roi.shape[1],
                    int(round(cx + 0.6 * gap))
                )

                ly0 = max(
                    0,
                    int(round(yy - 1.55 * gap))
                )

                ly1 = min(
                    traffic_roi.shape[0],
                    int(round(ry + 0.6 * gap))
                )

                if lx1 <= lx0 or ly1 <= ly0:
                    continue

                # 只保留配对区域中的深色像素
                local_dark = np.zeros_like(
                    dark_mask
                )

                local_dark[ly0:ly1, lx0:lx1] = (
                    dark_mask[ly0:ly1, lx0:lx1]
                )

                # 先闭后开，修复局部外壳的小断裂
                local_dark = cv2.morphologyEx(
                    local_dark,
                    cv2.MORPH_CLOSE,
                    close_kernel
                )

                local_dark = cv2.morphologyEx(
                    local_dark,
                    cv2.MORPH_OPEN,
                    open_kernel
                )

                contours, _ = cv2.findContours(
                    local_dark,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE
                )

                # 优先检查面积较大的深色轮廓
                contours = sorted(
                    contours,
                    key=cv2.contourArea,
                    reverse=True
                )

                debug_print(f"深色轮廓数量: {len(contours)}")

                for contour in contours[:6]:

                    area = cv2.contourArea(contour)

                    if area < 2000:
                        continue

                    x, y, w, h = cv2.boundingRect(
                        contour
                    )

                    # 保留原来的外壳尺寸要求
                    if (
                        w < 20
                        or h < 90
                        or y + y1 > 100
                    ):
                        continue

                    ratio = max(w, h) / min(w, h)

                    rectangularity = area / (w * h)

                    if not (
                        1.5 <= ratio <= 5.5
                        and rectangularity >= 0.5
                    ):
                        continue

                    # 红、黄灯中心必须位于候选外壳内
                    if not (
                        x <= yx <= x + w
                        and x <= rx <= x + w
                        and y <= yy <= y + h
                        and y <= ry <= y + h
                    ):
                        continue

                    debug_print("红绿灯外壳验证成功!")

                    # ==================================
                    # 7. 只在上方灯位寻找绿色候选
                    # ==================================

                    green_gate = np.zeros_like(
                        green_mask
                    )

                    # 预测绿色灯位中心
                    green_center_est = (
                        int(round(cx)),
                        int(round(yy - gap))
                    )

                    # 在预测中心周围划定圆形搜索区域
                    cv2.circle(
                        green_gate,
                        green_center_est,
                        max(4, int(round(0.42 * gap))),
                        255,
                        -1
                    )

                    green_slot = cv2.bitwise_and(
                        green_mask,
                        green_gate
                    )

                    green_slot = cv2.morphologyEx(
                        green_slot,
                        cv2.MORPH_OPEN,
                        color_kernel
                    )

                    green_contours, _ = cv2.findContours(
                        green_slot,
                        cv2.RETR_EXTERNAL,
                        cv2.CHAIN_APPROX_SIMPLE
                    )

                    if green_contours:

                        largest = max(
                            green_contours,
                            key=cv2.contourArea
                        )

                        gm = cv2.moments(largest)

                        if gm["m00"] > 0:

                            gx = gm["m10"] / gm["m00"]
                            gy = gm["m01"] / gm["m00"]

                        else:
                            gx, gy = green_center_est

                    else:
                        # 绿色候选缺失时使用几何预测中心
                        gx, gy = green_center_est

                    # ==================================
                    # 8. 检测成功，记录调试信息
                    # ==================================

                    detected = True

                    self.traffic_light_debug_detection = (
                        self.img,
                        (
                            x + x1,
                            y + y1,
                            w,
                            h
                        ),
                        (
                            (rx + x1, ry + y1),
                            (yx + x1, yy + y1),
                            (gx + x1, gy + y1)
                        )
                    )

                    debug_print(
                        f"红绿灯定位成功: "
                        f"x={x+x1}, y={y+y1}, "
                        f"w={w}, h={h}, "
                    )

                    break

                if detected:
                    break

            # ==========================================
            # 9. 保留原来的多帧确认机制
            # ==========================================

            confirm_frames = max(
                1,
                int(
                    self.bike_args.traffic_light_confirm_frames
                )
            )

            history = self.traffic_black_area_list

            history.append(1 if detected else 0)

            if len(history) > confirm_frames:
                history.pop(0)

            if len(history) < confirm_frames:
                return TRAFFIC_LIGHT_NONE

            success_ratio = (
                sum(history) / len(history)
            )

            debug_print(
                f"红绿灯检测: {detected}, "
                f"连续帧成功比例: {success_ratio:.2f}"
            )

            if success_ratio >= 1.0:
                return TRAFFIC_LIGHT_RED

            return TRAFFIC_LIGHT_NONE

        except Exception as e:

            debug_print(
                f"红绿灯检测异常: {e}"
            )

            return TRAFFIC_LIGHT_NONE

    def _preview_traffic_light_pro(self, *, trace):
        """按原 Pro 的筛选条件生成诊断，使用预览自己的帧和确认历史。"""
        x1, y1, x2, y2 = TRAFFIC_LIGHT_ROI
        if trace.frame is None:
            trace.history.clear()
            return TRAFFIC_LIGHT_NONE

        try:
            roi = trace.frame[y1:y2, x1:x2]
            if roi.size == 0:
                trace.status = "EMPTY ROI"
                trace.history.clear()
                return TRAFFIC_LIGHT_NONE

            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            yellow_mask = cv2.inRange(hsv, (8, 55, 95), (36, 255, 255))
            red_mask = cv2.bitwise_or(
                cv2.inRange(hsv, (0, 65, 60), (7, 255, 255)),
                cv2.inRange(hsv, (168, 65, 60), (179, 255, 255)),
            )
            dark_mask = cv2.inRange(hsv, (0, 0, 0), (179, 210, 120))
            green_mask = cv2.inRange(hsv, (85, 100, 25), (110, 255, 140))
            color_kernel = np.ones((3, 3), dtype=np.uint8)
            close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            raw_red = cv2.countNonZero(red_mask)
            raw_yellow = cv2.countNonZero(yellow_mask)
            red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, color_kernel)
            yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, color_kernel)
            trace.record("Mask pixels", f"R={raw_red}/{cv2.countNonZero(red_mask)} "
                         f"Y={raw_yellow}/{cv2.countNonZero(yellow_mask)}")

            def find_lamp_blobs(mask, name):
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                blobs = []
                for contour in contours:
                    area = cv2.contourArea(contour)
                    box = cv2.boundingRect(contour)
                    _, by, bw, bh = box
                    if not (20 <= area <= 550 and 8 <= bw <= 32 and 8 <= bh <= 32):
                        trace.record("Lamp size", f"{name} area={area:.0f} w={bw} h={bh}", box=box)
                        continue
                    if not (0.5 <= bw / bh <= 1.8 and 15 <= by < 170):
                        trace.record("Lamp shape/position", f"{name} w/h={bw/bh:.2f} y={by}", box=box)
                        continue
                    moments = cv2.moments(contour)
                    if moments["m00"] <= 0:
                        continue
                    cx = moments["m10"] / moments["m00"]
                    cy = moments["m01"] / moments["m00"]
                    blobs.append((area, cx, cy))
                    trace.dot(name, (cx, cy))
                trace.record(f"{name.title()} candidates", f"total={len(blobs)}")
                return sorted(blobs, reverse=True)

            yellow_blobs = find_lamp_blobs(yellow_mask, "yellow")
            red_blobs = find_lamp_blobs(red_mask, "red")
            pairs = []
            for ya, yx, yy in yellow_blobs:
                for ra, rx, ry in red_blobs:
                    gap = ry - yy
                    offset = abs(yx - rx)
                    if not (20 <= gap <= 65 and offset < min(18, 0.45 * gap)):
                        trace.record("Pair geometry", f"dy={gap:.1f} dx={offset:.1f}")
                        continue
                    area_ratio = max(ya, ra) / min(ya, ra)
                    if area_ratio > 2.5:
                        trace.record("Pair area ratio", f"{area_ratio:.2f} > 2.5")
                        continue
                    score = min(ya, ra) - 0.5 * offset
                    pairs.append((score, yx, yy, rx, ry))

            pairs.sort(reverse=True)
            trace.record("Ranked pairs", f"total={len(pairs)} limit=12")
            roi_height, roi_width = roi.shape[:2]
            value = hsv[:, :, 2]
            for _, yx, yy, rx, ry in pairs[:12]:
                gap = ry - yy
                cx = (yx + rx) / 2
                lx0 = max(0, round(cx - 0.6 * gap))
                lx1 = min(roi_width, round(cx + 0.6 * gap))
                ly0 = max(0, round(yy - 1.55 * gap))
                ly1 = min(roi_height, round(ry + 0.6 * gap))
                if lx1 <= lx0 or ly1 <= ly0:
                    continue

                if trace.pair is None:
                    trace.pair = ((yx, yy), (rx, ry))
                search_box = (lx0, ly0, lx1 - lx0, ly1 - ly0)
                trace.record("Pair search", f"dy={gap:.1f}", box=search_box)

                local_dark = np.zeros_like(dark_mask)
                local_dark[ly0:ly1, lx0:lx1] = dark_mask[ly0:ly1, lx0:lx1]
                local_dark = cv2.morphologyEx(local_dark, cv2.MORPH_CLOSE, close_kernel)
                local_dark = cv2.morphologyEx(local_dark, cv2.MORPH_OPEN, open_kernel)
                contours, _ = cv2.findContours(local_dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    trace.record("No dark contours")

                for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
                    area = cv2.contourArea(contour)
                    box = cv2.boundingRect(contour)
                    x, y, w, h = box
                    if area < 2000:
                        trace.record("Shell area", f"{area:.0f} < 2000", box=box)
                        continue
                    if w < 20 or h < 90 or y + y1 > 100:
                        trace.record("Shell size/position", f"w={w} h={h} y={y+y1}", box=box)
                        continue
                    ratio = max(w, h) / min(w, h)
                    rectangularity = area / (w * h)
                    if not (1.5 <= ratio <= 5.5 and rectangularity >= 0.5):
                        trace.record("Shell shape", f"ratio={ratio:.2f} fill={rectangularity:.2f}", box=box)
                        continue
                    if not (x <= yx <= x+w and x <= rx <= x+w and y <= yy <= y+h and y <= ry <= y+h):
                        trace.record("Lamps outside box", box=box)
                        continue

                    trim = max(2, round(w * 0.14))
                    inside = value[y:y+h, x+trim:x+w-trim]
                    left = value[y:y+h, max(0, x-15):max(0, x-4)]
                    right = value[y:y+h, min(roi_width, x+w+4):min(roi_width, x+w+15)]
                    if not (inside.size and left.size and right.size):
                        trace.record("Contrast unavailable", f"left={left.shape[1]}px right={right.shape[1]}px",
                                     box=box)
                        continue
                    contrast = (np.median(left) + np.median(right)) / 2 - np.median(inside)
                    if contrast < 40:
                        trace.record("Low contrast", f"{contrast:.1f} < 40", box=box)
                        continue

                    green_center = (round(cx), round(yy - gap))
                    green_radius = max(4, round(0.42 * gap))
                    green_gate = np.zeros_like(green_mask)
                    cv2.circle(green_gate, green_center, green_radius, 255, -1)
                    green_slot = cv2.bitwise_and(green_mask, green_gate)
                    green_slot = cv2.morphologyEx(green_slot, cv2.MORPH_OPEN, color_kernel)
                    green_contours, _ = cv2.findContours(green_slot, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    measured = None
                    if green_contours:
                        moments = cv2.moments(max(green_contours, key=cv2.contourArea))
                        if moments["m00"] > 0:
                            measured = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])

                    trace.pair = ((yx, yy), (rx, ry))
                    trace.boxes["Pair search"] = search_box
                    trace.steps["Pair search"] = trace.steps["Pair search"][0], f"dy={gap:.1f}"
                    trace.green_gate = (green_center, green_radius, measured)
                    trace.record("Housing match", f"contrast={contrast:.1f} >= 40", box=box)
                    trace.record("Green measured" if measured is not None else "Green predicted")
                    return self._confirm_traffic_light_housing(True, trace)

            return self._confirm_traffic_light_housing(False, trace)
        except Exception as e:
            trace.status = "DETECTION ERROR"
            trace.history.clear()
            trace.record("Error", type(e).__name__)
            return TRAFFIC_LIGHT_NONE

    def img_traffic_light_detect_timeplate(self):
        """通过ROI和多尺度模板匹配检测红绿灯"""

        self.traffic_light_debug_detection = None

        if self.img is None:
            return TRAFFIC_LIGHT_NONE

        try:
            # 1. ROI参数：通过修改x1调整触发位置
            y1, y2, x1, x2 = 0, 200, 425, 550

            # 2. 模板匹配阈值
            match_threshold = 0.5

            traffic_roi = self.img[y1:y2, x1:x2]

            if traffic_roi.size == 0:
                return TRAFFIC_LIGHT_NONE

            traffic_gray = cv2.cvtColor(
                traffic_roi,
                cv2.COLOR_BGR2GRAY
            )

            # 3. 首次调用时读取模板
            # 后续帧直接使用缓存
            if not hasattr(self, "_traffic_light_template_gray"):

                template_path = os.path.join(
                    os.path.dirname(os.path.abspath(__file__)),
                    "traffic_light_template.png"
                )

                template = cv2.imread(
                    template_path,
                    cv2.IMREAD_GRAYSCALE
                )

                if template is None:
                    debug_print(f"模板读取失败: {template_path}")
                    return TRAFFIC_LIGHT_NONE

                self._traffic_light_template_gray = template

            template = self._traffic_light_template_gray

            # 4. 多尺度模板匹配
            best_score = -1.0
            best_box = None
            best_scale = None

            for scale in np.arange(0.75, 1.50, 0.04):

                w = int(round(template.shape[1] * scale))
                h = int(round(template.shape[0] * scale))

                if (
                    w < 8 or h < 16
                    or w > traffic_gray.shape[1]
                    or h > traffic_gray.shape[0]
                ):
                    continue

                resized = cv2.resize(
                    template,
                    (w, h),
                    interpolation=(
                        cv2.INTER_AREA if scale < 1
                        else cv2.INTER_LINEAR
                    )
                )

                if resized.std() < 3:
                    continue

                result = cv2.matchTemplate(
                    traffic_gray,
                    resized,
                    cv2.TM_CCOEFF_NORMED
                )

                _, score, _, location = cv2.minMaxLoc(result)

                if not np.isfinite(score):
                    continue

                if score > best_score:

                    best_score = float(score)
                    best_scale = float(scale)

                    # ROI坐标还原为原图坐标
                    best_box = (
                        location[0] + x1,
                        location[1] + y1,
                        w,
                        h
                    )

            # 5. 当前帧是否匹配成功

            debug_print(f"模板匹配：score={best_score:.3f}")
            detected = (
                best_box is not None
                and best_score >= match_threshold
            )

            self.traffic_light_match_score = best_score

            if detected:

                x, y, w, h = best_box

                # 估计三个灯位中心，用于兼容原调试界面
                # 注意：不是实际颜色检测结果
                self.traffic_light_debug_detection = (
                    self.img,
                    (x, y, w, h),
                    (
                        (x + w/2, y + h*0.80),
                        (x + w/2, y + h*0.50),
                        (x + w/2, y + h*0.20),
                    )
                )

            # 6. 保留原来的多帧确认机制
            confirm_frames = max(
                1,
                int(self.bike_args.traffic_light_confirm_frames)
            )

            history = self.traffic_black_area_list
            history.append(1 if detected else 0)

            if len(history) > confirm_frames:
                del history[:-confirm_frames]

            debug_print(
                f"当前帧={detected}, "
            )

            if len(history) == confirm_frames and all(history):
                return TRAFFIC_LIGHT_RED

            return TRAFFIC_LIGHT_NONE

        except Exception as e:
            debug_print(f"红绿灯模板匹配异常: {e}")
            return TRAFFIC_LIGHT_NONE

    def traffic_light_detect_task(self):
        """确认红灯后停车，再确认绿灯并通知控制端启动。"""
        if self.task != TASK_TRAFFIC_LIGHT:
            return False

        expected_sign = (
            TRAFFIC_LIGHT_GREEN if self.waiting_for_green else TRAFFIC_LIGHT_RED
        )
        traffic_light_sign = (
            self.img_traffic_light_detect()
            if self.waiting_for_green
            else self.img_traffic_light_detect_time()
        )
        if traffic_light_sign == expected_sign:
            if traffic_light_sign == self.last_traffic_light_sign:
                self.catch_traffic_light_time += 1
            else:
                self.last_traffic_light_sign = traffic_light_sign
                self.catch_traffic_light_time = 1
        else:
            self.last_traffic_light_sign = traffic_light_sign
            self.catch_traffic_light_time = 0
        debug_print(f"交通灯识别结果: {traffic_light_sign}, 期望结果: {expected_sign}")
        debug_print(f"连续检测到相同结果的帧数: {self.catch_traffic_light_time}")
        if self.catch_traffic_light_time < self.bike_args.traffic_light_confirm_frames and expected_sign == TRAFFIC_LIGHT_RED:
            return False
        elif (self.catch_traffic_light_time >= self.bike_args.traffic_light_confirm_frames and expected_sign == TRAFFIC_LIGHT_GREEN) or (self.wait_green_time !=-1 and time.monotonic() - self.wait_green_time > 10+1):
            self.ser.write(self.bike_args.traffic_light_start_data)
            self.waiting_for_green = False
            self.task = TASK_OBSTACLE
            debug_print("连续检测到绿灯，发送启动指令")
            return True
        elif expected_sign == TRAFFIC_LIGHT_GREEN and self.catch_traffic_light_time < self.bike_args.traffic_light_confirm_frames:
            return False

        self.catch_traffic_light_time = 0
        self.last_traffic_light_sign = TRAFFIC_LIGHT_NONE
        if expected_sign == TRAFFIC_LIGHT_RED:
            self.ser.write(self.bike_args.traffic_light_stop_data)
            self.waiting_for_green = True

            self.wait_green_time = time.monotonic()

            debug_print("连续检测到红灯，发送停车指令")
        
        debug_print_rate_limited(
            "traffic-light-task",
            f"当前任务: {self.task}",
            1.0,
        )
        return True

    def traffic_light_detect_time(self):
        """因参数范围内摄像头无法看到，因此以时间为准进行该任务"""
        if self.task != TASK_TRAFFIC_LIGHT:
            return False

        if not self.waiting_for_green:
            expected_sign = TRAFFIC_LIGHT_RED
            self.last_traffic_light_sign = TRAFFIC_LIGHT_RED
            traffic_light_sign = self.img_traffic_light_detect_timeplate()
            if traffic_light_sign == expected_sign:
                if traffic_light_sign == self.last_traffic_light_sign:
                    self.catch_traffic_light_time += 1
                else:
                    self.last_traffic_light_sign = traffic_light_sign
                    self.catch_traffic_light_time = 0
            else:
                self.last_traffic_light_sign = traffic_light_sign
                self.catch_traffic_light_time = 0
        else:
            expected_sign = TRAFFIC_LIGHT_GREEN
            self.last_traffic_light_sign = TRAFFIC_LIGHT_GREEN
            traffic_light_sign = self.img_traffic_light_detect()
            if traffic_light_sign == expected_sign:
                if traffic_light_sign == self.last_traffic_light_sign:
                    self.catch_traffic_light_time += 1
                else:
                    self.last_traffic_light_sign = traffic_light_sign
                    self.catch_traffic_light_time = 0
            else:
                self.last_traffic_light_sign = traffic_light_sign
                self.catch_traffic_light_time = 0

        if self.catch_traffic_light_time < 1 and not self.waiting_for_green:
            return False
        elif (self.waiting_for_green and self.catch_traffic_light_time >= 1 ) or (self.wait_green_time != -1 and time.monotonic() - self.wait_green_time >= 10 + 1):
            self.ser.write(self.bike_args.traffic_light_start_data)
            self.waiting_for_green = False 
            self.task = TASK_OBSTACLE
            debug_print("连续检测到绿灯，发送启动指令")
            return True
        elif self.waiting_for_green:
            return False

        self.last_traffic_light_sign = TRAFFIC_LIGHT_NONE
        if expected_sign == TRAFFIC_LIGHT_RED:
            self.ser.write(self.bike_args.traffic_light_stop_data)
            self.waiting_for_green = True

            self.wait_green_time = time.monotonic()
            self.catch_traffic_light_time = 0

            debug_print("连续检测到红灯，发送停车指令")
        
        debug_print_rate_limited(
            "traffic-light-task",
            f"当前任务: {self.task}",
            1.0,
        )
        return True

    # ===== 躲避锥桶相关函数 =====
    def interpolate_value(self, start_value, end_value, initial_times, current_times):
        """按当前帧数将数值从start_value线性过渡到end_value。"""
        if initial_times <= 0:
            return int(end_value)
        current_times = max(0, min(current_times, initial_times))
        step = (end_value - start_value) / initial_times
        current_value = start_value + step * current_times
        return int(current_value)

    def interpolate_inv(self, start_value, end_value, initial_times, current_times):
        """按当前帧数将数值从end_value线性回落到start_value。"""
        if initial_times <= 0:
            return int(start_value)
        current_times = max(0, min(current_times, initial_times))
        step = (end_value - start_value) / initial_times
        current_value = end_value - step * current_times
        return int(current_value)

    def detect_block_task(self):
        """在锥桶任务中识别蓝色锥桶，并切换到另一侧车道线巡线。"""
        if self.task != TASK_OBSTACLE:
            return False

        self.block_detect_times += 1
        if (
            self.block_detect_times < 1
            or self.state != State.center
            or self.error_flag == 1
            or not self.control_target_valid
            or not self.left_fit_valid
            or not self.right_fit_valid
            or not self.lane_pair_valid
            or self.lane_width_px is None
            or self.left_point_source is None
            or self.right_point_source is None
        ):
            return False

        block_detect_leftx = self.left_point_source[0] + 14
        block_detect_rightx = self.right_point_source[0] - 100
        if block_detect_rightx <= block_detect_leftx:
            debug_print("锥桶检测区域异常，跳过本帧检测")
            return False

        try:
            if self.block_time == -1:
                detect_center = int((block_detect_leftx + block_detect_rightx) / 2)
                block_detect_image = self.img[
                    self.bike_args.block_detect_y
                    - self.bike_args.block_detect_delta_y:self.bike_args.block_detect_y,
                    int(block_detect_leftx):int(block_detect_rightx),
                ]
                block_hsv_img = cv2.cvtColor(block_detect_image, cv2.COLOR_BGR2HSV)
                blue_mask = cv2.inRange(
                    block_hsv_img,
                    self.bike_args.blue_low,
                    self.bike_args.blue_upper,
                )
                block_nonzerox = np.array(blue_mask.nonzero()[1])
                if block_nonzerox.size == 0:
                    debug_print_rate_limited(
                        "block-no-blue",
                        "锥桶检测区域无蓝色像素，跳过本帧检测",
                        2.0,
                    )
                    return False

                block_meanx = np.int32(np.mean(block_nonzerox))
                contours, _ = cv2.findContours(
                    blue_mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                block_list = []
                for item in contours:
                    x, y, width, height = cv2.boundingRect(item)
                    if height >= self.bike_args.block_h_upper and width >= 13:
                        block_list.append((x, y, width, height))
                if len(block_list) != 1:
                    debug_print_rate_limited(
                        "block-count",
                        f"锥桶检测异常: block_list={block_list}",
                        2.0,
                    )
                    return False

                # 蓝色像素均值位于ROI左半边时，车辆改为跟随右线避障；反之亦然。
                if block_detect_leftx + block_meanx < detect_center:
                    block_state = State.left
                else:
                    block_state = State.right

                if block_state != self.last_block_state:
                    self.catch_block_times = 0
                    self.last_block_state = block_state
                    return False

                self.catch_block_times += 1
                if self.catch_block_times < 2:
                    return False

                # 锥桶越靠近跑道中线，避障轨迹越贴近外侧车道线。
                if abs(block_detect_leftx + block_meanx - detect_center) < 10:
                    self.bike_args.shifted_x = 13
                else:
                    self.bike_args.shifted_x = 15

                # 先确定本阶段基础偏移，再让单侧目标从当前双线中心连续起步。
                left_control_x = np.polyval(self.left_fit, self.y1)
                right_control_x = np.polyval(self.right_fit, self.y1)
                if not np.isfinite((left_control_x, right_control_x)).all():
                    return False
                half_lane_width = int((right_control_x - left_control_x) / 2)
                self.shift_to_center_x = (
                    half_lane_width - self.bike_args.shifted_x
                )
                self.to_center_x = half_lane_width
                self.dynamic_shift_x = self.shift_to_center_x

                if self.skip_block_nums == 0:
                    self.ser.write(self.bike_args.block_avoid_data)
                    debug_print("检测到锥桶，发送减速指令")
                    self.block_time = time.monotonic()

            if self.block_time == -1 or time.monotonic() - self.block_time < 1.5:
                return False

            self.state = State.left
            debug_print(f"进入锥桶避障巡线状态: {self.state}")
            self.skip_frame_times = 0
            self.side_rest_start_flag = 0
            self.side_rest_time = 0
            self.double_line_sign = 0
            self.leftx_mean_list.clear()
            self.rightx_mean_list.clear()
            self.avoidance_state_just_entered = True
            self.catch_block_times = 0
            self.followlanes_only = 0
            self.last_block_state = State.center
            self.block_detect_times = 0
            return True
        except Exception as e:
            debug_print(
                f"detect_block_task异常: {e}; state={self.state}, "
                f"task={self.task}, error_flag={self.error_flag}, "
                f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
            )
            return False

    def img_transition_line_task(self):
        """锥桶绕行后，从单侧边线平滑过渡回双线中间。"""
        if self.task != TASK_OBSTACLE:
            return

        # 切换状态的当帧刚发送完中心轨迹，保留初始化偏移到下一帧使用。
        if self.avoidance_state_just_entered:
            self.avoidance_state_just_entered = False
            return

        # 视觉失效期间冻结过渡，避免恢复时目标轨迹已经在后台改变。
        if (
            self.state in (
                State.left,
                State.right,
                State.left_to_center,
                State.right_to_center,
            )
            and not self.control_target_valid
        ):
            return

        # 沿避障侧边线行驶，并逐步收回初始偏移。
        if self.state in (State.left, State.right) and self.side_rest_start_flag == 0:
            self.skip_frame_times += 1
            self.dynamic_shift_x = self.interpolate_inv(
                0,
                self.shift_to_center_x,
                self.initial_skip_frame_times_deviate,
                self.skip_frame_times,
            )
            right_ready = (
                self.state == State.right and
                self.skip_frame_times > self.initial_skip_frame_times_deviate - 5
            )
            left_ready = (
                self.state == State.left and
                self.skip_frame_times > self.initial_skip_frame_times_deviate - 4
            )
            if right_ready or left_ready:
                self.dynamic_shift_x = 0
                self.skip_frame_times = 0
                self.side_rest_start_flag = 1
                debug_print("避障侧边线跟随结束，进入短暂保持阶段")

        # 保持50帧后开始向中线过渡。图像y向下增大，y=370表示更近处。
        if self.side_rest_start_flag == 1:
            self.y = 370
            self.side_rest_time += 1
            if self.side_rest_time >= 50:
                self.side_rest_time = 0
                self.side_rest_start_flag = 0
                if self.state == State.left:
                    self.state = State.left_to_center
                elif self.state == State.right:
                    self.state = State.right_to_center
                debug_print(f"保持结束，开始回到中线: state={self.state}")
                self.y = 270

        if self.state in (State.left_to_center, State.right_to_center):
            self.skip_frame_times += 1
            self.y = max(160, self.y - 4)

            if self.state == State.right_to_center:
                #transition_distance = int(self.shift_to_center_x / 1.5)
                transition_distance = int(self.shift_to_center_x)
            else:
                #transition_distance = int(self.shift_to_center_x / 1.2)
                transition_distance = int(self.shift_to_center_x)
            self.dynamic_shift_x = self.interpolate_value(
                0,
                transition_distance,
                self.initial_skip_frame_times_back,
                self.skip_frame_times,
            )

            # 后半段允许双线同时参与判断，以便在已经居中时提前结束过渡。
            if self.skip_frame_times > self.initial_skip_frame_times_back / 1.5:
                self.double_line_sign = 1

            double_line_reliable = (
                self.double_line_sign == 1 and
                self.control_target_valid and
                self.left_fit_valid and
                self.right_fit_valid and
                self.lane_pair_valid
            )
            steering_centered = (
                self.x_error1 is not None and
                np.isfinite(self.x_error1) and
                abs(self.x_error1) < 20
            )
            normal_return = (
                self.skip_frame_times > self.initial_skip_frame_times_back and
                double_line_reliable and
                steering_centered
            )
            # 偏移已经封顶后，若双线持续可信但舵量始终未落入小阈值，
            # 最多再等待一个过渡周期，防止状态机永久停留在回中阶段。
            trusted_timeout = (
                self.skip_frame_times >= self.initial_skip_frame_times_back * 2 and
                double_line_reliable
            )
            if normal_return or trusted_timeout:
                self.y = 160
                self.double_line_sign = 0
                self.left_detect_sign = 0
                self.right_detect_sign = 0
                self.state = State.center
                self.dynamic_center_x = 320
                self.followlanes_only = 1
                self.dynamic_shift_x = 0
                self.avoidance_state_just_entered = False
                self.skip_block_nums += 1
                self.skip_frame_times = 0
                if trusted_timeout and not normal_return:
                    debug_print("锥桶回中达到可信超时，按有效双线恢复中间巡线")
                else:
                    debug_print("锥桶避障完成，恢复双线中间巡线")

                debug_print("避障完成加速")
                self.ser.write(self.bike_args.block_speedup_data)
             

                if self.skip_block_nums == 1:
                    self.task = TASK_SPEED_BUMP
                    debug_print(f"self.task:{self.task}")


    
    # ===== 识别减速带相关函数 =====
    @staticmethod
    def _has_horizontal_line(lines, min_horizontal_span, max_angle_deg):
        """只接受横向覆盖足够且与水平线夹角较小的Hough线段。"""
        if lines is None:
            return False
        try:
            segments = np.asarray(lines, dtype=float).reshape(-1, 4)
        except (TypeError, ValueError):
            return False

        for x1, y1, x2, y2 in segments:
            delta_x = abs(x2 - x1)
            delta_y = abs(y2 - y1)
            if delta_x < min_horizontal_span:
                continue
            angle_deg = float(np.degrees(np.arctan2(delta_y, delta_x)))
            if angle_deg <= max_angle_deg:
                return True
        return False

    def img_yellow_line_detect(self):
        """在车道底部ROI中检测减速带黄色横线。"""
        if (
            self.img is None
            or self.state != State.center
            or self.error_flag == 1
            or not self.left_fit_valid
            or not self.right_fit_valid
            or not self.lane_pair_valid
            or self.left_point_source is None
            or self.right_point_source is None
        ):
            return False

        try:
            stop_line_detect_leftx = max(0, self.left_point_source[0] - 20)
            stop_line_detect_rightx = min(
                self.img.shape[1],
                self.right_point_source[0] + 20,
            )
            if stop_line_detect_rightx <= stop_line_detect_leftx:
                return False
            stop_line_detect_image = self.img[
                self.bike_args.stop_line1_detect_y:self.img.shape[0],
                stop_line_detect_leftx:stop_line_detect_rightx,
            ]
            if stop_line_detect_image.size == 0:
                return False
            stop_line_hsv_img = cv2.cvtColor(
                stop_line_detect_image,
                cv2.COLOR_BGR2HSV,
            )
            yellow_mask = cv2.inRange(
                stop_line_hsv_img,
                self.bike_args.yellow_low,
                self.bike_args.yellow_upper,
            )

            black_mask = cv2.inRange(
                stop_line_hsv_img,
                self.bike_args.black_low,
                self.bike_args.black_upper,
            )

            yellow_lines = cv2.HoughLinesP(
                yellow_mask,
                rho=1,
                theta=np.pi / 180,
                threshold=self.bike_args.horizontal_line_hough_threshold,
                minLineLength=self.bike_args.horizontal_line_min_length,
                maxLineGap=self.bike_args.horizontal_line_max_gap,
            )

            black_lines = cv2.HoughLinesP(
                black_mask,
                rho=1,
                theta=np.pi / 180,
                threshold=self.bike_args.horizontal_line_hough_threshold,
                minLineLength=self.bike_args.horizontal_line_min_length,
                maxLineGap=self.bike_args.horizontal_line_max_gap,
            )

            yellow_found = self._has_horizontal_line(
                yellow_lines,
                self.bike_args.horizontal_line_min_span,
                self.bike_args.horizontal_line_max_angle_deg,
            )
            black_found = self._has_horizontal_line(
                black_lines,
                self.bike_args.horizontal_line_min_span,
                self.bike_args.horizontal_line_max_angle_deg,
            )

            if black_found and self.task == TASK_SPEED_BUMP:
                debug_print("检测到黑色横线，可能是减速带")
            
            if yellow_found and self.task == TASK_SPEED_BUMP:
                debug_print("检测到黄色横线，可能是减速带")
                
            return yellow_found or ((self.task == TASK_SPEED_BUMP )and black_found)
        
        except Exception as e:
            debug_print(
                f"img_yellow_line_detect异常: {e}; state={self.state}, "
                f"task={self.task}, error_flag={self.error_flag}, "
                f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
            )
        return False

    def speed_bump_detect_task(self):
        """连续确认减速带后开始非阻塞计时。"""
        if self.task != TASK_SPEED_BUMP:
            self.speed_bump_line_times = 0
            return False

        if self.img_yellow_line_detect():
            self.speed_bump_line_times += 1
        else:
            self.speed_bump_line_times = 0
            return False

        if self.speed_bump_line_times >= self.bike_args.yellow_line_confirm_frames:
            self.speed_bump_line_times = 0
            ## self.ser.write(self.bike_args.speed_bump_slowdown_data)
            debug_print("连续检测到减速带，开始通过计时")
            self.speed_bump_slowdown_start_time = time.monotonic()
            self.task = TASK_SPRINT
            self.wait_speed_bump_clear_flag = 1
            debug_print(f"self.task:{self.task}")
            return True
        return False

    def speed_bump_recovery_task(self):
        """减速保持指定时间后发送加速指令，进入终点线任务。"""
        if self.task != TASK_SPRINT:
            return False

        # 黄色目标离开ROI后清除标志，避免随后把同一个减速带当作终点线。
        if self.wait_speed_bump_clear_flag == 1 and not self.img_yellow_line_detect():
            self.wait_speed_bump_clear_flag = 0

        if self.speed_bump_slowdown_start_time is None:
            self.speed_bump_slowdown_start_time = time.monotonic()
            return False

        elapsed = time.monotonic() - self.speed_bump_slowdown_start_time
        if elapsed < self.bike_args.speed_bump_slowdown_seconds:
            return False

        self.ser.write(self.bike_args.speedup_data)
        
        debug_print(f"减速等待{self.bike_args.speed_bump_slowdown_seconds:g}秒结束，发送加速指令")
        self.speed_bump_slowdown_start_time = None
        self.task = TASK_STOP_LINE
        self.stop_wait_time = time.monotonic()
        debug_print(f"self.task:{self.task}")
        return True

    # ===== 识别停止线停车相关函数 =====
    def img_stop_line_detect(self):
        """在车道底部ROI中检测终点黄色横线。"""
        if (
            self.img is None
            or self.state != State.center
            or self.error_flag == 1
            or not self.left_fit_valid
            or not self.right_fit_valid
            or not self.lane_pair_valid
            or self.left_point_source is None
            or self.right_point_source is None
        ):
            return False

        try:
            stop_line_detect_leftx = 100
            stop_line_detect_rightx = 550
            
            stop_line_detect_image = self.img[
                self.bike_args.stop_line1_detect_y:self.img.shape[0],
                stop_line_detect_leftx:stop_line_detect_rightx,
            ]
            
            stop_line_hsv_img = cv2.cvtColor(
                stop_line_detect_image,
                cv2.COLOR_BGR2HSV,
            )
            yellow_mask = cv2.inRange(
                stop_line_hsv_img,
                self.bike_args.yellow_low_stop,
                self.bike_args.yellow_upper_stop,
            )

            #black_mask = cv2.inRange(
            #    stop_line_hsv_img,
            #    self.bike_args.black_low,
            #    self.bike_args.black_upper,
            #)

            yellow_lines = cv2.HoughLinesP(
                yellow_mask,
                rho=1,
                theta=np.pi / 180,
                threshold=self.bike_args.horizontal_stopline_hough_threshold,
                minLineLength=self.bike_args.horizontal_stopline_min_length,
                maxLineGap=self.bike_args.horizontal_stopline_max_gap,
            )

            line_count = len(yellow_lines) if yellow_lines is not None else 0
            debug_print(f"检测到的黄色线段数量：{line_count}")

            yellow_area = cv2.countNonZero(yellow_mask)
            #black_area = cv2.countNonZero(black_mask)

            roi_area = yellow_mask.shape[0] * yellow_mask.shape[1]

            yellow_ratio = yellow_area / roi_area
            #black_ratio = black_area / roi_area

            debug_print(f"黄色像素占比: {yellow_ratio}")

            yellow_found = (yellow_ratio >= self.bike_args.stop_yellow_area)
            
            yellow_found = yellow_found and self._has_horizontal_line(yellow_lines,self.bike_args.horizontal_stopline_min_span,self.bike_args.horizontal_stopline_max_angle_deg,)

            # 保存本帧检测合格的黄色水平直线
            valid_lines = []

            if yellow_lines is not None:
                segments = np.asarray(yellow_lines, dtype=float).reshape(-1, 4)
                for x1, y1, x2, y2 in segments:
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    span = abs(x2 - x1)

                    # 计算直线与水平方向的夹角
                    angle = np.degrees(
                        np.arctan2(abs(y2 - y1), span)
                    )

                    # 与 _has_horizontal_line 使用相同的筛选条件
                    if (
                        span >= self.bike_args.horizontal_stopline_min_span
                        and angle <= self.bike_args.horizontal_stopline_max_angle_deg
                    ):
                        # 将ROI局部坐标转换为原图坐标
                        offset_x = int(stop_line_detect_leftx)
                        offset_y = int(self.bike_args.stop_line1_detect_y)

                        valid_lines.append((
                            x1 + offset_x,
                            y1 + offset_y,
                            x2 + offset_x,
                            y2 + offset_y
                        ))

            # 只有检测到合格直线时，才更新保存的坐标
            # 没检测到时保留上次结果，避免粉色线闪一下就消失
            if valid_lines:
                self.stop_line_debug_segments = valid_lines
            
            #black_found = black_ratio >= self.bike_args.stop_yellow_area

            #if black_found:
            #    debug_print("检测到黑色，可能是停车线")
            
            if yellow_found:
                debug_print("检测到黄色，可能是停车线")
                
            return yellow_found
        
        except Exception as e:
            debug_print(
                f"img_yellow_line_detect异常: {e}; state={self.state}, "
                f"task={self.task}, error_flag={self.error_flag}, "
                f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
            )
        return False

    def _find_black_yellow_stop_line(self, roi):
        #检测横向黑黄（明暗）交替停止线。参数：roi: 从self.img截取的BGR图像.返回：(x1, y1, x2, y2)：ROI局部坐标 None：未检测到

        if roi is None or roi.size == 0:
            return None

        # 1. 提取HSV亮度通道
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        v = hsv[:, :, 2]

        # 沿水平方向轻微平滑，减少像素噪声
        v = cv2.GaussianBlur(
            v, (5, 1), 0
        ).astype(np.float32)

        h, w = v.shape

        min_span = int(
            self.bike_args.horizontal_stopline_min_span
        )

        if h < 25 or w < min_span:
            return None

        # 2. 参数设置（根据实际视频可调整）
        bright_margin = 28
        min_bright_width = 4
        min_bright_count = 5

        min_gap = 3
        max_gap = 55

        min_gap_contrast = 25
        min_vertical_contrast = 12

        candidates = []

        # 3. 沿水平方向逐行寻找亮暗交替结构
        for y in range(12, h - 12, 2):

            row = v[y]

            # 相对亮度阈值，适应不同光照
            threshold = min(
                245.0,
                float(np.median(row)) + bright_margin
            )

            bright = (
                row >= threshold
            ).astype(np.uint8)

            # 连接极小的亮色断裂
            kernel = np.ones((1, 3), np.uint8)

            bright = cv2.morphologyEx(
                bright[None, :],
                cv2.MORPH_CLOSE,
                kernel
            )[0]

            # 4. 找出连续亮色区间
            change = np.diff(
                np.r_[0, bright.astype(np.int8), 0]
            )

            starts = np.flatnonzero(change == 1)
            ends = np.flatnonzero(change == -1)

            blocks = [
                (int(s), int(e))
                for s, e in zip(starts, ends)
                if e - s >= min_bright_width
            ]

            if len(blocks) < min_bright_count:
                continue

            # 5. 检查相邻亮块之间是否存在暗色间隙
            groups = []
            group = [blocks[0]]

            for block in blocks[1:]:

                prev = group[-1]

                g0 = prev[1]
                g1 = block[0]

                gap_len = g1 - g0

                is_dark_gap = False

                if min_gap <= gap_len <= max_gap:

                    # 间隙平均亮度
                    gap_v = float(
                        row[g0:g1].mean()
                    )

                    # 两侧亮块平均亮度的较小值
                    light_v = min(
                        float(row[prev[0]:prev[1]].mean()),
                        float(row[block[0]:block[1]].mean())
                    )

                    is_dark_gap = (
                        light_v - gap_v >= min_gap_contrast
                    )

                if is_dark_gap:
                    group.append(block)

                else:
                    groups.append(group)
                    group = [block]

            groups.append(group)

            # 6. 验证整体横向结构
            for group in groups:

                if len(group) < min_bright_count:
                    continue

                x1 = group[0][0]
                x2 = group[-1][1]

                span = x2 - x1

                if span < min_span:
                    continue

                # 亮色占比不能过高或过低
                bright_ratio = float(
                    bright[x1:x2].mean()
                )

                if not (0.22 <= bright_ratio <= 0.78):
                    continue

                # 检查明暗交替间距是否相对规律
                periods = np.diff([
                    s for s, _ in group
                ]).astype(float)

                if periods.mean() <= 0:
                    continue

                if (
                    periods.std() / periods.mean()
                    > 0.60
                ):
                    continue

                # 7. 检查横向条纹与上下路面的亮度差
                background = 0.5 * (
                    float(v[y - 12, x1:x2].mean())
                    + float(v[y + 12, x1:x2].mean())
                )

                vertical_contrast = (
                    float(row[x1:x2].mean())
                    - background
                )

                if vertical_contrast < min_vertical_contrast:
                    continue

                # 评分：优先选择跨度大、条纹数量多的候选
                score = (
                    span
                    + 10 * len(group)
                    + 2 * vertical_contrast
                )

                candidates.append(
                    (score, x1, y, x2)
                )

        # 8. 多行验证，避免单行噪声误判
        candidates.sort(reverse=True)

        for score, x1, y, x2 in candidates:

            support = 0

            for _, a, yy, b in candidates:

                if abs(yy - y) > 4:
                    continue

                overlap = max(
                    0,
                    min(x2, b) - max(x1, a)
                )

                if overlap >= 0.55 * min(
                    x2 - x1,
                    b - a
                ):
                    support += 1

            # 至少3个邻近采样行检测到同一条横线
            if support >= 3:
                return (
                    int(x1),
                    int(y),
                    int(x2),
                    int(y)
                )

        return None

    def img_stop_line_detect_plus(self):
        """检测车道底部黑黄交替停止线。"""

        if (
            self.img is None
            or self.state != State.center
            or self.error_flag == 1
            or not self.left_fit_valid
            or not self.right_fit_valid
            or not self.lane_pair_valid
            or self.left_point_source is None
            or self.right_point_source is None
        ):
            return False

        try:
            # 1. ROI范围保持原有设置
            leftx = 100
            rightx = min(550, self.img.shape[1])

            start_y = int(
                self.bike_args.stop_line1_detect_y
            )

            if (
                start_y < 0
                or start_y >= self.img.shape[0]
                or rightx <= leftx
            ):
                return False

            roi = self.img[
                start_y:self.img.shape[0],
                leftx:rightx
            ]

            if roi.size == 0:
                return False

            # 2. 检测黑黄交替停止线
            line = self._find_black_yellow_stop_line(roi)

            if line is None:
                return False

            # 3. ROI坐标转换为原图坐标
            x1, y1, x2, y2 = line

            x1 += leftx
            x2 += leftx

            y1 += start_y
            y2 += start_y

            # 4. 保存用于网页粉色直线显示
            self.stop_line_debug_segments = [
                (
                    int(x1),
                    int(y1),
                    int(x2),
                    int(y2)
                )
            ]

            debug_print_rate_limited(
                "stopline_pattern",
                f"检测到黑黄交替停止线，"
                f"坐标: ({x1},{y1}) -> ({x2},{y2})",
                interval=0.5
            )

            return True

        except Exception as e:
            debug_print(
                f"img_stop_line_detect异常: {e}; "
                f"state={self.state}, "
                f"task={self.task}, "
                f"error_flag={self.error_flag}, "
                f"leftx_mean={self.leftx_mean}, "
                f"rightx_mean={self.rightx_mean}"
            )

            return False
    
    def stop_line_detect_task(self):
        """把减速带之后遇到的下一处黄色横线识别为终点并停车。"""
        if self.task != TASK_STOP_LINE:
            self.stop_line_times = 0
            return False
        if time.monotonic() - self.stop_wait_time < 13:
            return False
        # 必须先观察到减速带离开检测ROI，再允许同一套黄色目标检测器识别终点线。
        if self.wait_speed_bump_clear_flag == 1:
            if not self.img_stop_line_detect():
                self.wait_speed_bump_clear_flag = 0
            self.stop_line_times = 0
            return False

        if self.detect_stop_line_flag == 0:
            if self.img_stop_line_detect():
                self.stop_line_times += 1
            else:
                self.stop_line_times = 0

            if self.stop_line_times >= self.bike_args.yellow_line_confirm_frames:
                self.stop_line_times = 0
                self.detect_stop_line_flag = 1
                self.detect_stop_line_current_time = time.monotonic()
                debug_print("连续检测到终点停车线，预备停车")

            
        if self.detect_stop_line_flag == 1 and time.monotonic() - self.detect_stop_line_current_time >= self.detect_stop_line_time:
            self.ser.write(self.bike_args.stop_line)
            debug_print("已停车！！！")
            # 进入完赛状态，防止后续帧重复发送停车和转向指令。
            self.task = TASK_FINISHED
            debug_print(f"当前任务: {self.task}")
            return True
        return False

    # ===== 调试相关函数 =====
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

        # 标注当前检测帧；停车等待期间保留结果，避免低帧率调试流漏掉确认帧。
        traffic_detection = getattr(self, "traffic_light_debug_detection", None)
        if (
            self.img is not None
            and traffic_detection is not None
            and (
                traffic_detection[0] is self.img
                or (self.task == TASK_TRAFFIC_LIGHT and self.waiting_for_green)
            )
        ):
            detection_frame, (x, y, w, h), centers = traffic_detection
            scale_x = image_width / detection_frame.shape[1]
            scale_y = image_height / detection_frame.shape[0]

            def traffic_debug_point(px, py):
                return int(round(px * scale_x)), int(round(py * scale_y))

            cv2.rectangle(
                img_debug,
                traffic_debug_point(x, y),
                traffic_debug_point(x + w - 1, y + h - 1),
                (255, 0, 0),
                2,
            )
            for center, color in zip(
                centers, ((0, 0, 255), (0, 255, 255), (0, 255, 0))
            ):
                cv2.circle(img_debug, traffic_debug_point(*center), 5, color, -1)

        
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

    def build_debug_frame(self):
        """在图像副本上生成三栏调试画面，不污染正式视觉数据。"""
        return np.hstack(self.build_debug_views())

    def _build_traffic_light_preview(self, name, trace):
        width, height = self.img_size
        source = trace.frame
        has_image = source is not None and source.size > 0
        if has_image:
            frame = cv2.resize(source, self.img_size)
        else:
            frame = np.zeros((height, width, 3), dtype=np.uint8)

        panel_top = height // 2 - 20
        frame[panel_top:] //= 3
        font = cv2.FONT_HERSHEY_SIMPLEX
        white = (245, 245, 245)
        cv2.putText(frame, f"{name} PREVIEW  |  {trace.status}",
                    (10, panel_top + 22), font, 0.6, white, 1, cv2.LINE_AA)
        streak = 0
        for hit in reversed(trace.history):
            if not hit:
                break
            streak += 1
        required = max(1, int(self.bike_args.traffic_light_confirm_frames))
        cv2.putText(frame, f"Consecutive matches: {streak}/{required}",
                    (10, panel_top + 43), font, 0.48, white, 1, cv2.LINE_AA)

        step_numbers = {}
        column_width = width if len(trace.steps) <= 9 else width // 2
        for index, (step, (count, detail)) in enumerate(trace.steps.items()):
            step_numbers[step] = index + 1
            column, row = divmod(index, 9)
            text = f"{index+1:02d} {step}"
            if count > 1:
                text += f" x{count}"
            if detail:
                text += f"  {detail}"
            text_width = cv2.getTextSize(text, font, 0.42, 1)[0][0]
            text_scale = 0.42 * min(1, (column_width - 20) / text_width)
            cv2.putText(frame, text, (10 + column * column_width, panel_top + 64 + row * 19),
                        font, text_scale, white, 1, cv2.LINE_AA)

        if not has_image:
            return frame

        x1, y1, x2, y2 = TRAFFIC_LIGHT_ROI
        source_height, source_width = source.shape[:2]
        scale_x, scale_y = width / source_width, height / source_height

        def point(x, y):
            return round((x + x1) * scale_x), round((y + y1) * scale_y)

        if source_width > x1 and source_height > y1:
            cv2.rectangle(frame, point(0, 0),
                          point(min(x2, source_width) - x1 - 1, min(y2, source_height) - y1 - 1),
                          (185, 185, 185), 1)

        for step, (x, y, w, h) in trace.boxes.items():
            color = (0, 140, 255)
            label_x, label_y = point(x, y)
            if step == "Pair search":
                color = (255, 255, 0)
                label_x = min(width - 22, point(x + w - 1, y)[0])
            elif step == "Housing match":
                color = (255, 140, 0)
            cv2.rectangle(frame, point(x, y), point(x + w - 1, y + h - 1), color, 2)
            label = f"{step_numbers[step]:02d}"
            origin = (label_x + 3, label_y + 13)
            cv2.putText(frame, label, origin, font, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(frame, label, origin, font, 0.42, color, 1, cv2.LINE_AA)

        if trace.pair is not None:
            yellow, red = trace.pair
            cv2.line(frame, point(*yellow), point(*red), (255, 255, 0), 1, cv2.LINE_AA)
            cv2.circle(frame, point(*yellow), 4, LAMP_COLORS["yellow"], -1)
            cv2.circle(frame, point(*red), 4, LAMP_COLORS["red"], -1)

        for color, center in trace.dots:
            cv2.circle(frame, point(*center), 4, LAMP_COLORS[color], -1)

        if trace.green_gate is not None:
            center, radius, measured = trace.green_gate
            cv2.ellipse(frame, point(*center), (round(radius * scale_x), round(radius * scale_y)),
                        0, 0, 360, LAMP_COLORS["green"], 1)
            if measured is None:
                cv2.circle(frame, point(*center), 5, LAMP_COLORS["green"], 1)
            else:
                cv2.circle(frame, point(*measured), 4, LAMP_COLORS["green"], -1)
        return frame

    def get_debug_pixel(self, view, x, y):
        """读取调试视图指定坐标处的 BGR、RGB 和 OpenCV HSV。"""

        if view == 0 or view in TRAFFIC_LIGHT_DEBUG_VIEWS:
            frame = self.img
        elif view == 1:
            frame = self.warp_img
        elif view == 2:
            frame = self.edges
        else:
            return None

        if frame is None:
            return None

        height, width = frame.shape[:2]
        pixel_x, pixel_y = x, y
        if view in TRAFFIC_LIGHT_DEBUG_VIEWS:
            display_width, display_height = self.img_size
            if not (0 <= x < display_width and 0 <= y < display_height):
                return None
            pixel_x = x * width // display_width
            pixel_y = y * height // display_height

        if not (0 <= pixel_x < width and 0 <= pixel_y < height):
            return None

        # edges 是单通道灰度图
        if len(frame.shape) == 2:
            value = int(frame[pixel_y, pixel_x])
            b = value
            g = value
            r = value

        else:
            # OpenCV 图像内部排列是 BGR
            b, g, r = frame[pixel_y, pixel_x][:3]
            b = int(b)
            g = int(g)
            r = int(r)

        # 构造一个 1×1 的 BGR 图像，让 OpenCV 自己完成 HSV 转换
        bgr_pixel = np.uint8([[[b, g, r]]])

        hsv_pixel = cv2.cvtColor(
            bgr_pixel,
            cv2.COLOR_BGR2HSV
        )[0, 0]

        h = int(hsv_pixel[0])
        s = int(hsv_pixel[1])
        v = int(hsv_pixel[2])

        return {
            "x": x,
            "y": y,
            "bgr": [b, g, r],
            "rgb": [r, g, b],
            "hsv": [h, s, v],
        }

    def update_debug_stream(self):
        """编码并更新远程调试流的最新一帧。"""
        stream_server = self.debug_stream_server
        if stream_server is None:
            return False

        with self.debug_stream_lock:
            if self.debug_stream_server is not stream_server:
                return False
            active_views = tuple(
                index
                for index, viewer_count in enumerate(self.debug_stream_viewers)
                if viewer_count > 0
            )
            previous = getattr(self, "traffic_light_previews", {})

        # 每张相机帧只统计一次。传输限帧时，确认窗口仍按相机帧推进。
        previews = {}
        for view in active_views:
            if view not in TRAFFIC_LIGHT_DEBUG_VIEWS:
                continue
            trace = previous.get(view)
            if trace is None or trace.frame is not self.img:
                trace = _TrafficLightPreview(self.img, [] if trace is None else trace.history)
                _, detector = TRAFFIC_LIGHT_DEBUG_VIEWS[view]
                getattr(self, detector)(trace=trace)
            previews[view] = trace
        if previews or previous:
            with self.debug_stream_lock:
                if self.debug_stream_server is not stream_server:
                    return False
                self.traffic_light_previews = previews

        if not active_views:
            # 没有浏览器观看时不做JPEG编码，避免无意义占用控制主循环CPU。
            return True

        now = time.monotonic()
        if now - self.debug_stream_last_update < self.debug_stream_interval:
            return True

        debug_views = self.build_debug_views() if any(view < 3 for view in active_views) else ()
        encoded_frames = {}
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), 60]
        for view in active_views:
            if view in previews:
                name, _ = TRAFFIC_LIGHT_DEBUG_VIEWS[view]
                frame = self._build_traffic_light_preview(name, previews[view])
            else:
                frame = debug_views[view]
            encode_ok, encoded_frame = cv2.imencode(".jpg", frame, encode_params)
            if not encode_ok:
                return False
            encoded_frames[view] = encoded_frame.tobytes()

        with self.debug_stream_lock:
            # 停止或重启期间完成的旧编码不能重新写回新一代服务。
            if self.debug_stream_server is not stream_server:
                return False
            frames = list(self.debug_stream_frames)
            for view, frame in encoded_frames.items():
                if self.debug_stream_viewers[view] > 0:
                    frames[view] = frame
            self.debug_stream_frames = tuple(frames)
            self.debug_stream_frame_id += 1
            self.debug_stream_last_update = now
        return True

    def start_debug_stream(self, port=8000, host="127.0.0.1"):
        """启动MJPEG服务；默认仅本机，也可显式绑定热点网卡地址。"""
        with self.debug_stream_lifecycle_lock:
            return self._start_debug_stream(port, host)

    def _start_debug_stream(self, port, host):
        """在生命周期锁内创建并启动调试服务。"""
        if self.debug_stream_server is not None:
            return False

        bind_host = str(host).strip() or "127.0.0.1"
        bike = self
        debug_page_path = Path(__file__).resolve().with_name("debug_overlay.html")
        try:
            debug_page = debug_page_path.read_bytes()
        except OSError as error:
            debug_print(f"无法读取调试页面 {debug_page_path}: {error}")
            return False

        class DebugStreamHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            timeout = 5.0

            def handle(self):
                try:
                    super().handle()
                except (ConnectionAbortedError, ConnectionResetError, OSError):
                    # 浏览器刷新、切换视图或 SSH 隧道重连时属于正常断开。
                    pass

            def parse_request(self):
                # 部分 SSH 转发/代理会在请求行前混入 NUL 和制表符。
                cleaned_line = self.raw_requestline.lstrip(b"\x00\t ")
                prefix_length = len(self.raw_requestline) - len(cleaned_line)
                if (
                    0 < prefix_length <= 64
                    and cleaned_line.startswith((b"GET ", b"POST ", b"HEAD "))
                ):
                    self.raw_requestline = cleaned_line
                return super().parse_request()

            def do_GET(self):
                request_path, _, query_string = self.path.partition("?")
                if request_path == "/favicon.ico":
                    self.send_response(204)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if request_path in ("/", "/debug_overlay.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(debug_page)))
                    self.send_header("Cache-Control", "no-store")
                    self.send_header(
                        "Content-Security-Policy",
                        "default-src 'self'; img-src 'self' data:; "
                        "style-src 'unsafe-inline'; script-src 'unsafe-inline'",
                    )
                    self.end_headers()
                    self.wfile.write(debug_page)
                    return

                if request_path == "/pixel":
                    try:
                        params = parse_qs(query_string)

                        view = int(params["view"][0])
                        x = int(params["x"][0])
                        y = int(params["y"][0])

                        pixel_info = bike.get_debug_pixel(view, x, y)

                        if pixel_info is None:
                            self.send_error(404, "pixel unavailable")
                            return

                        body = json.dumps(pixel_info).encode("utf-8")

                        self.send_response(200)
                        self.send_header("Content-Type", "application/json; charset=utf-8")
                        self.send_header("Content-Length", str(len(body)))
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()

                        self.wfile.write(body)

                    except (KeyError, ValueError, IndexError):
                        self.send_error(400, "invalid pixel query")

                    return

                if request_path == "/logs":
                    try:
                        params = parse_qs(query_string)
                        after = int(params.get("after", ["0"])[0])
                    except (TypeError, ValueError):
                        self.send_error(400, "invalid log cursor")
                        return

                    with debug_logs_lock:
                        logs = [item for item in debug_logs if item["id"] > after]
                        latest_id = debug_log_sequence

                    body = json.dumps(
                        {"items": logs, "last_id": latest_id},
                        ensure_ascii=False,
                    ).encode("utf-8")


                    self.send_response(200)

                    self.send_header(
                        "Content-Type",
                        "application/json;charset=utf-8"
                    )

                    self.send_header(
                        "Content-Length",
                        str(len(body))
                    )

                    self.send_header(
                        "Cache-Control",
                        "no-store"
                    )

                    self.end_headers()

                    self.wfile.write(body)

                    return

                if request_path == "/telemetry":
                    state_name = (
                        bike.state.name
                        if isinstance(bike.state, State)
                        else str(bike.state)
                    )
                    with bike.debug_stream_lock:
                        stream_frame_id = bike.debug_stream_frame_id
                        stream_last_update = bike.debug_stream_last_update
                    stream_frame_age_ms = (
                        max(0, int((time.monotonic() - stream_last_update) * 1000))
                        if stream_last_update > 0
                        else None
                    )

                    def finite_number(value):
                        if value is None or not np.isfinite(value):
                            return None
                        return float(value)

                    body = json.dumps(
                        {
                            "x_error1": bike.x_error1,
                            "x_error": finite_number(bike.x_error),
                            "x_mean1": finite_number(bike.x_mean1),
                            "control_target_valid": bike.control_target_valid,
                            "left_fit_valid": bike.left_fit_valid,
                            "right_fit_valid": bike.right_fit_valid,
                            "lane_pair_valid": bike.lane_pair_valid,
                            "lane_width_px": finite_number(bike.lane_width_px),
                            "left_fit_residual": finite_number(
                                bike.left_fit_residual
                            ),
                            "right_fit_residual": finite_number(
                                bike.right_fit_residual
                            ),
                            "left_fit_y_range": bike.left_fit_y_range,
                            "right_fit_y_range": bike.right_fit_y_range,
                            "task": bike.task,
                            "state": state_name,
                            "perspective_api": 1,
                            "stream_frame_id": stream_frame_id,
                            "stream_frame_age_ms": stream_frame_age_ms,
                        },
                        ensure_ascii=False,
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if request_path != "/stream.mjpg":
                    self.send_error(404)
                    return

                try:
                    params = parse_qs(query_string)
                    view = int(params.get("view", ["0"])[0])
                    if not 0 <= view < DEBUG_VIEW_COUNT:
                        raise ValueError
                except (TypeError, ValueError):
                    self.send_error(400, "invalid stream view")
                    return

                registered_viewer = False
                with bike.debug_stream_lock:
                    # stop/restart 后到达的旧请求不能污染新服务的观看计数。
                    if bike.debug_stream_server is not self.server:
                        self.close_connection = True
                        return
                    if view in TRAFFIC_LIGHT_DEBUG_VIEWS and bike.debug_stream_viewers[view] == 0:
                        frames = list(bike.debug_stream_frames)
                        frames[view] = None
                        bike.debug_stream_frames = tuple(frames)
                    bike.debug_stream_viewers[view] += 1
                    registered_viewer = True
                try:
                    # 弱热点半开连接必须有有限写等待；缓存帧心跳会触发失效检测。
                    self.connection.settimeout(5.0)
                    self.connection.setsockopt(
                        socket.SOL_SOCKET,
                        socket.SO_KEEPALIVE,
                        1,
                    )
                    self.close_connection = True
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header(
                        "Content-Type",
                        "multipart/x-mixed-replace; boundary=frame",
                    )
                    self.end_headers()
                    last_frame_id = -1
                    last_send_time = 0.0
                    while bike.debug_stream_server is self.server:
                        with bike.debug_stream_lock:
                            frame_id = bike.debug_stream_frame_id
                            frame = bike.debug_stream_frames[view]
                        now = time.monotonic()
                        if frame is None:
                            time.sleep(0.05)
                            continue
                        if (
                            frame_id == last_frame_id
                            and now - last_send_time < 2.0
                        ):
                            time.sleep(0.05)
                            continue
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        content_length = (
                            f"Content-Length: {len(frame)}\r\n\r\n"
                        ).encode("ascii")
                        self.wfile.write(content_length)
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        last_frame_id = frame_id
                        last_send_time = time.monotonic()
                except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
                    pass
                finally:
                    with bike.debug_stream_lock:
                        if (
                            registered_viewer
                            and bike.debug_stream_server is self.server
                        ):
                            bike.debug_stream_viewers[view] = max(
                                0,
                                bike.debug_stream_viewers[view] - 1,
                            )

            def do_POST(self):
                request_path, _, _ = self.path.partition("?")
                if request_path not in ("/set_perspective", "/set_perspective/"):
                    body = json.dumps(
                        {"error": "unknown debug POST endpoint"},
                        ensure_ascii=False,
                    ).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                    if content_length <= 0 or content_length > 4096:
                        raise ValueError("请求内容长度无效")
                    payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
                    result = bike.set_perspective(payload.get("points"))
                    body = json.dumps(result, ensure_ascii=False).encode("utf-8")
                    self.send_response(200)
                except (AttributeError, TypeError, ValueError, json.JSONDecodeError) as error:
                    body = json.dumps(
                        {"error": str(error)},
                        ensure_ascii=False,
                    ).encode("utf-8")
                    self.send_response(400)
                except Exception as error:
                    debug_print(f"保存透视矩阵失败: {error}")
                    body = json.dumps(
                        {"error": "保存透视矩阵失败"},
                        ensure_ascii=False,
                    ).encode("utf-8")
                    self.send_response(500)

                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                return

        try:
            self.debug_stream_server = ThreadingHTTPServer(
                (bind_host, port),
                DebugStreamHandler,
            )
            self.debug_stream_server.daemon_threads = True
            self.debug_stream_thread = threading.Thread(
                target=self.debug_stream_server.serve_forever,
                name="bike-debug-stream",
                daemon=True,
            )
            self.debug_stream_thread.start()
            actual_port = self.debug_stream_server.server_address[1]
            debug_print(
                f"远程视觉调试已启动: http://{bind_host}:{actual_port}"
            )
            return True
        except Exception as e:
            self.debug_stream_server = None
            self.debug_stream_thread = None
            debug_print(f"start_debug_stream异常: {e}")
            return False

    def stop_debug_stream(self):
        """停止远程调试服务并清空缓存帧。"""
        with self.debug_stream_lifecycle_lock:
            return self._stop_debug_stream()

    def _stop_debug_stream(self):
        """在生命周期锁内停止调试服务。"""
        if self.debug_stream_server is None:
            return False
        server = self.debug_stream_server
        thread = self.debug_stream_thread
        self.debug_stream_server = None
        self.debug_stream_thread = None
        server.shutdown()
        server.server_close()
        if thread is not None:
            thread.join(timeout=1)
        with self.debug_stream_lock:
            self.debug_stream_frames = (None,) * DEBUG_VIEW_COUNT
            self.debug_stream_viewers = [0] * DEBUG_VIEW_COUNT
            self.traffic_light_previews = {}
        debug_print("远程视觉调试已关闭")
        return True

    @staticmethod
    def order_perspective_points(points):
        """把任意点击顺序的四点整理为左上、右上、左下、右下。"""
        source = np.asarray(points, dtype=np.float32)
        if source.shape != (4, 2) or not np.isfinite(source).all():
            raise ValueError("points 必须是 4 个有效的 [x, y] 坐标")
        if (
            np.any(source[:, 0] < 0)
            or np.any(source[:, 0] >= 640)
            or np.any(source[:, 1] < 0)
            or np.any(source[:, 1] >= 480)
        ):
            raise ValueError("透视点必须位于 640x480 相机画面内")

        distances = np.linalg.norm(source[:, None, :] - source[None, :, :], axis=2)
        distances += np.eye(4, dtype=np.float32) * 10000
        if float(np.min(distances)) < 5:
            raise ValueError("透视点过近或重复")

        by_y = source[np.argsort(source[:, 1])]
        top = by_y[:2][np.argsort(by_y[:2, 0])]
        bottom = by_y[2:][np.argsort(by_y[2:, 0])]
        ordered = np.vstack((top, bottom)).astype(np.float32)

        polygon = ordered[[0, 1, 3, 2]]
        polygon_next = np.roll(polygon, -1, axis=0)
        area = 0.5 * abs(
            float(np.sum(polygon[:, 0] * polygon_next[:, 1]))
            - float(np.sum(polygon[:, 1] * polygon_next[:, 0]))
        )
        if area < 1000 or float(np.mean(bottom[:, 1]) - np.mean(top[:, 1])) < 20:
            raise ValueError("四点范围过小或上下边界不清晰")
        return ordered

    def set_perspective(self, points):
        """校验并保存矩阵，交由主循环在下一帧边界安全切换。"""
        source = self.order_perspective_points(points)
        destination = np.float32(
            [
                [220, 250],
                [420, 250],
                [220, 479],
                [420, 479],
            ]
        )
        matrix = cv2.getPerspectiveTransform(source, destination)
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("无法由当前四点生成有效透视矩阵")

        matrix_inverse = np.linalg.inv(matrix)
        matrix_path = Path(__file__).resolve().with_name("perspective_M.npy")
        temporary_path = matrix_path.with_suffix(".tmp.npy")
        # 同一临时文件和待切换槽位均受锁保护，避免并发POST互相覆盖。
        with self.perspective_lock:
            np.save(temporary_path, matrix)
            os.replace(temporary_path, matrix_path)
            self.pending_perspective = (matrix, matrix_inverse)

        ordered_points = source.astype(int).tolist()
        debug_print(f"透视矩阵已保存，将在下一帧生效，原图四点: {ordered_points}")
        return {
            "points": ordered_points,
            "destination": destination.astype(int).tolist(),
        }

    def save_debug_frame(self, file_path):
        """把当前三栏调试画面保存到指定路径。"""
        debug_frame = self.build_debug_frame()
        return cv2.imwrite(file_path, debug_frame)

    # ===== 历史比赛规则相关函数（正式主流程不调用） =====
    # 本方法中的task数字属于旧赛制，与当前TASK_*编号不兼容。
    def get_to_another_road_task(self):
        """旧赛制Task 2～4：渐变偏移到另一车道，再回到双线中间。"""
        if self.task not in (2, 3, 4):
            return

        if self.state in (State.left, State.right):
            self.skip_frame_times += 1
            self.dynamic_shift_x = self.interpolate_inv(
                0,
                self.shift_to_center_x,
                45,
                self.skip_frame_times,
            )

        if self.state not in (State.left_to_center, State.right_to_center):
            return

        self.skip_frame_times += 1
        self.dynamic_shift_x = self.interpolate_value(
            0,
            int(self.shift_to_center_x / 1.1),
            45,
            self.skip_frame_times,
        )
        right_ready = (
            self.state == State.right_to_center
            and self.skip_frame_times > 65
            and abs(self.x_error1) < 15
        )
        left_ready = (
            self.state == State.left_to_center
            and self.skip_frame_times > 75
            and abs(self.x_error1) < 15
        )
        if not (right_ready or left_ready):
            return

        self.state = State.center
        self.followlanes_only = 1
        self.dynamic_shift_x = 0
        self.skip_frame_times = 0
        debug_print("旧赛制变道完成，恢复双线中间巡线")
        if self.task == 4:
            self.task = 5
            debug_print(f"旧赛制任务: {self.task}")

    # ===== 旧赛制保留：箭头、变道和斑马线（正式主流程不调用） =====
    def arrow_detect_task(self):
        """旧赛制Task 2：分别计算左右箭头模板的匹配结果。"""
        if self.task != 2 or self.state != State.center or self.change_index != 0:
            return
        if self.img_left_small is None or self.img_right_small is None:
            return

        arrow_detect_img = self.warp_img[
            self.arrow_detect_upy:self.arrow_detect_downy,
            int(self.leftx_mean + self.arrow_detect_deltax):int(
                self.rightx_mean - self.arrow_detect_deltax
            ),
        ]
        if (
            arrow_detect_img.size == 0
            or arrow_detect_img.shape[0] < self.img_left_small.shape[0]
            or arrow_detect_img.shape[1] < self.img_left_small.shape[1]
        ):
            return

        # TM_SQDIFF_NORMED的最小值越小，模板匹配程度越高。
        results_left = cv2.matchTemplate(
            arrow_detect_img,
            self.img_left_small,
            cv2.TM_SQDIFF_NORMED,
        )
        cv2.minMaxLoc(results_left)
        results_right = cv2.matchTemplate(
            arrow_detect_img,
            self.img_right_small,
            cv2.TM_SQDIFF_NORMED,
        )
        cv2.minMaxLoc(results_right)

    def change_road_detect_task(self):
        """旧赛制：连续确认箭头方向并管理跨车道状态。"""
        if self.task == 2 and self.state == State.center and self.change_index == 0:
            if self.img_left_small is None or self.img_right_small is None:
                return

            arrow_detect_img = self.warp_img[
                self.arrow_detect_upy:self.arrow_detect_downy,
                int(self.leftx_mean + self.arrow_detect_deltax):int(
                    self.rightx_mean - self.arrow_detect_deltax
                ),
            ]
            if (
                arrow_detect_img.size == 0
                or arrow_detect_img.shape[0] < self.img_left_small.shape[0]
                or arrow_detect_img.shape[1] < self.img_left_small.shape[1]
            ):
                return

            results_left = cv2.matchTemplate(
                arrow_detect_img,
                self.img_left_small,
                cv2.TM_SQDIFF_NORMED,
            )
            min_value_left, _, _, _ = cv2.minMaxLoc(results_left)
            results_right = cv2.matchTemplate(
                arrow_detect_img,
                self.img_right_small,
                cv2.TM_SQDIFF_NORMED,
            )
            min_value_right, _, _, _ = cv2.minMaxLoc(results_right)
            debug_print(
                f"箭头模板差异: left={min_value_left}, "
                f"right={min_value_right}"
            )

            if min_value_left <= 0.5 or min_value_right <= 0.5:
                # 1表示向右变道，2表示向左变道。
                if min_value_left < min_value_right:
                    self.change_road_direction = 2
                else:
                    self.change_road_direction = 1

                # 同一方向连续出现两帧才确认，减少单帧误识别。
                if self.last_change_road_direction == self.change_road_direction:
                    self.catch_arrow_time += 1
                    if self.catch_arrow_time >= 2:
                        self.catch_arrow_time = 0
                        self.change_index = 1
                        debug_print(f"旧赛制变道方向: {self.change_road_direction}")
                else:
                    self.last_change_road_direction = self.change_road_direction
                    self.catch_arrow_time = 0

        # 等待下位机确认上一动作结束，再启动变道。
        if self.task == 2 and self.wait_back_center_flag == 1:
            if self.get_back_center_flag() == 1:
                self.arrow_wait = 1
                self.wait_back_center_flag = 0

        if self.task == 2 and self.arrow_wait > 0:
            self.arrow_wait += 1
            if self.arrow_wait >= 6:
                self.arrow_wait = 0
                if self.last_change_road_direction == 1:
                    self.state = State.right
                elif self.last_change_road_direction == 2:
                    self.state = State.left
                self.task = 3
                self.shift_to_center_x = (
                    int((self.rightx_mean - self.leftx_mean) / 2)
                    - self.bike_args.shifted_x
                )
                self.to_center_x = self.shift_to_center_x + self.bike_args.shifted_x
                debug_print(f"旧赛制开始变道: state={self.state}, task={self.task}")

        if self.task == 3:
            if self.skip_frame_times >= (60 / 1.1):
                self.task = 4
                self.skip_frame_times = 0
                self.bike_args.shifted_x = -20
                if self.state == State.right:
                    self.state = State.left_to_center
                    self.dynamic_center_x = self.rightx_mean + self.to_center_x - 20
                elif self.state == State.left:
                    self.state = State.right_to_center
                    self.dynamic_center_x = self.leftx_mean - self.to_center_x + 20
                debug_print(f"旧赛制准备回中: state={self.state}, task={self.task}")

        if self.task == 7 and self.state in (State.right, State.left):
            if abs(self.x_error) <= self.near_dis:
                if self.state == State.right:
                    self.state = State.right_to_center
                elif self.state == State.left:
                    self.state = State.left_to_center
                # 放大偏移量，加快旧赛制的回中过程。
                self.shift_to_center_x = int(self.shift_to_center_x * 1.8)
                debug_print(f"旧赛制触发回中: state={self.state}")

    def crosswalk_detect_task(self):
        """旧赛制Task 1：用白色条纹的底部对齐或面积占比识别斑马线。"""
        if self.task != 1 or self.state != State.center:
            return False

        try:
            detect_left = self.leftx_mean + self.crossroad_detect_deltax + 5
            detect_right = self.rightx_mean - self.crossroad_detect_deltax + 5
            if detect_right <= detect_left:
                return False

            crosswalk_detect_img = self.warp_img[
                self.crossroad_detect_upy:self.crossroad_detect_downy,
                detect_left:detect_right,
            ]
            if crosswalk_detect_img.size == 0:
                return False

            crosswalk_gray = cv2.cvtColor(
                crosswalk_detect_img,
                cv2.COLOR_BGR2GRAY,
            )
            _, crosswalk_thresh = cv2.threshold(
                crosswalk_gray,
                200,
                255,
                cv2.THRESH_BINARY,
            )
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            crosswalk_thresh = cv2.morphologyEx(
                crosswalk_thresh,
                cv2.MORPH_OPEN,
                kernel,
            )
            contours, _ = cv2.findContours(
                crosswalk_thresh,
                cv2.RETR_EXTERNAL,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            road_sign = 0
            if self.crossroad_method == 1 and len(contours) >= 5:
                bottom_coordinates = []
                for contour in contours:
                    _, y, _, height = cv2.boundingRect(contour)
                    bottom_coordinates.append(y + height)
                bottom_mean = np.mean(bottom_coordinates)
                aligned_bars = sum(
                    abs(bottom - bottom_mean) <= self.crossroad_detect_deltay
                    for bottom in bottom_coordinates
                )
                road_sign = int(aligned_bars >= 5)
            elif self.crossroad_method == 2:
                bar_areas = []
                for contour in contours:
                    _, _, width, height = cv2.boundingRect(contour)
                    bar_areas.append(width * height)
                total_area = np.sum(np.array(bar_areas))
                roi_area = (
                    self.crossroad_detect_downy - self.crossroad_detect_upy
                ) * (detect_right - detect_left)
                area_ratio = total_area / roi_area
                debug_print(f"旧赛制斑马线面积占比: {area_ratio}")
                road_sign = int(area_ratio >= self.road_detect_ratio)

            if road_sign == self.last_crossroad_sign and road_sign == 1:
                self.catch_crossroad_time += 1
                if self.catch_crossroad_time >= 2:
                    self.ser.write(self.bike_args.crosswalk_data)
                    
                    self.wait_back_center_flag = 1
                    self.catch_crossroad_time = 0
                    self.last_crossroad_sign = 0
                    self.crossroad_mission_complete = 1
                    self.task = 2
                    debug_print("旧赛制斑马线确认完成")
                    return True
            else:
                self.last_crossroad_sign = road_sign
                self.catch_crossroad_time = 0
        except Exception as e:
            debug_print(
                f"crosswalk_detect_task异常: {e}; state={self.state}, "
                f"task={self.task}, error_flag={self.error_flag}, "
                f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
            )
        return False

    # ===== 旧赛制保留：下位机回中确认（正式主流程不调用） =====
    def get_back_center_flag(self):
        """旧赛制：读取5字节状态包，判断下位机是否已完成回中。"""
        if self.ser.in_waiting < 5:
            return 0

        whether_done_data = self.ser.read(5)
        if len(whether_done_data) != 5:
            debug_print(
                "get_back_center_flag串口短读: "
                f"expected=5, actual={len(whether_done_data)}"
            )
            return 0

        # 状态包格式：[帧头][指令][数据1][数据2][校验]。
        whether_done_data = struct.unpack(">5B", whether_done_data)
        self.ser.flushInput()
        command = whether_done_data[1]
        if command == 1 and self.task == 0:
            return 1
        if command == 4 and self.task == 2:
            return 1
        return 0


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
