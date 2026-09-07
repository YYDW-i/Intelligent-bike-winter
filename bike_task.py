import base64
import math
import struct
import threading
import time
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import serial
from sklearn.cluster import KMeans


cap = cv2.VideoCapture(0)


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


class Bike_args:
    """集中保存需要现场标定的视觉参数和下位机通信数据包。"""

    def __init__(self):
        # 颜色阈值（OpenCV HSV）
        self.blue_low = np.array([65, 66, 60])
        self.blue_upper = np.array([125, 254, 255])
        self.yellow_low = np.array([23, 0, 144])
        self.yellow_upper = np.array([180, 255, 255])
        self.red_low1 = np.array([0, 43, 46])
        self.red_up1 = np.array([10, 255, 255])
        self.red_low2 = np.array([125, 43, 46])
        self.red_up2 = np.array([180, 255, 255])
        self.green_low = np.array([35, 43, 46])
        self.green_upper = np.array([90, 255, 255])

        # 红绿灯检测；以下数值均为待实车标定的初值
        self.traffic_light_min_area = 100
        self.traffic_light_confirm_frames = 2

        # 巡线参数
        self.find_current_x_delta_x = 160  # 动态中心左右两侧的粗搜索半宽
        self.shifted_x = 17  # 跟随单侧边线时的基础横向偏移

        # 锥桶检测参数
        self.block_detect_y = 180
        self.block_detect_delta_y = 80  # ROI纵向范围为[100, 180)
        self.block_h_upper = 20  # 锥桶轮廓最小高度

        # 减速带和终点线共用的黄色横线检测参数
        self.stop_line1_detect_y = 400

        # 下位机数据包；复用关系必须在联调时与控制端确认
        self.block_avoid_data = struct.pack("!BB", 0xA5, 0x01)
        self.stop_line = struct.pack("!BB", 0xA5, 0x02)
        self.speedup_data = struct.pack("!BB", 0xA5, 0x04)
        self.crosswalk_data = struct.pack("!BB", 0xA5, 0x05)  # 仅供旧斑马线代码使用
        self.traffic_light_stop_data = self.stop_line
        self.traffic_light_start_data = self.speedup_data
        self.speed_bump_slowdown_data = self.block_avoid_data
        self.speed_bump_slowdown_seconds = 10.0

        self.change_road_difx = 20  # 仅供旧变道代码使用


class Bike_class:
    """完成逐帧巡线、赛道事件识别和串口控制。"""

    def __init__(self):
        # 参数、透视矩阵与硬件接口
        self.bike_args = Bike_args()
        self.kmeans = KMeans(n_clusters=2)
        self.M = None
        self.M_inverse = None
        self.M_inverse_list = None
        self.get_warp_M()
        self.ser = serial.Serial("/dev/ttyUSB0", 115200, timeout=0)

        # 巡线状态与拟合结果
        self.state = State.center
        self.dynamic_center_x = 250
        self.left_fit = None  # 二次拟合系数[a, b, c]，即x=a*y²+b*y+c
        self.right_fit = None
        self.skip_frame_times = 0
        self.initial_skip_frame_times_deviate = 50
        self.initial_skip_frame_times_back = 75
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

        # 红绿灯与黄色横线状态
        self.last_traffic_light_sign = TRAFFIC_LIGHT_NONE
        self.catch_traffic_light_time = 0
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
        self.debug_stream_frame = None
        self.debug_stream_lock = threading.Lock()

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
        self.img_left = cv2.imread("left.png")
        self.img_right = cv2.imread("right.png")
        self.img_left_small = cv2.resize(self.img_left, (60, 120)) if self.img_left is not None else None
        self.img_right_small = cv2.resize(self.img_right, (60, 120)) if self.img_right is not None else None
        if self.img_left_small is None or self.img_right_small is None:
            print("箭头模板图片缺失，历史箭头识别函数将保持停用")

    def get_warp_M(self):
        """计算原图到鸟瞰图的透视矩阵及其逆矩阵。"""
        objdx = 200
        objdy = 230
        imgdx = 220
        imgdy = 250
        list_pst = [[172, 330], [461, 330], [75, 475], [546, 475]]
        pts1 = np.float32(list_pst)
        pts2 = np.float32([
            [imgdx, imgdy],
            [imgdx + objdx, imgdy],
            [imgdx, imgdy + objdy],
            [imgdx + objdx, imgdy + objdy],
        ])
        self.M = cv2.getPerspectiveTransform(pts1, pts2)
        self.M_inverse = cv2.getPerspectiveTransform(pts2, pts1)
        self.M_inverse_list = self.M_inverse.flatten()

    def point_reverse_perspective(self, point):
        """把鸟瞰图中的(x, y)坐标还原到相机原图。"""
        x, y = point
        denom = self.M_inverse_list[6] * x + self.M_inverse_list[7] * y + 1
        x_transformed = (self.M_inverse_list[0] * x + self.M_inverse_list[1] * y + self.M_inverse_list[2]) / denom
        y_transformed = (self.M_inverse_list[3] * x + self.M_inverse_list[4] * y + self.M_inverse_list[5]) / denom
        return int(x_transformed), int(y_transformed)

    def interpolate_value(self, start_value, end_value, initial_times, current_times):
        """按当前帧数将数值从start_value线性过渡到end_value。"""
        step = (end_value - start_value) / initial_times
        current_value = start_value + step * current_times
        return int(current_value)

    def interpolate_inv(self, start_value, end_value, initial_times, current_times):
        """按当前帧数将数值从end_value线性回落到start_value。"""
        step = (end_value - start_value) / initial_times
        current_value = end_value - step * current_times
        return int(current_value)

    def img_preprocess(self):
        """生成用于巡线的鸟瞰图和边缘图，并屏蔽蓝色锥桶区域。"""
        if self.img is None:
            return

        # OpenCV的8位LAB通道范围为0～255；L通道乘0.9以压低亮度。
        lab_img = cv2.cvtColor(self.img, cv2.COLOR_BGR2LAB)
        lab_img[:, :, 0] = lab_img[:, :, 0] * 0.9
        self.img = cv2.cvtColor(lab_img, cv2.COLOR_LAB2BGR)
        self.img = cv2.medianBlur(self.img, 9)
        self.warp_img = cv2.warpPerspective(self.img, self.M, self.img_size)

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

        edges = cv2.Canny(self.warp_img, 50, 40, apertureSize=3)
        edges = cv2.bitwise_and(edges, edges, mask=blue_mask_white)
        edges = cv2.dilate(edges, kernel, iterations=2)

        # 只保留鸟瞰图中央x=160～480的巡线区域。
        edges_mask = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint8)
        cv2.rectangle(edges_mask, (160, 0), (480, 480), 255, thickness=cv2.FILLED)
        self.edges = cv2.bitwise_and(edges, edges, mask=edges_mask)

    def img_HoughLines(self):
        """检测近竖直直线，记录各直线在self.y处的x坐标。"""
        self.line_points_x.clear()
        lines = cv2.HoughLines(self.edges, 1, np.pi / 180, threshold=200)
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
            if (self.dynamic_center_x - self.bike_args.find_current_x_delta_x
                    < point_x < self.dynamic_center_x):
                self.left_line_x.append(point_x)
                cv2.circle(
                    self.warp_img, (point_x, self.y), 5, (255, 255, 255), -1
                )
            elif (self.dynamic_center_x < point_x <
                  self.dynamic_center_x + self.bike_args.find_current_x_delta_x):
                self.right_line_x.append(point_x)
                cv2.circle(
                    self.warp_img, (point_x, self.y), 5, (255, 255, 255), -1
                )

        left_expected = self.state in (State.left, State.left_to_center, State.center)
        right_expected = self.state in (State.right, State.right_to_center, State.center)
        left_expected = left_expected or self.double_line_sign == 1
        right_expected = right_expected or self.double_line_sign == 1

        if left_expected and len(self.left_line_x) != 0:
            self.leftx_mean = int(np.mean(self.left_line_x))
            cv2.line(self.warp_img, (self.leftx_mean, 0), (self.leftx_mean, 480), (255, 0, 0), 3)
            self.left_detect_sign = 1

        if right_expected and len(self.right_line_x) != 0:
            self.rightx_mean = int(np.mean(self.right_line_x))
            cv2.line(self.warp_img, (self.rightx_mean, 0), (self.rightx_mean, 480), (255, 0, 0), 3)
            self.right_detect_sign = 1

        # 中线状态下任意一侧成功，都允许滑窗利用另一侧的历史拟合继续恢复。
        if left_expected and right_expected:
            return self.left_detect_sign == 1 or self.right_detect_sign == 1
        if left_expected:
            return self.left_detect_sign == 1
        if right_expected:
            return self.right_detect_sign == 1
        return False
    def img_swap_windows(self):
        """用8层滑动窗口追踪车道像素，并分别更新左右二次拟合。"""
        margin = 35
        minpix = 25
        try:
            left_expected = self.state in (State.left, State.center, State.left_to_center)
            right_expected = self.state in (State.right, State.center, State.right_to_center)
            left_lane_inds = []
            right_lane_inds = []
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
                    good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                                      (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
                    left_lane_inds.append(good_left_inds)
                    if len(good_left_inds) > minpix:
                        self.leftx_mean = np.int32(np.mean(nonzerox[good_left_inds]))

                if right_expected:
                    win_xright_low = self.rightx_mean - margin
                    win_xright_high = self.rightx_mean + margin
                    good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                                       (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]
                    right_lane_inds.append(good_right_inds)
                    if len(good_right_inds) > minpix:
                        self.rightx_mean = np.int32(np.mean(nonzerox[good_right_inds]))

            # 左右两侧分别拟合。本帧某一侧没有足够点时保留上一帧拟合，
            # 避免单侧阴影或遮挡把另一侧的有效结果一并丢弃。
            if left_expected:
                left_lane_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([], dtype=np.int64)
                leftx = nonzerox[left_lane_inds]
                lefty = nonzeroy[left_lane_inds]
                if len(leftx) >= 3:
                    self.left_fit = np.polyfit(lefty, leftx, 2)
                    self.left_fit[2] = self.left_fit[2] + 5
                    _x = self.left_fit[0] * self.y ** 2 + self.left_fit[1] * self.y + self.left_fit[2]
                    self.left_point_source = self.point_reverse_perspective((_x, self.y))

            if right_expected:
                right_lane_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([], dtype=np.int64)
                rightx = nonzerox[right_lane_inds]
                righty = nonzeroy[right_lane_inds]
                if len(rightx) >= 3:
                    self.right_fit = np.polyfit(righty, rightx, 2)
                    if self.state == State.right or self.state == State.right_to_center:
                        self.right_fit[2] = self.right_fit[2] - 5
                    _x = self.right_fit[0] * self.y ** 2 + self.right_fit[1] * self.y + self.right_fit[2]
                    self.right_point_source = self.point_reverse_perspective((_x, self.y))

            if self.state == State.center:
                tracing_available = self.left_fit is not None and self.right_fit is not None
            elif left_expected:
                tracing_available = self.left_fit is not None
            elif right_expected:
                tracing_available = self.right_fit is not None
            else:
                tracing_available = False

            self.error_flag = 0 if tracing_available else 1
            if not tracing_available:
                print(f"滑动窗口无可用拟合结果: state={self.state}, task={self.task}")
            return tracing_available
        except Exception as e:
            self.error_flag = 1
            print(f"img_swap_windows异常: {e}; state={self.state}, task={self.task}, error_flag={self.error_flag}, leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}")
            return False


    def img_get_error_x(self):
        """根据当前跟线状态生成目标轨迹，并计算横向控制误差。"""
        if self.error_flag != 1:
            try:
                if self.state in (State.left, State.left_to_center):
                    shifted_left_fit = np.copy(self.left_fit)
                    shifted_left_fit[2] = shifted_left_fit[2] + self.bike_args.shifted_x + self.dynamic_shift_x
                    self.x_mean = shifted_left_fit[0] * self.y ** 2 + shifted_left_fit[1] * self.y + shifted_left_fit[2]
                    self.x_mean1 = shifted_left_fit[0] * self.y1 ** 2 + shifted_left_fit[1] * self.y1 + shifted_left_fit[2]
                    bottomx = shifted_left_fit[0] * self.bottom_y ** 2 + shifted_left_fit[1] * self.bottom_y + shifted_left_fit[2]
                    self.bottom_dis = 320 - bottomx
                    print("左侧或者左线向中线过渡")
                elif self.state in (State.right, State.right_to_center):
                    shifted_right_fit = np.copy(self.right_fit)
                    shifted_right_fit[2] = shifted_right_fit[2] - self.bike_args.shifted_x - self.dynamic_shift_x
                    self.x_mean = shifted_right_fit[0] * self.y ** 2 + shifted_right_fit[1] * self.y + shifted_right_fit[2]
                    self.x_mean1 = shifted_right_fit[0] * self.y1 ** 2 + shifted_right_fit[1] * self.y1 + shifted_right_fit[2]
                    bottomx = shifted_right_fit[0] * self.bottom_y ** 2 + shifted_right_fit[1] * self.bottom_y + shifted_right_fit[2]
                    self.bottom_dis = bottomx - 320
                    print("右侧或者右线向中线过渡")
                else:
                    # 正常巡线取左右拟合曲线的中间轨迹。
                    mid_fit = (self.left_fit + self.right_fit) / 2
                    self.x_mean = mid_fit[0] * self.y ** 2 + mid_fit[1] * self.y + mid_fit[2]
                    self.x_mean1 = mid_fit[0] * self.y1 ** 2 + mid_fit[1] * self.y1 + mid_fit[2]
                    print("正常模式")

                self.catch_point_source = self.point_reverse_perspective((self.x_mean, self.y))
                # 转向控制固定使用y1高度，避免避障时动态改变y影响控制采样点。
                self.x_error = self.x_mean1 - 320
                if self.last_x_error is not None:
                    self.x_error = int(self.last_x_error * 0.3 + self.x_error * 0.7)
                self.last_x_error = self.x_error
                if self.record_flag:
                    self.error_x_save_list.append(self.x_error)
            except Exception as e:
                self.error_flag = 1
                print(f"img_get_error_x异常: {e}; state={self.state}, task={self.task}, error_flag={self.error_flag}, leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}")

    def img_transition_line_task(self):
        """锥桶绕行后，从单侧边线平滑过渡回双线中间。"""
        if self.task != TASK_OBSTACLE:
            return

        # 沿避障侧边线行驶，并逐步收回初始偏移。
        if self.state in (State.left, State.right) and self.side_rest_start_flag == 0:
            self.skip_frame_times += 1
            self.dynamic_shift_x = self.interpolate_inv(
                0,
                self.shift_to_center_x - 10,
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
                print("避障侧边线跟随结束，进入短暂保持阶段")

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
                print(f"保持结束，开始回到中线: state={self.state}")
                self.y = 270

        if self.state in (State.left_to_center, State.right_to_center):
            self.skip_frame_times += 1
            self.y = max(160, self.y - 4)

            if self.state == State.right_to_center:
                transition_distance = int(self.shift_to_center_x / 1.5)
            else:
                transition_distance = int(self.shift_to_center_x / 1.2)
            self.dynamic_shift_x = self.interpolate_value(
                0,
                transition_distance,
                self.initial_skip_frame_times_back,
                self.skip_frame_times,
            )

            # 后半段允许双线同时参与判断，以便在已经居中时提前结束过渡。
            if self.skip_frame_times > self.initial_skip_frame_times_back / 1.5:
                self.double_line_sign = 1

            double_line_centered = (
                abs(self.x_error1) < 20 and
                self.double_line_sign == 1 and
                self.left_detect_sign == 1 and
                self.right_detect_sign == 1
            )
            if (self.skip_frame_times > self.initial_skip_frame_times_back or
                    double_line_centered):
                self.y = 160
                self.double_line_sign = 0
                self.left_detect_sign = 0
                self.right_detect_sign = 0
                self.state = State.center
                self.dynamic_center_x = 320
                self.followlanes_only = 1
                self.dynamic_shift_x = 0
                self.skip_block_nums += 1
                self.skip_frame_times = 0
                print("锥桶避障完成，恢复双线中间巡线")

                if self.skip_block_nums == 1:
                    self.task = TASK_SPEED_BUMP
                    print(f"self.task:{self.task}")


    
    # ===== 旧赛制保留：跨车道过渡（正式主流程不调用） =====
    # 本方法中的task数字属于旧赛制，与当前TASK_*编号不兼容。
    def get_to_another_road_task(self):
        # 旧赛制Task 2～4的变道状态管理。

        #变道启动阶段：从当前车道向目标车道偏移

        #过渡阶段：稳定行驶到目标车道中心

        #任务完成处理：切换回正常模式并触发加速指令
        if self.task == 2 or self.task == 3 or self.task == 4:
            if self.state == State.left or self.state == State.right:
                self.skip_frame_times += 1 # 帧计数器递增
                # 动态偏移量计算（反向插值递减）
                #shift_to_center_x：车道中心到边线的理论距离

                #使用interpolate_inv实现偏移量递减（从最大值到0）
                self.dynamic_shift_x = self.interpolate_inv(0, self.shift_to_center_x, 45, self.skip_frame_times)
                
            #过渡阶段（向中线回归）
            if self.state == State.left_to_center or self.state == State.right_to_center:
                self.skip_frame_times += 1
                self.dynamic_shift_x = self.interpolate_value(0, int(self.shift_to_center_x / 1.1), 45, self.skip_frame_times)
                # 过渡完成条件（右线45帧，左线50帧）
                if (self.skip_frame_times > 65 and self.state == State.right_to_center and abs(self.x_error1)<20) or (self.skip_frame_times > 75 and self.state == State.left_to_center and abs(self.x_error1)<20):
                    # 在这里切换回中线
                    self.state = State.center
                    print(f"self.state:{self.state}")
                    #1为决定跟踪车道线
                    self.followlanes_only = 1
                    print("get_to_another_road:back_to_center")
                    self.dynamic_shift_x = 0 # 一定要将这个变量清零
                    # 绕过3个障碍物后不检测障碍物 只检测停车黄线
                    self.skip_frame_times = 0

                    if self.task == 4: # 如果是最终阶段
                        self.task = 5 # 进入下一任务
                        print(f"self.task:{self.task}")
                        
    # ===== 当前正式巡线控制 =====
    def img_dynamic_center_task(self):
        """聚类最近的单侧车道线位置，更新弯道中的动态中心。"""
        try:
            if self.state in (State.right, State.right_to_center):
                if len(self.rightx_mean_list) != 10:
                    if self.error_flag != 1:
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
                    if self.error_flag != 1:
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
            print(
                f"img_dynamic_center_task异常: {e}; state={self.state}, "
                f"task={self.task}, error_flag={self.error_flag}, "
                f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
            )

    def serial_send_x(self):
        """把横向误差转换为转向包；停车等待和完赛后不发送。"""
        if (
            self.error_flag == 1
            or self.waiting_for_green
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
        print("x_error1:", self.x_error1)
        error_x_packdata = struct.pack(
            "!BBBB",
            0xA5,
            0x00,
            (self.x_error1 >> 8) & 0xFF,
            self.x_error1 & 0xFF,
        )
        self.ser.write(error_x_packdata)
        self.ser.flushOutput()
        return True

    # ===== 旧赛制保留：箭头、变道和斑马线（正式主流程不调用） =====
    def arrow_detect_task(self):
        # 历史赛制Task 2箭头模板检测；当前main_task不调用。

        #ROI区域提取：动态确定箭头检测区域

        #模板匹配：使用左右箭头模板进行双向匹配

        #结果分析：确定箭头方向及置信度
        #当处于变道模式下，车辆居中时，未开始变道时
        if self.task == 2 and self.state == State.center and self.change_index == 0:
            if self.img_left_small is None or self.img_right_small is None:
                return
            arrow_detect_img = self.warp_img[self.arrow_detect_upy:self.arrow_detect_downy,int(self.leftx_mean + self.arrow_detect_deltax):int(self.rightx_mean - self.arrow_detect_deltax)]
            if (arrow_detect_img.size == 0 or
                    arrow_detect_img.shape[0] < self.img_left_small.shape[0] or
                    arrow_detect_img.shape[1] < self.img_left_small.shape[1]):
                return
            #左箭头模板匹配
            #参数：待检测区域，左箭头模版，相似度度量方法
            #此处为归一化平方差匹配法，更适合处理光照变化（相比相关系数法）
            # TM_SQDIFF_NORMED	最小差异（理想匹配）	最大差异（最差匹配）	仅需min系列
            # TM_CCORR_NORMED	最小相关（最差匹配）	最大相关（理想匹配）	仅需max系列
            # TM_CCOEFF_NORMED	最小相关系数（最差）	最大相关系数（理想）	仅需max系列

            results_left = cv2.matchTemplate(arrow_detect_img, self.img_left_small, cv2.TM_SQDIFF_NORMED)
            #minValue_l：最佳匹配值（越小越匹配）
     
            #minLoc_l：匹配位置坐标
            #另外两个为匹配结果最大相似值与位置坐标
            minValue_l, maxValue_l, minLoc_l, maxLoc_l = cv2.minMaxLoc(results_left)

            results_right = cv2.matchTemplate(arrow_detect_img, self.img_right_small, cv2.TM_SQDIFF_NORMED)
            minValue_r, maxValue_r, minLoc_r, maxLoc_r = cv2.minMaxLoc(results_right)

        


    def change_road_detect_task(self):
        # 历史赛制箭头确认与变道状态机；当前main_task不调用。

        #箭头检测：通过模板匹配识别左右箭头

        #方向决策：根据检测结果确定变道方向

        #状态转换：管理变道全过程的状态机
        if self.task == 2 and self.state == State.center and self.change_index == 0:
            if self.img_left_small is None or self.img_right_small is None:
                return
            #箭头检测区域参数
            arrow_detect_img = self.warp_img[self.arrow_detect_upy:self.arrow_detect_downy,int(self.leftx_mean + self.arrow_detect_deltax):int(self.rightx_mean - self.arrow_detect_deltax)]
            if (arrow_detect_img.size == 0 or
                    arrow_detect_img.shape[0] < self.img_left_small.shape[0] or
                    arrow_detect_img.shape[1] < self.img_left_small.shape[1]):
                return
            
            results_left = cv2.matchTemplate(arrow_detect_img, self.img_left_small, cv2.TM_SQDIFF_NORMED)
            #查找最大最小匹配值及其位置
            
            #results_left = cv2.matchTemplate(arrow_detect_img, self.img_left_small, cv2.TM_CCOEFF_NORMED)
            minValue_l, maxValue_l, minLoc_l, maxLoc_l = cv2.minMaxLoc(results_left)
            results_right = cv2.matchTemplate(arrow_detect_img, self.img_right_small, cv2.TM_SQDIFF_NORMED)
            #results_right = cv2.matchTemplate(arrow_detect_img, self.img_right_small, cv2.TM_CCOEFF_NORMED)
            minValue_r, maxValue_r, minLoc_r, maxLoc_r = cv2.minMaxLoc(results_right)
            print(f"最小左匹配:{minValue_l}")
            print(f"最大左匹配:{maxValue_l}")
            print(f"最小右匹配:{minValue_r}")
            print(f"最大右匹配:{maxValue_r}")

            if minValue_l <= 0.5 or minValue_r <= 0.5: # 经验阈值
                if minValue_l < minValue_r:
                    self.change_road_direction = 2 # 向左变道
                else:
                    self.change_road_direction = 1 # 向右变道
                #多帧确认机制
                #抗抖动设计：
                #需连续帧检测到相同方向才触发动作
                # 实际代码仍要求同方向连续2帧，达到门槛后才触发。
                if self.last_change_road_direction == self.change_road_direction:
                    self.catch_arrow_time = self.catch_arrow_time + 1
                    if self.catch_arrow_time >= 2:
                        self.catch_arrow_time = 0
                        #变道阶段索引：未开始0  已开始1
                        self.change_index = 1
                        if self.change_road_direction == 1:
                            print("变道:moving_right")
                        else:
                            print("变道:moving_left")

                else:
                    self.last_change_road_direction = self.change_road_direction
                    self.catch_arrow_time = 0


            # cv2.rectangle(self.warp_img, (int(self.leftx_mean + self.arrow_detect_deltax), self.arrow_detect_upy), (int(self.rightx_mean - self.arrow_detect_deltax), self.arrow_detect_downy), (0, 255, 255), 3)
            # arrow_detect_img = self.warp_img[self.arrow_detect_upy:self.arrow_detect_downy,int(self.leftx_mean + self.arrow_detect_deltax):int(self.rightx_mean - self.arrow_detect_deltax)]
            # arrow_hsv = cv2.cvtColor(arrow_detect_img, cv2.COLOR_BGR2HSV)
            # arrow_mask = cv2.inRange(arrow_hsv, self.bike_args.blue_low, self.bike_args.blue_upper)

            # arrow_element = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            # arrow_mask = cv2.erode(arrow_mask, arrow_element, iterations=2)
            # #arrow_mask = cv2.morphologyEx(arrow_mask, cv2.MORPH_OPEN, arrow_element, iterations=1)

            # contours, hierarchy = cv2.findContours(arrow_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            # x_coor = []
            # y_coor = []
            # w_coor = []
            # h_coor = []
            # arc_len_record = []
            # if len(contours) == 2:
            #     for cnt in contours:
            #         x, y, w, h = cv2.boundingRect(cnt)
            #         x_coor.append(x)
            #         y_coor.append(y)
            #         w_coor.append(w)
            #         h_coor.append(h)
            #         arc_len = cv2.arcLength(cnt, True)
            #         arc_len_record.append(arc_len)
            #         cv2.rectangle(arrow_detect_img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
            #         cv2.rectangle(self.warp_img, (int(self.leftx_mean + self.arrow_detect_deltax) + x, self.arrow_detect_upy + y), (int(self.leftx_mean + self.arrow_detect_deltax) + x + w, self.arrow_detect_upy + y + h), (0, 255, 0), 2)
                
            #     if self.change_road_method == 1:
            #         arrow_left_dis = abs(x_coor[0] - x_coor[1])
            #         arrow_right_dis = abs(x_coor[0] + w_coor[0] - x_coor[1] - w_coor[1])
            #         if arrow_left_dis > arrow_right_dis:
            #             self.change_road_direction = 1      #to right lane
            #         else:
            #             self.change_road_direction = 2      #to left lane
            #     elif self.change_road_method == 2 or self.change_road_method == 3:
            #         if arc_len_record[0] > arc_len_record[1]:
            #             arrow_arc_index = 1
            #             arrow_bigger_index = 0
            #         else:
            #             arrow_arc_index = 0
            #             arrow_bigger_index = 1
            #         arrow_M = cv2.moments(contours[arrow_arc_index])
            #         if arrow_M["m00"] != 0:
            #             arrow_figure_cx = int(arrow_M["m10"] / arrow_M["m00"])
            #             if self.change_road_method == 2:
            #                 if arrow_figure_cx > x_coor[arrow_bigger_index] + w_coor[arrow_bigger_index] / 2:
            #                     self.change_road_direction = 1
            #                 else:
            #                     self.change_road_direction = 2
                            
            #                 # if arrow_figure_cx < x_coor[arrow_arc_index] + w_coor[arrow_arc_index] / 2:
            #                 #     self.change_road_direction = 1
            #                 # else:
            #                 #     self.change_road_direction = 2

            #             elif self.change_road_method == 3:
            #                 arrow_check_deltax = 6
            #                 arrow_mask_inv = cv2.bitwise_not(arrow_mask)
            #                 arrow_kernel = np.ones((3, 3), np.uint8)
            #                 arrow_frame1 = cv2.morphologyEx(arrow_mask_inv, cv2.MORPH_CLOSE, arrow_kernel)
            #                 detect_center_x = int(x_coor[arrow_arc_index] + w_coor[arrow_arc_index] / 2)
            #                 detect_center_y = y_coor[arrow_arc_index] + 3
            #                 arrow_detect_value_left = arrow_frame1.item(detect_center_y, detect_center_x - arrow_check_deltax)
            #                 arrow_detect_value_right = arrow_frame1.item(detect_center_y, detect_center_x + arrow_check_deltax)
            #                 while arrow_detect_value_left == arrow_detect_value_right and detect_center_y <= y_coor[arrow_arc_index] + h_coor[arrow_arc_index] / 2:
            #                     detect_center_y = detect_center_y + 1
            #                     arrow_detect_value_left = arrow_frame1.item(detect_center_y, detect_center_x - arrow_check_deltax)
            #                     arrow_detect_value_right = arrow_frame1.item(detect_center_y, detect_center_x + arrow_check_deltax)
            #                 if arrow_detect_value_left == 0 and arrow_detect_value_right == 255:
            #                     self.change_road_direction = 2
            #                 else:
            #                     self.change_road_direction = 1
                
                # if self.last_change_road_direction == self.change_road_direction and y_coor[0] >= 2 and y_coor[1] >= 2 and h_coor[1] >= 80:
                #     self.catch_arrow_time = self.catch_arrow_time + 1
                #     if self.catch_arrow_time >= 2:
                        
                #         self.catch_arrow_time = 0
                #         self.change_index = 1
                #         if self.change_road_direction == 1:
                #             print("moving_right")
                #         else:
                #             print("moving_left")

                # else:
                #     self.last_change_road_direction = self.change_road_direction
                #     self.catch_arrow_time = 0
        

        #变道准备阶段
        if self.task == 2 and self.arrow_wait > 0:
            self.arrow_wait = self.arrow_wait + 1
            if self.arrow_wait >= 6:
                print("changeroad:start changing")
                self.arrow_wait = 0
                
                #更改行驶状态
                #0：未检测到箭头  1：向右变道  2：向左变道
                if self.last_change_road_direction == 1:
                    self.state = State.right
                    print(f"self.state:{self.state}")
                elif self.last_change_road_direction == 2:
                    self.state = State.left
                    print(f"self.state:{self.state}")

                self.task = 3
                print(f"self.task:{self.task}")
                
                #shift_to_center_x：当前车道中心到目标车道中心的距离
                #to_center_x：最终目标位置偏移量
                self.shift_to_center_x = int((self.rightx_mean-self.leftx_mean)/2) - self.bike_args.shifted_x
                self.to_center_x = self.shift_to_center_x + self.bike_args.shifted_x
                #self.shift_to_center_x = int(self.shift_to_center_x / 1.1)
                
        #变道执行控制
        if self.task == 3:
            if self.skip_frame_times >= (60 / 1.1):
                self.task = 4
                print(f"self.task:{self.task}")
                self.skip_frame_times = 0
                print("changeroad:ready to cross")
                self.bike_args.shifted_x = -20 # 反向补偿
                if self.state == State.right:
                    self.state = State.left_to_center
                    print(f"self.state:{self.state}")
                    self.dynamic_center_x = self.rightx_mean + self.to_center_x - 20
                elif self.state == State.left:
                    self.state = State.right_to_center
                    print(f"self.state:{self.state}")
                    self.dynamic_center_x = self.leftx_mean - self.to_center_x + 20
                # self.t3_times = self.t3_times + 1
                # if self.t3_times >= 15:
                #     self.task = 4
                #     print("ready to cross")
                #     self.bike_args.shifted_x = 35
                #     if self.state == State.right:
                #         self.state = State.left
                #         self.dynamic_center_x = self.rightx_mean + self.to_center_x - 20
                #     elif self.state == State.left:
                #         self.state = State.right
                #         self.dynamic_center_x = self.leftx_mean - self.to_center_x + 20
        #回归中线触发
        if self.task == 7 and (self.state == State.right or self.state == State.left):
            if abs(self.x_error) <= self.near_dis:
                print("changeroad:ready_to_center")
                if self.state == State.right:
                    self.state = State.right_to_center
                    print(f"self.state:{self.state}")
                elif self.state == State.left:
                    self.state = State.left_to_center
                    print(f"self.state:{self.state}")
                #当横向误差≤5像素时开始回归
                #1.8倍增益加速回归过程
                self.shift_to_center_x = int(self.shift_to_center_x * 1.8)
                # self.t4_times = self.t4_times + 1
                # if self.t4_times >= 15:
                #     print("cross done")
                #     if self.state == State.right:
                #         self.state = State.right_to_center
                #     elif self.state == State.left:
                #         self.state = State.left_to_center
        
        #确保其他模块完成操作后再启动变道
        if self.task == 2 and self.wait_back_center_flag == 1:
            if self.get_back_center_flag() == 1:
                self.arrow_wait = 1
                self.wait_back_center_flag = 0


    
    def crosswalk_detect_task(self):
        # 历史赛制斑马线检测；其task==1现已与红绿灯阶段冲突，当前main_task禁止调用。
        if self.task == 1 and self.state == State.center:
            try:
                detect_left = self.leftx_mean + self.crossroad_detect_deltax + 5
                detect_right = self.rightx_mean - self.crossroad_detect_deltax + 5
                if detect_right <= detect_left:
                    return
                crosswalk_detect_img = self.warp_img[self.crossroad_detect_upy:self.crossroad_detect_downy, detect_left:detect_right]
                if crosswalk_detect_img.size == 0:
                    return
                
                # crosswalk_hsv = cv2.cvtColor(crosswalk_detect_img, cv2.COLOR_BGR2HSV)
                # crosswalk_mask = cv2.inRange(crosswalk_hsv, self.bike_args.red_low1, self.bike_args.red_up1)
                # crosswalk_mask_inv = cv2.bitwise_not(crosswalk_mask)
                # crosswalk_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                # crosswalk_mask_inv = cv2.morphologyEx(crosswalk_mask_inv, cv2.MORPH_OPEN, crosswalk_kernel, iterations=2)
                # crosswalk_mask_inv = cv2.morphologyEx(crosswalk_mask_inv, cv2.MORPH_CLOSE, crosswalk_kernel, iterations=2)
                # contours, hierarchy = cv2.findContours(crosswalk_mask_inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                #另一种思路
                crosswalk_gray = cv2.cvtColor(crosswalk_detect_img, cv2.COLOR_BGR2GRAY)
                ret, crosswalk_thresh = cv2.threshold(crosswalk_gray, 200, 255, cv2.THRESH_BINARY)
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                crosswalk_thresh_pro = cv2.morphologyEx(crosswalk_thresh, cv2.MORPH_OPEN, kernel)
                contours, hierarchy = cv2.findContours(crosswalk_thresh_pro, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                cv2.rectangle(self.warp_img, (detect_left, self.crossroad_detect_upy), (detect_right, self.crossroad_detect_downy), (0, 255, 0), 3)
                #self.show_image(crosswalk_thresh_pro, 0)

                road_sign = 0
                bottom_coor = []
                road_detect_bar_area = []
                #底部对齐检测
                #人行横道检测方法
                if self.crossroad_method == 1:
                    if len(contours) >= 5:
                        crossroad_index = 0
                        for cnt in contours:
                            x, y, w, h = cv2.boundingRect(cnt)
                            bottom_coor.append(y + h)
                        bottom_mean = np.mean(bottom_coor) #求平均值
                        for bot in bottom_coor:
                            if abs(bot - bottom_mean) <= self.crossroad_detect_deltay:
                                crossroad_index = crossroad_index + 1
                        if crossroad_index >= 5:
                            road_sign = 1
                        else:
                            road_sign = 0
                #面积占比检测,对不规则或部分遮挡的斑马线更具鲁棒性
                elif self.crossroad_method == 2:
                    for cnt in contours:
                        x, y, w, h = cv2.boundingRect(cnt)
                        road_detect_bar_area.append(w * h)
                    total_area = np.sum(np.array(road_detect_bar_area))
                    sum_area = (self.crossroad_detect_downy - self.crossroad_detect_upy) * (detect_right - detect_left)
                    print(f"面积:{total_area / sum_area}")
                    #大于等于人行横道面积比例阈值
                    if total_area / sum_area >= self.road_detect_ratio:
                        road_sign = 1
                    else:
                        road_sign = 0

                
                if road_sign == self.last_crossroad_sign and road_sign == 1:
                    self.catch_crossroad_time = self.catch_crossroad_time + 1
                    # 需连续2帧确认
                    if self.catch_crossroad_time >= 2:
                        # 发送0xA505指令
                        self.ser.write(self.bike_args.crosswalk_data)
                        self.ser.flushOutput()
                        #将避障后返回中线的标志位置设为1等待
                        self.wait_back_center_flag = 1
                        self.catch_crossroad_time = 0
                        print("detect crosswalk")
                        self.last_crossroad_sign = 0
                        #人行横道任务完成标志位置设为1完成
                        self.crossroad_mission_complete = 1
                        self.task = 2
                        print(f"self.task:{self.task}")
                else:
                    self.last_crossroad_sign = road_sign
                    self.catch_crossroad_time = 0

            except Exception as e:
                print(f"crosswalk_detect_task异常: {e}; state={self.state}, task={self.task}, error_flag={self.error_flag}, leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}")

    # ===== 当前正式比赛任务 =====
    def img_traffic_light_detect(self):
        """在原图全幅按HSV轮廓面积返回最明显的红灯或绿灯。"""
        if self.img is None:
            return TRAFFIC_LIGHT_NONE

        try:
            traffic_hsv = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
            red_mask1 = cv2.inRange(
                traffic_hsv,
                self.bike_args.red_low1,
                self.bike_args.red_up1,
            )
            red_mask2 = cv2.inRange(
                traffic_hsv,
                self.bike_args.red_low2,
                self.bike_args.red_up2,
            )
            red_mask = cv2.bitwise_or(red_mask1, red_mask2)
            green_mask = cv2.inRange(
                traffic_hsv,
                self.bike_args.green_low,
                self.bike_args.green_upper,
            )

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
            red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
            green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
            green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)

            def max_contour_area(mask):
                contours, _ = cv2.findContours(
                    mask,
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                return max((cv2.contourArea(contour) for contour in contours), default=0.0)

            red_area = max_contour_area(red_mask)
            green_area = max_contour_area(green_mask)
            min_area = self.bike_args.traffic_light_min_area
            if red_area < min_area and green_area < min_area:
                return TRAFFIC_LIGHT_NONE
            if red_area >= green_area:
                return TRAFFIC_LIGHT_RED
            return TRAFFIC_LIGHT_GREEN
        except Exception as e:
            print(f"img_traffic_light_detect异常: {e}; task={self.task}")
            return TRAFFIC_LIGHT_NONE

    def traffic_light_detect_task(self):
        """确认红灯后停车，再确认绿灯并通知控制端启动。"""
        if self.task != TASK_TRAFFIC_LIGHT:
            return False

        expected_sign = (
            TRAFFIC_LIGHT_GREEN if self.waiting_for_green else TRAFFIC_LIGHT_RED
        )
        traffic_light_sign = self.img_traffic_light_detect()
        if traffic_light_sign == expected_sign:
            if traffic_light_sign == self.last_traffic_light_sign:
                self.catch_traffic_light_time += 1
            else:
                self.last_traffic_light_sign = traffic_light_sign
                self.catch_traffic_light_time = 1
        else:
            self.last_traffic_light_sign = traffic_light_sign
            self.catch_traffic_light_time = 0

        if self.catch_traffic_light_time < self.bike_args.traffic_light_confirm_frames:
            return False

        self.catch_traffic_light_time = 0
        self.last_traffic_light_sign = TRAFFIC_LIGHT_NONE
        if expected_sign == TRAFFIC_LIGHT_RED:
            self.ser.write(self.bike_args.traffic_light_stop_data)
            self.ser.flushOutput()
            self.waiting_for_green = True
            print("连续检测到红灯，发送停车指令")
        else:
            self.ser.write(self.bike_args.traffic_light_start_data)
            self.ser.flushOutput()
            self.waiting_for_green = False
            self.task = TASK_OBSTACLE
            print("连续检测到绿灯，发送启动指令")
        print(f"当前任务: {self.task}")
        return True

    def main_task(self):
        """处理一帧图像，并在所有行驶任务中持续执行巡线控制。"""
        ret, self.img = cap.read()
        if not ret or self.img is None:
            print("摄像头获取图像帧失败")
            return False

        # 在亮度处理前识别信号灯，保留原始颜色；红灯确认后本帧不会再发送转向包。
        self.traffic_light_detect_task()

        # 巡线是各比赛任务的公共底层流程，不随self.task切换而关闭。
        self.img_preprocess()
        self.img_HoughLines()
        hough_found = self.img_HoughLines_filter()
        if not hough_found:
            hough_found = self.img_find_current_x()
        if hough_found:
            self.img_swap_windows()
        else:
            self.error_flag = 1
            print(f"粗定位与重捕获均失败: state={self.state}, task={self.task}")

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

    def detect_block_task(self):
        """在锥桶任务中识别蓝色锥桶，并切换到另一侧车道线巡线。"""
        if self.task != TASK_OBSTACLE:
            return False

        self.block_detect_times += 1
        if (
            self.block_detect_times < 1
            or self.state != State.center
            or self.error_flag == 1
            or self.left_point_source is None
            or self.right_point_source is None
        ):
            return False

        block_detect_leftx = self.left_point_source[0] + 14
        block_detect_rightx = self.right_point_source[0] - 100
        if block_detect_rightx <= block_detect_leftx:
            return False

        try:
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

            # 根据当前双线间距计算单侧跟线所需的横向偏移。
            self.shift_to_center_x = (
                int((self.rightx_mean - self.leftx_mean) / 2)
                - self.bike_args.shifted_x
            )
            self.to_center_x = self.shift_to_center_x + self.bike_args.shifted_x

            # 锥桶越靠近跑道中线，避障轨迹越贴近外侧车道线。
            if abs(block_detect_leftx + block_meanx - detect_center) < 10:
                self.bike_args.shifted_x = 13
            else:
                self.bike_args.shifted_x = 15

            if self.skip_block_nums == 0:
                self.ser.write(self.bike_args.block_avoid_data)
                self.ser.flushOutput()
                print("检测到锥桶，发送减速指令")

            self.state = State.right if block_state == State.left else State.left
            print(f"进入锥桶避障巡线状态: {self.state}")
            self.catch_block_times = 0
            self.followlanes_only = 0
            self.last_block_state = State.center
            self.block_detect_times = 0
            return True
        except Exception as e:
            print(
                f"detect_block_task异常: {e}; state={self.state}, "
                f"task={self.task}, error_flag={self.error_flag}, "
                f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
            )
            return False

    # ===== 旧赛制保留：下位机回中确认（正式主流程不调用） =====
    def get_back_center_flag(self):
        # 历史赛制串口回中确认；内部task数字不适用于当前正式流程。
        #检查串口缓冲区中是否有至少5字节的数据待读取
        if self.ser.in_waiting >= 5:
            #包含5个整数的元组（header, command, data1, data2, checksum）
            #header (1字节): 帧头，通常为固定值(如0xA5)，用于标识数据包的开始
            #command (1字节): 指令类型，表示下位机执行的操作或状态
            #data1, data2 (各1字节): 数据字段，可能包含附加信息或参数
            #checksum (1字节): 校验和用于验证数据完整性
            whether_done_data = self.ser.read(5)
            if len(whether_done_data) != 5:
                print(f"get_back_center_flag串口短读: expected=5, actual={len(whether_done_data)}")
                return 0
            #使用struct.unpack将字节数据解析为整数元组
            whether_done_data = struct.unpack(">5B", whether_done_data)
            self.ser.flushInput()
            if whether_done_data[1] == 1 and self.task == 0:
                return 1
            elif whether_done_data[1] == 4 and self.task == 2:
                return 1
            else:
                return 0
        else:
            return 0


    # ===== 当前正式比赛任务（续） =====
    def img_yellow_line_detect(self):
        """在车道底部ROI中检测减速带或终点黄色横线。"""
        if (
            self.img is None
            or self.state != State.center
            or self.error_flag == 1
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
            yellow_lines = cv2.HoughLinesP(
                yellow_mask,
                1,
                np.pi / 180,
                140,
                115,
                10,
            )
            return yellow_lines is not None and len(yellow_lines) >= 1
        except Exception as e:
            print(
                f"img_yellow_line_detect异常: {e}; state={self.state}, "
                f"task={self.task}, error_flag={self.error_flag}, "
                f"leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}"
            )
        return False

    def build_debug_frame(self):
        """在图像副本上生成三栏调试画面，不污染正式视觉数据。"""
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

        ploty = np.arange(image_height)
        for lane_fit, color in (
            (self.left_fit, (255, 0, 0)),
            (self.right_fit, (0, 255, 255)),
        ):
            if lane_fit is None:
                continue
            fitx = lane_fit[0] * ploty ** 2 + lane_fit[1] * ploty + lane_fit[2]
            valid = (fitx >= 0) & (fitx < image_width)
            lane_points = np.column_stack((fitx[valid], ploty[valid])).astype(np.int32)
            if len(lane_points) >= 2:
                cv2.polylines(warp_debug, [lane_points.reshape(-1, 1, 2)], False, color, 2)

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

        debug_frame = np.hstack((img_debug, warp_debug, edges_debug))
        state_name = self.state.name if isinstance(self.state, State) else str(self.state)
        status_text = (
            f"state={state_name} task={self.task} error_flag={self.error_flag} "
            f"x_error={self.x_error} leftx_mean={self.leftx_mean} rightx_mean={self.rightx_mean}"
        )
        cv2.putText(
            debug_frame,
            status_text,
            (10, image_height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2,
        )
        return debug_frame

    def update_debug_stream(self):
        """编码并更新远程调试流的最新一帧。"""
        if self.debug_stream_server is None:
            return False
        debug_frame = self.build_debug_frame()
        encode_ok, encoded_frame = cv2.imencode(".jpg", debug_frame)
        if not encode_ok:
            return False
        with self.debug_stream_lock:
            self.debug_stream_frame = encoded_frame.tobytes()
        return True

    def start_debug_stream(self, port=8000):
        """在本机指定端口启动MJPEG调试服务。"""
        if self.debug_stream_server is not None:
            return False

        bike = self

        class DebugStreamHandler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    page = b'<html><body><h1>Bike visual debug</h1><img src="/stream.mjpg"></body></html>'
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(page)))
                    self.end_headers()
                    self.wfile.write(page)
                    return

                if self.path != "/stream.mjpg":
                    self.send_error(404)
                    return

                self.send_response(200)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    while bike.debug_stream_server is not None:
                        with bike.debug_stream_lock:
                            frame = bike.debug_stream_frame
                        if frame is None:
                            time.sleep(0.05)
                            continue
                        self.wfile.write(b"--frame\r\n")
                        self.wfile.write(b"Content-Type: image/jpeg\r\n")
                        self.wfile.write(f"Content-Length: {len(frame)}\r\n\r\n".encode("ascii"))
                        self.wfile.write(frame)
                        self.wfile.write(b"\r\n")
                        time.sleep(0.03)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def log_message(self, format, *args):
                return

        try:
            self.debug_stream_server = ThreadingHTTPServer(
                ("127.0.0.1", port),
                DebugStreamHandler,
            )
            self.debug_stream_server.daemon_threads = True
            self.debug_stream_thread = threading.Thread(
                target=self.debug_stream_server.serve_forever,
                name="bike-debug-stream",
                daemon=True,
            )
            self.debug_stream_thread.start()
            print(f"远程视觉调试已启动: http://127.0.0.1:{port}")
            return True
        except Exception as e:
            self.debug_stream_server = None
            self.debug_stream_thread = None
            print(f"start_debug_stream异常: {e}")
            return False

    def stop_debug_stream(self):
        """停止远程调试服务并清空缓存帧。"""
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
            self.debug_stream_frame = None
        print("远程视觉调试已关闭")
        return True

    def save_debug_frame(self, file_path):
        """把当前三栏调试画面保存到指定路径。"""
        debug_frame = self.build_debug_frame()
        return cv2.imwrite(file_path, debug_frame)

    def speed_bump_detect_task(self):
        """检测到减速带后发送减速指令，并开始非阻塞计时。"""
        if self.task == TASK_SPEED_BUMP and self.img_yellow_line_detect():
            self.ser.write(self.bike_args.speed_bump_slowdown_data)
            self.ser.flushOutput()
            print("检测到减速带，发送减速指令")
            self.speed_bump_slowdown_start_time = time.monotonic()
            self.task = TASK_SPRINT
            self.wait_speed_bump_clear_flag = 1
            print(f"self.task:{self.task}")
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
        self.ser.flushOutput()
        print(f"减速等待{self.bike_args.speed_bump_slowdown_seconds:g}秒结束，发送加速指令")
        self.speed_bump_slowdown_start_time = None
        self.task = TASK_STOP_LINE
        print(f"self.task:{self.task}")
        return True

    def stop_line_detect_task(self):
        """把减速带之后遇到的下一处黄色横线识别为终点并停车。"""
        if self.task != TASK_STOP_LINE:
            return False

        # 必须先观察到减速带离开检测ROI，再允许同一套黄色目标检测器识别终点线。
        if self.wait_speed_bump_clear_flag == 1:
            if not self.img_yellow_line_detect():
                self.wait_speed_bump_clear_flag = 0
            return False

        self.stop_line_times += 1
        if self.stop_line_times >= 1:
            self.stop_line_times = 0
            if self.img_yellow_line_detect():
                print("检测到终点停车线，开始停车")
                self.ser.write(self.bike_args.stop_line)
                self.ser.flushOutput()
                # 进入完赛状态，防止后续帧重复发送停车和转向指令。
                self.task = TASK_FINISHED
                print(f"当前任务: {self.task}")
                return True
        return False

if __name__ == "__main__":
    bike = Bike_class()
    while True:
        bike.main_task()
