from sklearn.cluster import KMeans
import numpy as np
import cv2
from enum import Enum
import base64
import math
import serial
import struct
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

cap = cv2.VideoCapture(0)

class State(Enum):
    left = 1
    right = 2
    center = 3
    left_to_center = 4 # 左线到中线的过渡段
    right_to_center = 5 # 右线到中线的过渡段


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
    def __init__(self):
        # 图像阈值参数
        # self.blue_low = np.array([77, 96, 70])
        # self.blue_upper = np.array([141, 255, 255])
        # 历史调参值还可从Git记录查看；下面这组是当前真正生效的蓝色范围。
        self.blue_low  = np.array([65, 66, 60])
        self.blue_upper = np.array([125, 254, 255])

        # self.yellow_low = np.array([23, 82, 144])
        # self.yellow_upper = np.array([180, 255, 255])
        # # 黄
        # self.yellow_low = np.array([23, 34, 144])
        # self.yellow_upper = np.array([180, 255, 255])
        # 当前有效黄色范围较宽，兼容高亮黄线；现场应重点复核饱和度下界。
        self.yellow_low = np.array([23, 0, 144])
        self.yellow_upper = np.array([180, 255, 255])

        self.red_low1 = np.array([0, 43, 46])
        self.red_up1 = np.array([10, 255, 255])
        self.red_low2 = np.array([125, 43, 46])
        self.red_up2 = np.array([180, 255, 255])
        # 绿灯HSV和面积门槛是待实车标定的初值。
        self.green_low = np.array([35, 43, 46])
        self.green_upper = np.array([90, 255, 255])
        self.traffic_light_min_area = 100
        self.traffic_light_confirm_frames = 2

        # self.yellow_low = np.array([23, 68, 144])
        # self.yellow_upper = np.array([180, 255, 255])

        # 寻线参数
        self.find_current_x_delta_x = 160 # 以动态中心为基准，左右各自的粗搜索半宽
        self.shifted_x = 17 # 跟随单侧车道线时的基础横向偏移
        # 避障参数
        self.block_detect_y = 180
        self.block_detect_delta_y = 80 # ROI纵向范围：[block_detect_y-delta_y, block_detect_y)
        self.block_h_upper = 20 # 锥桶轮廓最小高度；低于该值的轮廓会被过滤
        # 停车线参数
        self.stop_line1_detect_y = 400
        # 通信数据
        self.block_avoid_data = struct.pack("!BB",0xA5,0X01) #避障指令数据包

        self.stop_line = struct.pack("!BB",0xA5,0X02) #停车线指令数据包

        self.crosswalk_data = struct.pack("!BB", 0xA5, 0x05) #人行横道指令数据包

        self.speedup_data = struct.pack("!BB", 0xA5, 0x04) #加速指令数据包

        # 红灯停车、绿灯启动暂时复用现有停车/加速包，联调时需要与控制端核对。
        self.traffic_light_stop_data = self.stop_line
        self.traffic_light_start_data = self.speedup_data

        # 减速带复用已经与下位机对接过的减速指令；等待时间可在实车测试时调整。
        self.speed_bump_slowdown_data = self.block_avoid_data
        self.speed_bump_slowdown_seconds = 10.0

        self.change_road_difx = 20


class Bike_class:
    def __init__(self):
        # kmeans
        self.kmeans = KMeans(n_clusters=2) #对左右车道线数据进行聚类
        # 参数初始化
        self.bike_args = Bike_args()
        # 透视矩阵参数
        self.M = None #正向透视变换矩阵
        self.M_inverse = None #反向透视变换矩阵
        self.M_inverse_list = None #扁平化列表
        self.get_warp_M() #进行透视变换
        self.x_error_last=100
    
        # 串口初始化
        self.ser = serial.Serial('/dev/ttyUSB0', 115200, timeout=0) #串口对象，用于与下位机通信
        # 寻线
        self.state = State.center
        self.dynamic_center_x = 250 # 动态中线x坐标

        self.left_fit = None #左线多项式拟合参数，ax²+bx+c
        self.right_fit = None

        # 过渡状态帧数计数
        self.skip_frame_times = 0
        self.initial_skip_frame_times_deviate = 50 # 从中线偏向避障侧边线的帧数阈值
        self.initial_skip_frame_times_back = 75 # 从避障侧边线回到中线的帧数阈值
        self.shift_to_center_x = 0  # 边线到中线的偏移量，由左右线距离的一半减去shifted_x得到
        self.to_center_x = 0 #左右线距离的一半
        self.dynamic_shift_x = 0 #过渡状态动态偏移量随着帧数计数器从0到shift_to_center_x变化


        #距离计算
        self.bottom_dis = 0 #底部横向距离
        self.bottom_y = 440 #底部y坐标

        # 发车后先巡线驶向红绿灯，后续赛道事件由检测结果依次推进。
        self.task = TASK_TRAFFIC_LIGHT
        self.skip_block_nums = 0 #已经避开的障碍物数量
        self.last_block_state = State.center # 上一次障碍物的方向
        self.catch_block_times = 0 # 追踪同一障碍物相同方向的次数
        self.wait_back_center_flag = 0 # 旧赛制等待下位机回中确认的标志
        self.block_nums = 3 # 旧赛制参数；当前正式流程按1个锥桶推进，不读取此值

        self.followlanes_only = 1 # 1为普通循迹增益，0为锥桶避障增益
        # 以下变道参数仅供历史函数使用，当前规则的main_task不会读取。
        self.change_road_method = 3 
        self.arrow_detect_upy = 260
        self.arrow_detect_downy = 480
        self.arrow_detect_deltax = 22
        self.last_change_road_direction = 0
        self.change_road_direction = 0
        self.catch_arrow_time = 0
        self.arrow_wait = 0
        self.change_index = 0
        self.near_dis = 5      #x_error绝对值小于near_dis，则从本道内靠边一侧，准备变道
        self.t3_times = 0
        self.t4_times = 0


        # 以下斑马线参数仅供历史函数使用，当前规则的main_task不会读取。
        self.crossroad_method = 2
        self.last_crossroad_sign = 0
        self.road_detect_ratio = 0.15
        self.crossroad_detect_upy = 30
        self.crossroad_detect_downy = 180
        self.catch_crossroad_time = 0
        self.crossroad_detect_deltax = 25
        self.crossroad_detect_deltay = 10
        self.crossroad_mission_complete = 0

        # 红绿灯连续帧确认状态。
        self.last_traffic_light_sign = TRAFFIC_LIGHT_NONE
        self.catch_traffic_light_time = 0
        self.waiting_for_green = False


        # 周期控制
        self.block_detect_times = 0
        self.stop_line_times = 0
        self.wait_speed_bump_clear_flag = 0
        self.speed_bump_slowdown_start_time = None
        self.side_rest_start_flag = 0
        self.side_rest_time = 0


        self.remain_looptime = 0

        # 全局变量
        self.img = None
        self.warp_img = None
        self.edges = None

        self.line_points_x = [] # 霍夫检测后未过滤的结果
        self.left_line_x = [] # 过滤后的左线
        self.right_line_x = [] # 过滤后的右线

        self.leftx_mean = 0
        self.left_point_source = None
        self.rightx_mean = 0
        self.right_point_source = None
        self.catch_point_source = None

        self.left_detect_sign = 0
        self.right_detect_sign = 0
        self.double_line_sign = 0

        self.rightx_mean_list = []
        self.leftx_mean_list = []
        self.x_mean_list = []
        self.x_mean = None  
        self.x_mean1 = None
        self.x_error = None
        self.last_x_error = None
        # 串口发送前可能读取，使用中性初值避免首次有效循迹前未初始化。
        self.x_error1 = 0
        self.stop_skip_times = 0 # 历史停车计数；当前终点逻辑使用stop_line_times

        self.error_flag = 0

        self.img_size = (640, 480)
        self.y = 160 # 拟合点反透视及障碍ROI参考高度，会在避障过渡中动态变化
        self.y1 = 150 # 实际横向控制误差的固定采样高度
        # 调试变量
        self.wait_back_center_flag_debug = 0
        self.record_flag = 0
        self.error_x_save_list = []

        # 远程调试默认完全关闭，只有显式调用start_debug_stream后才创建HTTP服务。
        self.debug_stream_server = None
        self.debug_stream_thread = None
        self.debug_stream_frame = None
        self.debug_stream_lock = threading.Lock()


        self.img_left = cv2.imread("left.png")
        self.img_right = cv2.imread("right.png")

        self.img_left_small = cv2.resize(self.img_left, (60, 120)) if self.img_left is not None else None
        self.img_right_small = cv2.resize(self.img_right, (60, 120)) if self.img_right is not None else None
        if self.img_left_small is None or self.img_right_small is None:
            print("箭头模板图片缺失，历史箭头识别函数将保持停用")
        
    
    def get_warp_M(self):
        objdx = 200
        objdy = 230
        imgdx = 220
        imgdy = 250
        list_pst = [[172, 330], [461, 330], [75, 475], [546, 475]]
        pts1 = np.float32(list_pst) 
        pts2 = np.float32([[imgdx, imgdy], [imgdx + objdx, imgdy], [imgdx, imgdy + objdy], [imgdx + objdx, imgdy + objdy]])
        self.M  = cv2.getPerspectiveTransform(pts1, pts2)
        self.M_inverse = cv2.getPerspectiveTransform(pts2, pts1)
        self.M_inverse_list = self.M_inverse.flatten() #将多维数组扁平化为一维列表
    # 反逆透视
    def point_reverse_perspective(self,point):#point为(x,y)元组，将鸟瞰图中计算的位置还原到实际图像中
        x, y = point
        denom = self.M_inverse_list[6] * x + self.M_inverse_list[7] * y + 1
        x_transformed = (self.M_inverse_list[0] * x + self.M_inverse_list[1] * y + self.M_inverse_list[2]) / denom
        y_transformed = (self.M_inverse_list[3] * x + self.M_inverse_list[4] * y + self.M_inverse_list[5]) / denom
        return (int(x_transformed),int(y_transformed))
    #渐进式调整横向偏移量，实现平滑过渡，从start到end，每次变化量为step
    def interpolate_value(self,start_value, end_value, initial_times, current_times):
        step = (end_value - start_value) / initial_times
        current_value = start_value + step * current_times 
        return int(current_value)
    #反向插值，从end_value到start_value，每次变化量为step
    def interpolate_inv(self,start_value, end_value, initial_times, current_times):
        step = (end_value - start_value) / initial_times
        current_value = end_value - step * current_times
        return int(current_value)
    
    def img_preprocess(self):
        # 降低LAB亮度、中值滤波、透视变换和Canny；最后只保留中央区域并屏蔽蓝锥桶。
        # OpenCV的8位LAB三个通道都存为0～255；这里只把L通道乘0.9。
        if self.img is not None:
            lab_img = cv2.cvtColor(self.img, cv2.COLOR_BGR2LAB)
            lab_img[:,:,0] = lab_img[:,:,0] * 0.9
            self.img = cv2.cvtColor(lab_img, cv2.COLOR_LAB2BGR)

            # 高斯模糊
            # self.img = cv2.GaussianBlur(self.img, (9,9), 0)
            # 中值滤波更合适
            self.img = cv2.medianBlur(self.img, 9)
            self.warp_img = cv2.warpPerspective(self.img,self.M,self.img_size)

            #if self.leftx_mean != None and self.rightx_mean != None:

            # 在鸟瞰图HSV中提取蓝色锥桶，并反转为“非锥桶区域”掩膜。
            warp_img_hsv = cv2.cvtColor(self.warp_img, cv2.COLOR_BGR2HSV)
            blue_mask_white = cv2.inRange(warp_img_hsv, self.bike_args.blue_low,self.bike_args.blue_upper)
            blue_mask_white = cv2.bitwise_not(blue_mask_white)
            kernel = np.ones((3, 3), np.uint8)
            blue_mask_white = cv2.erode(blue_mask_white, kernel, iterations=1)

            # 边缘检测+膨胀强化
            edges = cv2.Canny(self.warp_img, 50, 40, apertureSize=3)
            # 在边缘检测中屏蔽锥桶
            edges = cv2.bitwise_and(edges, edges, mask=blue_mask_white)
            kernel = np.ones((3, 3), np.uint8)
            #膨胀迭代两次
            edges = cv2.dilate(edges, kernel, iterations=2) 
            # 遮罩
            edges_mask = np.zeros((self.img_size[1], self.img_size[0]), dtype=np.uint8)
            cv2.rectangle(edges_mask, (160, 0), (480, 480), 255, thickness=cv2.FILLED)
            #只要中间矩形之内的，其他的变黑遮住
            self.edges = cv2.bitwise_and(edges, edges, mask=edges_mask)

        # if self.leftx_mean != None or self.rightx_mean != None:
        #     light_mask = np.ones((self.img_size[1], self.img_size[0]), dtype=np.uint8)
        #     if self.state == State.center:
        #         cv2.rectangle(light_mask, (self.dynamic_center_x - 50, 0), (self.dynamic_center_x + 50, 480), 0, thickness=cv2.FILLED)
        #         self.edges = cv2.bitwise_and(self.edges, self.edges, mask=light_mask)
            
        #     if self.state == State.left or self.state == State.left_to_center:
        #         cv2.rectangle(light_mask, (100, 0), (self.leftx_mean - 120, 480), 0, thickness=cv2.FILLED)
        #         cv2.rectangle(light_mask, (self.dynamic_center_x - 60, 0), (self.dynamic_center_x, 480), 0, thickness=cv2.FILLED)
        #         self.edges = cv2.bitwise_and(self.edges, self.edges, mask=light_mask)
            
        #     if self.state == State.right or self.state == State.right_to_center:
        #         cv2.rectangle(light_mask, (self.rightx_mean + 120, 0), (540, 480), 0, thickness=cv2.FILLED)
        #         cv2.rectangle(light_mask, (self.dynamic_center_x, 0), (self.dynamic_center_x + 60, 480), 0, thickness=cv2.FILLED)
        #         self.edges = cv2.bitwise_and(self.edges, self.edges, mask=light_mask)


    def img_HoughLines(self):
        # 检测近竖直直线，并由极坐标直线方程求其在self.y处的x坐标。
        #将霍夫检测的直线x坐标清空
        self.line_points_x.clear()
        # lines = cv2.HoughLines(self.edges, 2, np.pi / 180, threshold=200)
        lines = cv2.HoughLines(self.edges, 1, np.pi / 180, threshold=200)
        if lines is not None:
            for line in lines:
                rho, theta = line[0] #原点到直线的垂直距离
                                     #直线法线与x轴正方向的夹角（弧度制）
                theta_degree = np.degrees(theta) #将弧度制转化为角度制
                if theta_degree > 90:
                    theta_degree = 180 - theta_degree
                # theta是法线与x轴夹角；折算后也就是直线偏离竖直方向的角度。
                # 偏离竖直方向超过40度的直线不参与车道线粗定位。
                if np.abs(theta_degree) > 40:
                    continue
                elif np.abs(theta) == 0:
                    b = rho
                    self.line_points_x.append(int(b))
                else:
                    m = -1 / np.tan(theta)
                    b = rho / np.sin(theta)
                    # 由y=m*x+b反解直线在当前检测高度self.y处的x。
                    self.line_points_x.append(int((self.y-b)/m))


    def img_HoughLines_filter(self):#根据霍夫直线检测结果以及当前状态分类检测出的x坐标，并且根据当前不同的状态去求平均值
                                    #这里只判断本步骤是否粗定位成功，最终error_flag由滑动窗口拟合结果决定
        self.left_line_x.clear()
        self.right_line_x.clear()
        self.left_detect_sign = 0
        self.right_detect_sign = 0

        for point_x in self.line_points_x:
            # 如果x坐标位于动态中线左右搜索范围内，则分别归入左右车道线候选。
            if point_x < self.dynamic_center_x and point_x > (self.dynamic_center_x - self.bike_args.find_current_x_delta_x):
                self.left_line_x.append(point_x)
                cv2.circle(self.warp_img, (point_x,self.y), radius=5, color=(255, 255, 255), thickness=-1)
            elif point_x > self.dynamic_center_x and point_x < (self.dynamic_center_x + self.bike_args.find_current_x_delta_x):
                self.right_line_x.append(point_x)
                cv2.circle(self.warp_img, (point_x,self.y), radius=5, color=(255, 255, 255), thickness=-1)

        left_expected = self.state == State.left or self.state == State.left_to_center or self.state == State.center or self.double_line_sign == 1
        right_expected = self.state == State.right or self.state == State.right_to_center or self.state == State.center or self.double_line_sign == 1

        if left_expected and len(self.left_line_x) != 0:
            self.leftx_mean = int(np.mean(self.left_line_x))
            cv2.line(self.warp_img, (self.leftx_mean, 0), (self.leftx_mean, 480), (255, 0, 0), 3)
            self.left_detect_sign = 1

        if right_expected and len(self.right_line_x) != 0:
            self.rightx_mean = int(np.mean(self.right_line_x))
            cv2.line(self.warp_img, (self.rightx_mean, 0), (self.rightx_mean, 480), (255, 0, 0), 3)
            self.right_detect_sign = 1

        # 中线或双线检测时，任意一侧粗定位成功都应给后级滑窗一次恢复机会。
        if left_expected and right_expected:
            return self.left_detect_sign == 1 or self.right_detect_sign == 1
        if left_expected:
            return self.left_detect_sign == 1
        if right_expected:
            return self.right_detect_sign == 1
        return False



    def img_swap_windows(self):
        margin = 35 # 滑动窗宽度
        minpix = 25 # 窗口内最小像素值
        #关键点总结：
        #滑动窗口机制：将图像垂直划分为8个窗口，自下而上逐窗口检测车道线像素
        #动态调整：根据窗口内检测到的像素动态更新车道线位置（leftx_mean/rightx_mean）
        #状态适配：根据当前行驶状态（self.state）决定处理左/右/双侧车道线
        #多项式拟合：使用二次多项式（np.polyfit）拟合车道线曲线
        #坐标转换：将鸟瞰图中的坐标转换回原始图像坐标（point_reverse_perspective）
        #容错处理：通过try-except捕获异常并设置错误标志
        #参数调整：对拟合结果进行微调（+5/-5像素）以优化控制效果
        #这个方法实现了车道线的精确定位和曲线拟合，是车道保持系统的核心算法之一。
        try:
            left_expected = self.state == State.left or self.state == State.center or self.state == State.left_to_center
            right_expected = self.state == State.right or self.state == State.center or self.state == State.right_to_center
            left_lane_inds = []
            right_lane_inds = []
            nwindows = 8
            # 将列高分为八份，每份高度即为窗口高度。
            window_height = np.int32(self.img_size[1] / nwindows)
            nonzero = self.edges.nonzero() #返回所有非零像素的索引，即跑道线索引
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
                    self.left_point_source = self.point_reverse_perspective((_x,self.y))

            if right_expected:
                right_lane_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([], dtype=np.int64)
                rightx = nonzerox[right_lane_inds]
                righty = nonzeroy[right_lane_inds]
                if len(rightx) >= 3:
                    self.right_fit = np.polyfit(righty, rightx, 2)
                    if self.state == State.right or self.state == State.right_to_center:
                        self.right_fit[2] = self.right_fit[2] - 5
                    _x = self.right_fit[0] * self.y ** 2 + self.right_fit[1] * self.y + self.right_fit[2]
                    self.right_point_source = self.point_reverse_perspective((_x,self.y))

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
        #这个方法通过多项式拟合和动态偏移调整，将车道线特征转换为精确的横向位置误差信号，
        # 是整个控制系统中最核心的算法之一。
        if self.error_flag != 1:
            try:
                #当处于左侧行驶或左侧向中心过渡状态时
                if self.state == State.left or self.state == State.left_to_center:
                    # 复制左车道线拟合参数（避免修改原始数据）
                    shifted_left_fit = np.copy(self.left_fit)
                    # 调整拟合参数的常数项（横向偏移）：
                    # 1. 基础偏移量 self.bike_args.shifted_x
                    # 2. 动态偏移量 self.dynamic_shift_x（用于过渡状态）
                    #+线偏移量+过渡状态动态偏移量
                    shifted_left_fit[2] = shifted_left_fit[2] + self.bike_args.shifted_x + self.dynamic_shift_x
                    # self.y用于可视化、反透视和障碍ROI参考。
                    self.x_mean = shifted_left_fit[0] * self.y ** 2 + shifted_left_fit[1] * self.y + shifted_left_fit[2]
                    # self.y1是实际横向控制误差使用的检测高度。
                    self.x_mean1 = shifted_left_fit[0] * self.y1 ** 2 + shifted_left_fit[1] * self.y1 + shifted_left_fit[2]
                    # 计算在底部高度(self.bottom_y)处的x坐标（用于距离计算）
                    bottomx = shifted_left_fit[0] * self.bottom_y ** 2 + shifted_left_fit[1] * self.bottom_y + shifted_left_fit[2]
                    # 计算底部位置与图像中心(320)的水平距离（用于避障判断）
                    #底部横向距离
                    self.bottom_dis = 320 - bottomx
                    print("左侧或者左线向中线过渡")
                    # self.x_mean = self.leftx_mean + self.bike_args.shifted_x + self.dynamic_shift_x
                elif self.state == State.right or self.state == State.right_to_center:
                    shifted_right_fit = np.copy(self.right_fit)
                    shifted_right_fit[2] = shifted_right_fit[2] - self.bike_args.shifted_x - self.dynamic_shift_x
                    self.x_mean = shifted_right_fit[0] * self.y ** 2 + shifted_right_fit[1] * self.y + shifted_right_fit[2]
                    self.x_mean1 = shifted_right_fit[0] * self.y1 ** 2 + shifted_right_fit[1] * self.y1 + shifted_right_fit[2]
                    bottomx = shifted_right_fit[0] * self.bottom_y ** 2 + shifted_right_fit[1] * self.bottom_y + shifted_right_fit[2]
                    self.bottom_dis = bottomx - 320
                    print("右侧或者右线向中线过渡")
                    # self.x_mean = self.rightx_mean - self.bike_args.shifted_x - self.dynamic_shift_x
                else:
                    # 计算左右车道线的中间曲线（平均拟合参数）
                    mid_fit = (self.left_fit+self.right_fit) / 2
                    # 计算中心线在两个检测高度的x坐标
                    self.x_mean = mid_fit[0] * self.y ** 2 + mid_fit[1] * self.y + mid_fit[2]
                    self.x_mean1 = mid_fit[0] * self.y1 ** 2 + mid_fit[1] * self.y1 + mid_fit[2]
                    print("正常模式")
                    # self.x_mean = int((self.leftx_mean + self.rightx_mean)/2)
                # 将目标点坐标转换回原始图像坐标系（用于可视化）
                self.catch_point_source = self.point_reverse_perspective((self.x_mean,self.y))
                # 实际控制一直使用次要检测高度，直接计算该处误差，避免先赋值后立即覆盖。
                self.x_error = self.x_mean1 - 320
                if self.last_x_error != None:
                    self.x_error = int(self.last_x_error * 0.3 + self.x_error * 0.7)
                # 保存当前误差供下一帧使用
                self.last_x_error = self.x_error
                #是否记录误差1是0否
                if self.record_flag:
                    #存储记录的误差
                    self.error_x_save_list.append(self.x_error)              
            except Exception as e:
                self.error_flag = 1
                print(f"img_get_error_x异常: {e}; state={self.state}, task={self.task}, error_flag={self.error_flag}, leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}")


    def img_transition_line_task(self):
        #该方法负责管理车道线过渡状态，主要处理三种场景：

        #从边线到准备过渡：动态调整偏移量，准备进入休息阶段

        #休息阶段：短暂停顿确保系统稳定

        #过渡到中线：平滑完成从边线到中线的切换
        # 只在锥桶避障阶段执行。
        if self.task == TASK_OBSTACLE:
            #边线行驶阶段处理
            #边线行驶后休息阶段标志：未休息0 进入休息1
            if (self.state == State.left or self.state == State.right) and self.side_rest_start_flag == 0:
                # 帧计数器递增
                self.skip_frame_times += 1
                # 外层已限定为锥桶避障阶段，按当前避障流程反向插值计算偏移量。
                self.dynamic_shift_x = self.interpolate_inv(0, self.shift_to_center_x - 10, self.initial_skip_frame_times_deviate, self.skip_frame_times)
                # 过渡完成条件判断（右线需要多1帧，左线少4帧）
                if (self.skip_frame_times > (self.initial_skip_frame_times_deviate -5) and self.state == State.right) or (self.skip_frame_times > (self.initial_skip_frame_times_deviate - 4) and self.state == State.left):
                    # 重置偏移量
                    self.dynamic_shift_x = 0
                    print("img_transition_line:ready_to_rest")
                    self.skip_frame_times = 0
                    # 进入休息阶段
                    self.side_rest_start_flag = 1
            # 休息阶段
            if self.side_rest_start_flag == 1:
                self.y = 370 # 图像y向下增大：临时把检测点下移到更近处
                self.side_rest_time += 1
                if self.side_rest_time >= 50: # 持续50帧（约1.7秒@30fps）
                    self.side_rest_time = 0
                    self.side_rest_start_flag = 0
                    print("rest_done,turn_to_center")
                    # 根据当前状态切换到过渡状态
                    if self.state == State.left:
                            self.state = State.left_to_center
                            print(f"self.state:{self.state}")
                    elif self.state == State.right:
                        self.state = State.right_to_center
                        print(f"self.state:{self.state}")
                    self.y = 270 # 开始回中线时先把检测点上移

                    
            #向中线过渡阶段
            if self.state == State.left_to_center or self.state == State.right_to_center:
                self.skip_frame_times += 1
                self.y -= 4
                if self.y <= 160:
                    self.y = 160

                print(f"中线过渡帧数:{self.skip_frame_times}")
                # 动态偏移量计算（右线过渡使用更小的增量/1.5）
                if self.state == State.right_to_center:
                    self.dynamic_shift_x = self.interpolate_value(0, int(self.shift_to_center_x/ 1.5), self.initial_skip_frame_times_back, self.skip_frame_times)
                else:
                    self.dynamic_shift_x = self.interpolate_value(0, int(self.shift_to_center_x/ 1.2), self.initial_skip_frame_times_back, self.skip_frame_times)
                #如果过渡状态帧数计数器大于帧数阈值/1.5并且右过渡  or  计数器大于帧数阈值/1.5并且左过渡
                if (self.skip_frame_times > self.initial_skip_frame_times_back / 1.5 and self.state == State.right_to_center) or (self.skip_frame_times > self.initial_skip_frame_times_back / 1.5 and self.state == State.left_to_center):
                    #此时开始检测双线，如果检测到，也可以直接打断进入寻中线模式
                    self.double_line_sign = 1
                # 过渡完成条件
                # 达到总帧数或者检测到双线
                if self.skip_frame_times > self.initial_skip_frame_times_back or (abs(self.x_error1)<20 and self.double_line_sign == 1 and self.left_detect_sign == 1 and self.right_detect_sign == 1):
                    # 重置所有参数
                    self.y = 160
                    self.double_line_sign = 0 #是否检测到双线（1是0否）
                    self.left_detect_sign = 0
                    self.right_detect_sign = 0
                    # 在这里切换回中线模式
                    self.state = State.center
                    print(f"self.state:{self.state}")
                    self.dynamic_center_x = 320
                    self.followlanes_only = 1
                    print("back_to_center")
                    self.dynamic_shift_x = 0 # 一定要将这个变量清零
                    #已经避开的障碍物的数量+1
                    self.skip_block_nums += 1
                    
                    # 当前规则只有1个锥桶。保留历史block_nums原值，但不再让三锥桶逻辑
                    # 阻塞正式流程；加速必须等检测到其后的减速带再触发。
                    if self.skip_block_nums == 1 and self.task == TASK_OBSTACLE:
                        self.task = TASK_SPEED_BUMP
                        print(f"self.task:{self.task}")
                    self.skip_frame_times = 0 # 重置帧计数器


    
    # ===== 历史赛制保留代码：以下变道/箭头/斑马线方法不由main_task调用 =====
    # 其中的task数字属于旧赛制，与当前TASK_*编号不兼容，不能混入正式主流程。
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
                        



    def img_dynamic_center_task(self):
        #方法功能概述
        #该方法通过聚类算法动态计算车道中心线位置，主要解决：

        #弯道适应性：在弯曲车道中动态调整中心线
        #噪声过滤：使用K-means聚类消除检测异常值
        #状态适配：根据不同行驶状态采用不同的中心线计算策略
        try:
            if self.state == State.right or self.state == State.right_to_center:
                # 数据收集阶段（缓冲10帧数据）
                if len(self.rightx_mean_list) != 10:
                    if self.error_flag != 1:
                        self.rightx_mean_list.append(self.rightx_mean)
                # 数据处理阶段（缓冲区满时）
                else:
                    # 取后5帧数据（滑动窗口机制）
                    #将缓冲区后5帧数据转为numpy二维数组
                    rightx_mean_data = np.array(self.rightx_mean_list[5:]).reshape(-1,1)
                    # K-means聚类（n_clusters=2）
                    self.kmeans.fit(rightx_mean_data)
                    #标签获取
                    labels = self.kmeans.labels_
                    #函数作用：统计每个类别的样本数
                    #示例输出：[1,4]表示类别0有1个点，类别1有4个点
                    count = np.bincount(labels)
                    # 确保成功分为两类，分别是有效数据和噪声数据
                    if len(count) == 2:
                        if count[0] > count[1]:
                            #选择点数多的类别作为有效数据
                            kmeans_rightx_mean = int(np.mean(rightx_mean_data[labels == 0]))
                        else:
                            kmeans_rightx_mean = int(np.mean(rightx_mean_data[labels == 1]))
                        # 原“< 或 >”条件除恰好相等外恒真，直接表达其实际更新行为。
                        #动态中线x坐标=右x-一半中线距离+13
                        self.dynamic_center_x = kmeans_rightx_mean - self.to_center_x + 13
                    # 清空缓冲区
                    self.rightx_mean_list.clear()
                    
            elif self.state == State.left or self.state == State.left_to_center:
                if len(self.leftx_mean_list) != 10:
                    if self.error_flag != 1:
                        self.leftx_mean_list.append(self.leftx_mean)
                else:
                    leftx_mean_data = np.array(self.leftx_mean_list[5:]).reshape(-1,1)
                    self.kmeans.fit(leftx_mean_data)
                    labels = self.kmeans.labels_
                    count = np.bincount(labels)
                    if len(count) == 2:
                        if count[0] > count[1]:
                            kmeans_leftx_mean = int(np.mean(leftx_mean_data[labels == 0]))
                        else:
                            kmeans_leftx_mean = int(np.mean(leftx_mean_data[labels == 1]))
                        # 与右侧分支一致，去掉除相等外恒真的条件。
                        self.dynamic_center_x = kmeans_leftx_mean + self.to_center_x - 13
                    self.leftx_mean_list.clear()  
            else:
                # 默认图像中心
                self.dynamic_center_x = 320

        except Exception as e:
            print(f"img_dynamic_center_task异常: {e}; state={self.state}, task={self.task}, error_flag={self.error_flag}, leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}")


    def serial_send_x(self):
        #该方法将横向误差转换为串口控制指令，核心功能：

        #误差信号预处理：多级动态增益调整

        #安全限幅：输出值边界保护

        #协议封装：按照特定格式打包数据

        #实时发送：通过串口下发执行指令
        if (self.error_flag != 1 and not self.waiting_for_green and
                self.task != TASK_FINISHED):
            # 误差反相+基础增益，摄像头坐标系与车辆运动坐标系相反（左负右正 → 左正右负）
            self.x_error1 = self.x_error * (-1.3)
            self.x_error1 = int(self.x_error1)

            if self.followlanes_only == 1: # 纯循迹模式
                self.x_error1 *= 1.3  # 较低增益保证平稳
                self.x_error1 = int(self.x_error1)
            else: # 避障/变道模式
                self.x_error1 *= 1.4  # 较高增益提升响应
                self.x_error1 = int(self.x_error1)

            if self.x_error1 < 0: # 负向控制量补偿
                self.x_error1 = int(self.x_error1 * 1.15)
            elif self.x_error1 > 0: # 正向控制量补偿
                #车辆左右转向机构可能存在不对称特性（如舵机安装角度、轮胎磨损等）
                self.x_error1 = int(self.x_error1 * 1.3) 

            if self.x_error1 <= -60: # 负向最大限幅
                self.x_error1 = -60
            elif self.x_error1 >= 50: # 正向最大限幅
                self.x_error1 = 50
            if self.x_error_last ==100:
                self.x_error_last=self.x_error1
            elif abs(self.x_error1 - self.x_error_last) >5:
                if self.x_error1 > self.x_error_last:
                    self.x_error1 = self.x_error_last +5
                else:
                    self.x_error1 = self.x_error_last -5
            self.x_error_last=self.x_error1
            #print(self.x_error1)
            #参数：格式大端序+4字节，帧头，指令类型，高字节，低字节
            # [0xA5][0x00][HIGH][LOW]  
            # 0xA5：帧起始标志  
            # 0x00：转向控制指令  
            # HIGH/LOW：16位有符号整型（补码表示）
            # !BBBB：按网络字节序发送4个无符号字节。
            # 将有符号控制量的16位补码拆成高8位和低8位。
            print("x_error1:",self.x_error1)
            error_x_packdata = struct.pack("!BBBB",0xA5,0x00,(self.x_error1 >> 8) & 0xFF,self.x_error1 & 0xFF)
            self.ser.write(error_x_packdata) # 发送
            self.ser.flushOutput() # 立即生效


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

    def img_traffic_light_detect(self):
        """在原图全幅按HSV轮廓面积返回最明显的红灯或绿灯。"""
        if self.img is None:
            return TRAFFIC_LIGHT_NONE

        try:
            traffic_hsv = cv2.cvtColor(self.img, cv2.COLOR_BGR2HSV)
            red_mask1 = cv2.inRange(traffic_hsv, self.bike_args.red_low1, self.bike_args.red_up1)
            red_mask2 = cv2.inRange(traffic_hsv, self.bike_args.red_low2, self.bike_args.red_up2)
            red_mask = cv2.bitwise_or(red_mask1, red_mask2)
            green_mask = cv2.inRange(traffic_hsv, self.bike_args.green_low, self.bike_args.green_upper)

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)
            red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
            green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_OPEN, kernel)
            green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)

            def max_contour_area(mask):
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
        """巡线阶段确认红灯停车；停车阶段确认绿灯后通知控制端启动。"""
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
        print(f"self.task:{self.task}")
        return True
    

    def main_task(self):
        ret, self.img = cap.read() # 1. 从摄像头捕获图像帧
        if not ret or self.img is None:
            print("摄像头获取图像帧失败")
            return False
        
        # - 降低亮度(LAB空间调整)
        # - 中值滤波去噪
        # - 透视变换(生成鸟瞰图)
        # - 边缘检测(Canny)
        # - 创建锥桶屏蔽区域
        # 在亮度处理前识别信号灯，保留原始颜色；红灯确认后本帧不会再发送转向包。
        self.traffic_light_detect_task() # 2. 红灯停车、绿灯启动
        self.img_preprocess() # 3.图像预处理
        # - 检测图像中的直线
        # - 过滤偏离竖直方向超过40°的线
        # - 计算直线在检测高度(y)的x坐标
        self.img_HoughLines()   # 4. 霍夫变换初步检测车道线
        # 霍夫检测初
        # - 将检测点分为左右车道线
        # - 基于当前状态过滤无效点
        # - 计算左右车道线的平均位置
        hough_found = self.img_HoughLines_filter()  # 5. 过滤霍夫检测结果
        # Hough只是粗定位。只有本帧粗定位失败时才从图像底部重新捕获，
        # 避免fallback覆盖正常Hough结果，也避免一帧失败锁死后续滑窗。
        if not hough_found:
            hough_found = self.img_find_current_x()
        # - 在鸟瞰图上划分多个窗口
        # - 沿车道线方向追踪像素点
        # - 使用多项式拟合车道线曲线
        # - 将结果转换回原始图像坐标   
        if hough_found:
            self.img_swap_windows()  # 6. 滑动窗口法精确定位车道线
        else:
            self.error_flag = 1
            print(f"粗定位与重捕获均失败: state={self.state}, task={self.task}")


        # - 根据当前状态计算目标路径
        # - 计算车辆中心与目标路径的偏差
        # - 应用滤波平滑误差信号
        self.img_get_error_x() # 7. 计算横向偏差(error_x)
        # 过滤结果+逻辑判断 获取error_x
        # - 将误差转换为转向控制量 
        # - 根据普通循迹/避障模式调整增益
        # - 打包数据并通过串口发送
        self.serial_send_x()    # 8. 通过串口发送控制指令
        # - 检测蓝色锥桶障碍物
        # - 确定障碍物位置(左/右)
        # - 触发避障路径规划
        self.detect_block_task()    # 9. 障碍物检测与避障

        # - 在弯道中动态调整中心线
        # - 使用K-means聚类过滤噪声
        self.img_dynamic_center_task() # 10. 动态中心线计算
        # - 管理从边线到中线的过渡
        # - 动态调整偏移量
        # - 状态切换控制
        self.img_transition_line_task() # 11. 车道线过渡处理
        # 当前规则没有斑马线、箭头识别与跨车道变道，这些历史函数保留但不进入正式主流程。
        self.speed_bump_detect_task() # 12. 减速带检测后发送减速指令
        speed_bump_recovered = self.speed_bump_recovery_task() # 13. 非阻塞计时，到时发送加速指令
        if not speed_bump_recovered:
            # 加速包发出的同一帧不检查终点，避免连续发送互相冲突的加速/停车指令。
            self.stop_line_detect_task() # 14. 终点黄色停车线
        return self.error_flag != 1

    def img_find_current_x(self):
        # Hough失败后，从图像真正的底部区域重新捕获左右车道线。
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
            # np.resize会重复原数组并制造假边缘；这里明确补零，仅用于满足三列分组。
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
    #用于检测和处理路径上的障碍物（蓝色锥桶）
    def detect_block_task(self):
        if self.task == TASK_OBSTACLE:
            self.block_detect_times += 1
            if self.block_detect_times >= 1:
                
                if self.state == State.center and self.error_flag != 1:
                    if self.left_point_source is None or self.right_point_source is None:
                        return
                    #元组的第一个元素为x坐标
                    block_detect_leftx = self.left_point_source[0] + 14
                    block_detect_rightx = self.right_point_source[0] - 100
                    #在图像上绘制两条灰色垂直线
                    #分别标记检测区域的左右边界
                    cv2.line(self.img, (block_detect_leftx, 0), (block_detect_leftx, 480), (125, 125, 125), 3)
                    cv2.line(self.img, (block_detect_rightx, 0), (block_detect_rightx, 480), (125, 125, 125), 3)
                    try:
                        if block_detect_rightx > block_detect_leftx:
                            detect_center = int((block_detect_leftx + block_detect_rightx)/2)
                            cv2.circle(self.img, (detect_center,self.y), radius=5, color=(0, 0, 255), thickness=-1)
                            #障碍物检测纵坐标-检测高度：障碍物检测纵坐标，左x：右x
                            block_detect_image = self.img[self.bike_args.block_detect_y - self.bike_args.block_detect_delta_y:self.bike_args.block_detect_y,int(block_detect_leftx):int(block_detect_rightx)]
                            
                            block_hsv_img = cv2.cvtColor(block_detect_image, cv2.COLOR_BGR2HSV)
                            blue_mask = cv2.inRange(block_hsv_img, self.bike_args.blue_low,self.bike_args.blue_upper)
                            # kernel = np.ones((3, 3), np.uint8)
                            # blue_mask = cv2.erode(blue_mask, kernel, iterations=1)
                            # blue_mask = cv2.dilate(blue_mask, kernel, iterations=1) 
                            # cv2.imshow('blue_mask',blue_mask)
                            # self.show_image(blue_mask,1)
                            block_nonzero = blue_mask.nonzero()
                            block_nonzerox = np.array(block_nonzero[1])
                            if block_nonzerox.size != 0:
                                block_meanx = np.int32(np.mean(block_nonzerox))
                                #只提取外侧轮廓
                                contours, hierarchy = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                                block_list = []
                                #在蓝色掩膜上查找所有外部轮廓
                                
                                for item in contours:
                                    x, y, w, h = cv2.boundingRect(item)
                                    #过滤条件：
                                    # 高度小于block_h_upper（最小高度门槛）的轮廓会被过滤
                                    #宽度小于 13 像素
                                    if h < self.bike_args.block_h_upper or w < 13:
                                        continue
                                    else:
                                        block_list.append((x,y,w,h))
                                if (len(block_list) == 1):
                                    x, y, w, h = block_list[0]
                                    # 用蓝色像素均值相对ROI中心的位置判断锥桶在左侧还是右侧。
                                    if (block_detect_leftx + block_meanx < detect_center):
                                        block_state = State.left
                                    # if (block_detect_leftx + x + w/2 < detect_center):
                                    #     block_state = State.left
                                    else:
                                        block_state = State.right
                                    
                                    if block_state == self.last_block_state:
                                        self.catch_block_times += 1
                                        if self.catch_block_times >= 2:
                                            #shift_to_center_x：计算需要移动的中心偏移量，基于左右基准点的平均值减去预设偏移量
                                            #to_center_x：计算目标中心位置，在偏移量基础上加回预设偏移量
                                            self.shift_to_center_x = int((self.rightx_mean-self.leftx_mean)/2) - self.bike_args.shifted_x
                                            self.to_center_x = self.shift_to_center_x + self.bike_args.shifted_x
                    

                                            # 锥桶接近中线 避障线偏移要少一些 更加靠近边线
                                            if abs(block_detect_leftx+block_meanx-detect_center) < 10:
                                                self.bike_args.shifted_x = 13
                                            # 锥桶靠边 避障线偏移多一些
                                            else:
                                                self.bike_args.shifted_x = 15
                                            if self.skip_block_nums==0:
                                                self.ser.write(self.bike_args.block_avoid_data)
                                                self.ser.flushOutput()
                                                print(f"减速！！！")
                                                
                                            # self.record_flag = 1
                                            if block_state == State.left:
                                                self.state = State.right
                                                print(f"躲避到self.state:{self.state}")
                                            elif block_state == State.right:
                                                self.state = State.left
                                                print(f"躲避到self.state:{self.state}")
                                            #同一方向障碍物连续检测次数
                                            self.catch_block_times = 0
                                            #1是0否跟踪车道线
                                            self.followlanes_only = 0
                                            if self.state == State.right:
                                                print("detect:ready_to_right")
                                            elif self.state == State.left:
                                                print("detect:ready_to_left")
                                            
                                        
                                            self.last_block_state = State.center
                                            #逻辑执行计数器置零
                                            self.block_detect_times = 0
                                    else:
                                        #同一方向连续检测次数置零
                                        self.catch_block_times = 0
                                        self.last_block_state = block_state
                    except Exception as e:
                        print(f"detect_block_task异常: {e}; state={self.state}, task={self.task}, error_flag={self.error_flag}, leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}")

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


    def img_yellow_line_detect(self):
        # 减速带与终点线按规则先后出现，因此复用原停车线检测参数识别黄色横向目标，
        # 黄色HSV、底部ROI和Hough阈值均沿用原代码，仍需实车标定。
        if (self.img is None or self.state != State.center or self.error_flag == 1 or
                self.left_point_source is None or self.right_point_source is None):
            return False

        try:
            stop_line_detect_leftx = max(0, self.left_point_source[0] - 20)
            stop_line_detect_rightx = min(self.img.shape[1], self.right_point_source[0] + 20)
            if stop_line_detect_rightx <= stop_line_detect_leftx:
                return False
            stop_line_detect_image = self.img[
                self.bike_args.stop_line1_detect_y:self.img.shape[0],
                stop_line_detect_leftx:stop_line_detect_rightx,
            ]
            if stop_line_detect_image.size == 0:
                return False
            stop_line_hsv_img = cv2.cvtColor(stop_line_detect_image, cv2.COLOR_BGR2HSV)
            yellow_mask = cv2.inRange(stop_line_hsv_img, self.bike_args.yellow_low,self.bike_args.yellow_upper)
            yellow_lines = cv2.HoughLinesP(yellow_mask,1,np.pi / 180,140,115,10)
            return yellow_lines is not None and len(yellow_lines) >= 1
        except Exception as e:
            print(f"img_yellow_line_detect异常: {e}; state={self.state}, task={self.task}, error_flag={self.error_flag}, leftx_mean={self.leftx_mean}, rightx_mean={self.rightx_mean}")
        return False

    def build_debug_frame(self):
        # 所有绘图都在副本上进行，不能污染正式视觉链路使用的原图、warp和edges。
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
        for lane_fit, color in ((self.left_fit, (255, 0, 0)), (self.right_fit, (0, 255, 255))):
            if lane_fit is None:
                continue
            fitx = lane_fit[0] * ploty ** 2 + lane_fit[1] * ploty + lane_fit[2]
            valid = (fitx >= 0) & (fitx < image_width)
            lane_points = np.column_stack((fitx[valid], ploty[valid])).astype(np.int32)
            if len(lane_points) >= 2:
                cv2.polylines(warp_debug, [lane_points.reshape(-1, 1, 2)], False, color, 2)

        for frame, label in ((img_debug, "self.img"), (warp_debug, "self.warp_img"), (edges_debug, "self.edges")):
            cv2.putText(frame, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        debug_frame = np.hstack((img_debug, warp_debug, edges_debug))
        state_name = self.state.name if isinstance(self.state, State) else str(self.state)
        status_text = (
            f"state={state_name} task={self.task} error_flag={self.error_flag} "
            f"x_error={self.x_error} leftx_mean={self.leftx_mean} rightx_mean={self.rightx_mean}"
        )
        cv2.putText(debug_frame, status_text, (10, image_height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        return debug_frame

    def update_debug_stream(self):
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
            self.debug_stream_server = ThreadingHTTPServer(("127.0.0.1", port), DebugStreamHandler)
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
        debug_frame = self.build_debug_frame()
        return cv2.imwrite(file_path, debug_frame)

    def speed_bump_detect_task(self):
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

    # 当前规则中终点线是减速带之后遇到的下一处黄色横向目标。
    def stop_line_detect_task(self):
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
                self.task = TASK_FINISHED # 停车指令已发送，防止每帧重复发送
                print(f"self.task:{self.task}")
                return True
        return False
    

if __name__ == "__main__":
    bike = Bike_class()
    while True:
        bike.main_task()
