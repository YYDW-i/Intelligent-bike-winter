import struct

import numpy as np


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

        self.yellow_low_stop = np.array([20, 20, 200])   #中午的停车线
        self.yellow_upper_stop = np.array([50, 100, 255])   #中午的停车线

        self.red_low1 = np.array([0,200,220])
        self.red_up1  = np.array([10,255,255])

        self.red_low2 = np.array([160,200,220])
        self.red_up2  = np.array([180,255,255])
        
        self.green_low = np.array([50,120,220])
        self.green_upper = np.array([80,255,255])
 
        #self.black_low = np.array([100,110,50])      #中午的黑色（红绿灯）
        #self.black_upper = np.array([110,200,150])   #中午的黑色（红绿灯）

        self.black_low = np.array([80,80,35])
        self.black_upper = np.array([120,200,150])

        # 红绿灯检测；以下数值均为待实车标定的初值
        self.traffic_light_min_area = 100

        #self.traffic_time_black_area = 350     #中午的红绿灯黑色阈值
        self.traffic_time_black_area = 350      #下午晚的红绿灯黑色阈值

        #self.stop_yellow_area = 0.09   # 中午的停车线面积阈值
        self.stop_yellow_area = 1       # 下午晚的停车线面积阈值
 
        self.traffic_light_confirm_frames = 2

        # 巡线参数
        self.find_current_x_delta_x = 200  # 动态中心左右两侧的粗搜索半宽
        self.shifted_x = 17  # 跟随单侧边线时的基础横向偏移

        # 锥桶检测参数
        self.block_detect_y = 160
        self.block_detect_delta_y = 50  # ROI纵向范围为[100, 180)
        self.block_h_upper = 20  # 锥桶轮廓最小高度

        # 减速带和停止线共用的黄色横线检测参数
        self.stop_line1_detect_y = 250

        # 减速带检测参数
        self.horizontal_line_hough_threshold = 140  
        self.horizontal_line_min_length = 115
        self.horizontal_line_max_gap = 10

        # 停止线检测参数
        self.horizontal_stopline_hough_threshold = 100  #投票阈值
        self.horizontal_stopline_min_length = 100  #检测到的直线至少多长
        self.horizontal_stopline_max_gap = 20   #允许线段断开多远

        # 减速带提取参数
        self.horizontal_line_min_span = 50
        self.horizontal_line_max_angle_deg = 15

        # 停止线提取参数
        self.horizontal_stopline_min_span = 50   #最小跨度
        self.horizontal_stopline_max_angle_deg = 10   #最大角度偏差

        #检测重复帧数
        self.yellow_line_confirm_frames = 2

        # 下位机数据包；复用关系必须在联调时与控制端确认
        self.block_avoid_data = struct.pack("!BB", 0xA5, 0x01)  #减速指令
        self.stop_line = struct.pack("!BB", 0xA5, 0x05)         #停车指令
        self.speedup_data = struct.pack("!BB", 0xA5, 0x04)      #加速指令
        self.crosswalk_data = struct.pack("!BB", 0xA5, 0x05)    # 仅供旧斑马线代码使用
        self.traffic_light_start_data = struct.pack("!BB", 0xA5, 0x02)      # 仅供旧红绿灯起步使用
        self.block_speedup_data = struct.pack("!BB", 0xA5, 0x03)    # 仅供锥桶避障加速使用

        self.traffic_light_stop_data = self.stop_line          #红绿灯看到红灯后停车

        self.speed_bump_slowdown_data = self.block_avoid_data  #看到减速带减速（规则规定不减速）
        self.speed_bump_slowdown_seconds = 5.0                #看到减速带后持续时间（默认10s后加速）

        self.change_road_difx = 20  # 仅供旧变道代码使用
