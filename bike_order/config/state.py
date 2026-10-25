from enum import Enum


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
