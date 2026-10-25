# bike_order

这是 `../bike_task.py` 的结构拆分版本。原文件保持不变，新版不导入或执行原版 `bike_task.py`。

只添加模块导入、包初始化文件和直接运行入口所需的导入路径设置；原有函数体、参数、变量名、类名、常量值、注释与主循环调用顺序全部保留。`Bike_class` 仍在 `main_task.py` 中，通过类内导入组装原有方法；`__init__` 和 `main_task` 保持在类中。

## 目录

```text
bike_order/
├── main_task.py       # Bike_class、原始初始化、逐帧 main_task 和运行入口
├── config/            # Bike_args、State 和任务/灯色常量
├── lane_following/    # 图像预处理、Hough、滑窗、拟合、动态中心与误差
├── traffic_light/     # 红绿灯识别与计时逻辑
├── obstacle/          # 锥桶检测、避障过渡与回中线判断
├── speed_bump/        # 黄色横线与减速带检测
├── sprint/            # 减速带后计时和加速
├── stop_line/         # 停车线检测及停车任务
├── perspective/       # 透视矩阵、反投影、标定及切换
├── serial_control/    # serial_send_x
├── debug/             # 调试日志、图像、像素读取与 HTTP 视频流
├── legacy_tasks/      # 原有箭头、变道、斑马线等旧流程函数
└── utilities/         # 原有插值与横线几何判断函数
```

除调试服务外，每个方法使用原名称单独存放为同名 `.py` 文件。调试日志与 HTTP 流方法共同放在 `debug/debug_stream.py` 中，以保持 `debug_log_sequence` 等共享日志状态的原有读写关系，避免跨模块导入整数后得到过期序号。`@staticmethod` 保持原样。

## 运行

在项目根目录运行以下任一命令（依赖与硬件要求同原版）：

```bash
python -m bike_order.main_task
python bike_order/main_task.py
```

也可以在 `bike_order` 目录运行 `python main_task.py`。

比赛/调试模式仍由 `main_task.py` 中的原变量 `task_or_debug` 控制；现场参数在 `config/bike_args.py` 中的原类 `Bike_args`。当前默认值、初始任务及原有启停逻辑均照搬原版。

## 资源路径

原代码通过 `Path(__file__).resolve().with_name(...)` 查找资源，该表达式没有改动。因此从项目原资源原样复制：

- `../perspective_M.npy` → `perspective/perspective_M.npy`
- `../debug_overlay.html` → `debug/debug_overlay.html`

新版透视标定写入新版 `perspective/perspective_M.npy`；原版资源不受影响。`logs/` 仍按原代码相对于运行时工作目录创建。

## 来源索引

下表行号对应拆分时的原版 `bike_task.py`。

| 原名称 | 原文件行号 | 新位置 |
| --- | --- | --- |
| `State` 与任务/灯色常量 | 84 | `config/state.py` |
| `Bike_args` | 106 | `config/bike_args.py` |
| `debug_print` | 42 | `debug/debug_stream.py` |
| `debug_print_rate_limited` | 73 | `debug/debug_stream.py` |
| `Bike_class.__init__` | 201 | `main_task.py` |
| `Bike_class.get_warp_M` | 364 | `perspective/get_warp_M.py` |
| `Bike_class.point_reverse_perspective` | 393 | `perspective/point_reverse_perspective.py` |
| `Bike_class.interpolate_value` | 409 | `utilities/interpolate_value.py` |
| `Bike_class.interpolate_inv` | 418 | `utilities/interpolate_inv.py` |
| `Bike_class._reset_tracking_after_perspective` | 427 | `perspective/_reset_tracking_after_perspective.py` |
| `Bike_class._apply_pending_perspective` | 467 | `perspective/_apply_pending_perspective.py` |
| `Bike_class._select_hough_x` | 483 | `lane_following/_select_hough_x.py` |
| `Bike_class._fit_lane_curve` | 505 | `lane_following/_fit_lane_curve.py` |
| `Bike_class._update_lane_width` | 565 | `lane_following/_update_lane_width.py` |
| `Bike_class._invalidate_lane_observation` | 592 | `lane_following/_invalidate_lane_observation.py` |
| `Bike_class.img_preprocess` | 612 | `lane_following/img_preprocess.py` |
| `Bike_class.img_HoughLines` | 697 | `lane_following/img_HoughLines.py` |
| `Bike_class.img_HoughLines_filter` | 719 | `lane_following/img_HoughLines_filter.py` |
| `Bike_class.img_swap_windows` | 798 | `lane_following/img_swap_windows.py` |
| `Bike_class.img_get_error_x` | 1023 | `lane_following/img_get_error_x.py` |
| `Bike_class.img_transition_line_task` | 1145 | `obstacle/img_transition_line_task.py` |
| `Bike_class.get_to_another_road_task` | 1275 | `legacy_tasks/get_to_another_road_task.py` |
| `Bike_class.img_dynamic_center_task` | 1322 | `lane_following/img_dynamic_center_task.py` |
| `Bike_class.serial_send_x` | 1385 | `serial_control/serial_send_x.py` |
| `Bike_class.arrow_detect_task` | 1438 | `legacy_tasks/arrow_detect_task.py` |
| `Bike_class.change_road_detect_task` | 1472 | `legacy_tasks/change_road_detect_task.py` |
| `Bike_class.crosswalk_detect_task` | 1571 | `legacy_tasks/crosswalk_detect_task.py` |
| `Bike_class.img_traffic_light_detect` | 1660 | `traffic_light/img_traffic_light_detect.py` |
| `Bike_class.img_traffic_light_detect_time` | 1711 | `traffic_light/img_traffic_light_detect_time.py` |
| `Bike_class.traffic_light_detect_task` | 1749 | `traffic_light/traffic_light_detect_task.py` |
| `Bike_class.traffic_light_detect_time` | 1796 | `traffic_light/traffic_light_detect_time.py` |
| `Bike_class.main_task` | 1841 | `main_task.py` |
| `Bike_class.img_find_current_x` | 1883 | `lane_following/img_find_current_x.py` |
| `Bike_class.detect_block_task` | 1919 | `obstacle/detect_block_task.py` |
| `Bike_class.get_back_center_flag` | 2047 | `obstacle/get_back_center_flag.py` |
| `Bike_class._has_horizontal_line` | 2072 | `utilities/_has_horizontal_line.py` |
| `Bike_class.img_yellow_line_detect` | 2092 | `speed_bump/img_yellow_line_detect.py` |
| `Bike_class.img_stop_line_detect` | 2181 | `stop_line/img_stop_line_detect.py` |
| `Bike_class.build_debug_views` | 2309 | `debug/build_debug_views.py` |
| `Bike_class.build_debug_frame` | 2487 | `debug/build_debug_frame.py` |
| `Bike_class.get_debug_pixel` | 2491 | `debug/get_debug_pixel.py` |
| `Bike_class.update_debug_stream` | 2545 | `debug/debug_stream.py` |
| `Bike_class.start_debug_stream` | 2589 | `debug/debug_stream.py` |
| `Bike_class._start_debug_stream` | 2594 | `debug/debug_stream.py` |
| `Bike_class.stop_debug_stream` | 2924 | `debug/debug_stream.py` |
| `Bike_class._stop_debug_stream` | 2929 | `debug/debug_stream.py` |
| `Bike_class.order_perspective_points` | 2947 | `perspective/order_perspective_points.py` |
| `Bike_class.set_perspective` | 2981 | `perspective/set_perspective.py` |
| `Bike_class.save_debug_frame` | 3012 | `debug/save_debug_frame.py` |
| `Bike_class.speed_bump_detect_task` | 3017 | `speed_bump/speed_bump_detect_task.py` |
| `Bike_class.speed_bump_recovery_task` | 3040 | `sprint/speed_bump_recovery_task.py` |
| `Bike_class.stop_line_detect_task` | 3065 | `stop_line/stop_line_detect_task.py` |

拆分来源文件的 SHA-256：`3c4c02824b62365ce3c1abbc8a877b9518785370820663d9e684134e1d5e7396`。

## 验证结果

- 58 个 Python 文件语法检查通过。
- 48 个原有方法、2 个日志函数及 `State`、`Bike_args` 的语法树逐项一致；除移出类所需的缩进变化，函数源码一致。原全局赋值、静态方法装饰器、局部变量名、参数及运行入口也保持一致。
- 复用现有测试比较原版和新版：47 项结果一致，均为 40 项通过、5 项错误、1 项失败、1 项跳过。原版已有的问题没有在此次拆分中修复。
- 包导入、从项目根目录或 `bike_order` 目录直接运行脚本时的导入均已验证。摄像头与串口使用替身，没有启动实车控制循环。
- 完整 HTTP 回环测试受当前 Windows 沙箱的网络权限限制；另以内存请求验证了实际调试网页读取、HTTP 日志接口和日志序号共享。
- 原版 `bike_task.py` 无差异，两份配套资源与原资源字节一致。
