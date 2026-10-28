# 可选的 YOLO 红绿灯方案

原版 `bike_task.py` 和拆分版 `bike_order/main_task.py` 的 `Bike_class` 都新增以下方法：

- `init_traffic_light_yolo(...)`：在选择此方案时加载一次本地检测权重。
- `img_traffic_light_detect_yolo()`：仿照各自的 `img_traffic_light_detect_time()`，在相同 ROI 内用 YOLO 检测灯体，返回原有的无目标/检测到灯体信号。
- `traffic_light_detect_task_yolo()`：复制各自的 `traffic_light_detect_time()`，仅将图像检测调用换成 YOLO 方法；连续确认后停车，等待满 11 秒启动。

原有函数、初始化参数和 `main_task()` 的调用均未改动，默认仍运行现有计时方案。新增方法不会自动启用。

## 权重与依赖

项目现在附带可直接本地加载的 **YOLOv8n 红绿灯专用权重**，来源为 [Syazvinski 的红绿灯颜色识别项目](https://github.com/Syazvinski/Traffic-Light-Detection-Color-Classification)。

| 文件（相对于项目根目录） | 用途 | 大小 |
| --- | --- | --- |
| `weights/traffic_light_yolov8n.pt` | 原始 PyTorch 权重，现有 YOLO 接口优先使用此文件 | 6,226,158 字节 |
| `weights/traffic_light_yolov8n.onnx` | CPU 的可选 ONNX Runtime 方案，FP32、固定 640×640 输入 | 12,240,746 字节 |
| `weights/traffic_light_models.json` | 来源、导出参数、类别与两个文件的 SHA-256 | 文本清单 |

两个模型的类别均为 `0=red`、`1=green`、`2=off`、`3=yellow`。YOLO 计时方案使用这四类检测灯体的存在，在原 ROI 内检出任意一个符合置信度要求的红绿灯目标，便立即返回 `TRAFFIC_LIGHT_RED`，不再计算或判断检测框面积；这里的 `RED` 沿用原计时函数的接口含义，不代表当前实际灯色。启动由停车后的计时决定。原模型训练代码、权重与本项目来源不同，上游仓库未声明 LICENSE，模型的来源信息如实保存在清单中。

在工控机**出车前**准备 Python 依赖；下面的安装命令需要联网，只需提前完成：

```bash
python3 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python3 -m pip install -r requirements-yolo-cpu.txt
```

模型文件已提前下载/导出，不需要在工控机再次下载或导出。将项目和 `weights/` 一起复制到工控机即可。这里附带的是模型文件；没有将各 Ubuntu/Python 版本的依赖安装包一并打包。

启动使用 YOLO 的进程前，关闭 Ultralytics 自动安装及在线状态检查：

```bash
export YOLO_AUTOINSTALL=False
export YOLO_OFFLINE=True
```

以下离线自检是可选工具，可在安装、搬运模型后或更换环境时运行。比赛时不需要运行它，`bike_task.py` 也没有调用或导入此脚本。在项目根目录执行（脚本禁止网络连接，不打开摄像头或串口）：

```bash
python3 tools/check_traffic_light_yolo.py
python3 tools/check_traffic_light_yolo.py --model weights/traffic_light_yolov8n.onnx
# CPU上可另外测量PT模型在320输入时的耗时
python3 tools/check_traffic_light_yolo.py --imgsz 320
# 可选：用本地拍摄的红绿灯照片测试，代替默认的空白图
python3 tools/check_traffic_light_yolo.py --image /path/to/traffic_light.jpg
```

自检会先核对 SHA-256 与类别，再完成预热和重复推理，打印当前设备上的处理时间。空白图自检只证明模型能加载并执行推理，不代表比赛现场的识别准确率。

## 后续手动选择

比赛仍可只执行 `python3 bike_task.py`。当前 `main_task()` 仍选择原来的 `self.traffic_light_detect_time()`，因此直接运行当前文件仍使用原 HSV 计时方案。若选择新增的 YOLO 计时方案，需在程序中完成下面的一次性初始化，并选择对应任务调用；自检脚本不能代替这些设置。

对已创建的自行车对象，在运行入口的 `bike = Bike_class()` 之后、进入 `while True` 之前加载并预热一次。比赛模式和调试模式各有一个对象创建位置，在实际使用的分支添加即可：

```python
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(4)  # 在开始行驶前设置，按工控机CPU实测调整
bike.init_traffic_light_yolo(
    Path(__file__).resolve().parent / "weights/traffic_light_yolov8n.pt",
    # 也可将上一行换成weights/traffic_light_yolov8n.onnx
    red_class_name="red",
    green_class_name="green",
    conf=0.5,
    imgsz=640,
    device="cpu",
)
bike.traffic_light_yolo_model.predict(
    source=np.zeros((480, 640, 3), dtype=np.uint8),
    **bike.traffic_light_yolo_predict_args,
)
```

上面的模型路径写法用于 `bike_task.py`，相对于脚本位置查找权重，因此不依赖启动目录；使用拆分版时应指定项目根目录下权重的绝对路径。预热在车开始跑之前进行，避免首次推理的初始化耗时落到行驶循环中。ONNX 文件输入固定为 640×640，应保持 `imgsz=640`；截取的 ROI 会由 Ultralytics 等比例缩放并补边。

本机通过现有接口测试时，ONNX Runtime 的默认线程配置比 PT 更慢，因此先使用 `.pt`，再依据工控机自检结果选择格式。PT 可试 `imgsz=320` 降低计算量，但需要重新验证远处小灯的检出效果。未测量工控机前不承诺实时帧率。

选择 YOLO 时，在 `main_task()` 原有每帧红绿灯任务位置，将 `self.traffic_light_detect_time()` 这一处调用选择为以下调用，每帧只执行一种红绿灯任务：

```python
self.traffic_light_detect_task_yolo()
```

该位置应保持在摄像头成功读取 `self.img` 之后、`img_preprocess()` 之前。本次代码保留原来的默认选择；新任务与原任务一样，仅在 `self.task == TASK_TRAFFIC_LIGHT` 时执行。当前初始化的任务是 `TASK_STOP_LINE`；要从红绿灯阶段开始比赛，应自行选择 `TASK_TRAFFIC_LIGHT`。

## 保留的行为

- ROI 沿用各自 `img_traffic_light_detect_time()`：原版为 `self.img[100:300, 400:图像右边界]`，拆分版为 `self.img[100:300, 320:图像右边界]`，保留两版源码原有差异。
- 在 ROI 内检出任意一个符合类别和置信度要求的红绿灯目标，立即返回 `TRAFFIC_LIGHT_RED`；未检出返回 `TRAFFIC_LIGHT_NONE`。
- YOLO 版本不读取 `traffic_time_black_area` 或 `traffic_light_min_area`，不计算检测框面积，也不按框大小筛选目标；这两个面积参数仍供原 HSV 方法使用。
- 连续帧确认、停车、等待标志、计时启动、串口数据和任务切换，均复制自对应版本的 `traffic_light_detect_time()`。
- 两版都在停车后满足 `>= 10+1` 秒时启动，沿用原计时方案；停车等待期间不再执行 YOLO 检测，不需要观察到绿灯。
- 无图像、ROI 为空、无目标或推理异常时返回 `TRAFFIC_LIGHT_NONE`；推理异常沿用原方案的日志处理。
- 依赖仅在显式初始化时导入，模型在逐帧检测时复用；不会自动下载权重，也不自动切回 HSV。

使用推理替身验证两版检测接口和启停流程，无需摄像头、串口或真实权重：

```bash
python3 -m unittest discover -s tests -p test_traffic_light_yolo.py
```

两份真实模型已完成本地 CPU、禁止网络连接的加载与推理检查；ONNX 还经过结构检查及与 PyTorch 输出的数值比较。检查使用开发电脑，工控机上的实际速度、赛场灯具、逆光和远距离识别效果仍需用现场照片及实车验证。没有使用其他数据集的指标作为本赛道准确率承诺。
