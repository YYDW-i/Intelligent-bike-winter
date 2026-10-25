import numpy as np


def build_debug_frame(self):
    """在图像副本上生成三栏调试画面，不污染正式视觉数据。"""
    return np.hstack(self.build_debug_views())
