import cv2


def save_debug_frame(self, file_path):
    """把当前三栏调试画面保存到指定路径。"""
    debug_frame = self.build_debug_frame()
    return cv2.imwrite(file_path, debug_frame)
